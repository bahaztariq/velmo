"""velmo: install, launch and manage Velmo Studio."""

import os
import shutil
from pathlib import Path
from typing import Annotated

import typer

from velmo_cli import __version__, config, docker, hardware, paths, ui
from velmo_cli.docker import Compose, DockerError

app = typer.Typer(
    name="velmo",
    help="Velmo: your self-hosted workspace for Machine Learning and Deep Learning.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
launch_app = typer.Typer(help="Start a Velmo component.", no_args_is_help=True)
stop_app = typer.Typer(help="Stop a Velmo component.", no_args_is_help=True)
restart_app = typer.Typer(help="Restart a Velmo component.", no_args_is_help=True)
app.add_typer(launch_app, name="launch")
app.add_typer(stop_app, name="stop")
app.add_typer(restart_app, name="restart")

# Services the CLI expects, in start order, with their display names.
SERVICES = [("postgres", "PostgreSQL"), ("redis", "Redis"), ("api", "API Server"),
            ("worker-classic", "Classic ML Worker"), ("worker-quick", "Preview Worker"), ("worker-torch", "PyTorch Worker"),
            ("worker-keras", "Keras Worker"), ("worker-finetune", "Fine-tuning Worker"),
            ("frontend", "Dashboard")]
# Deep learning workers. Their images are the large ones, so on a first launch they are built in
# the background after the dashboard is up. Jobs for them wait in the queue until they're ready.
HEAVY = ("worker-torch", "worker-keras", "worker-finetune")


def _version_cb(value: bool) -> None:
    if value:
        typer.echo(f"velmo {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: Annotated[bool, typer.Option("--version", "-v", callback=_version_cb,
                                          is_eager=True, help="Show version and exit.")] = False,
) -> None:
    pass


# ---------------------------------------------------------------- helpers

def _load_config(write: bool = True) -> dict[str, str]:
    cfg_path = paths.config_file()
    config.migrate(cfg_path)
    values, changed = config.init(cfg_path, paths.velmo_home())
    if changed and write:
        config.save(cfg_path, values)
    return values


def _gpu_profile() -> bool:
    """Run the GPU monitor only when there is a GPU Docker can actually use."""
    return bool(hardware.detect_gpus()[0]) and docker.nvidia_runtime_available()


def _compose(values: dict[str, str]) -> Compose:
    env = {"VELMO_HOME": values["VELMO_HOME"],
           "VELMO_UID": str(os.getuid()), "VELMO_GID": str(os.getgid())}
    env["COMPOSE_PROFILES"] = "gpu" if _gpu_profile() else "cpu"
    return Compose(paths.compose_file(), paths.config_file(), env=env)


def _build_log() -> Path:
    return paths.velmo_home() / "logs" / "workers-build.log"


def _build_pid() -> Path:
    return paths.velmo_home() / "logs" / "workers-build.pid"


def _heavy(compose: Compose) -> list[str]:
    """The deep learning worker services in the active profile (GPU variants on GPU hosts)."""
    suffix = "-gpu" if compose.env.get("COMPOSE_PROFILES") == "gpu" else ""
    return [f"{s}{suffix}" for s in HEAVY]


def _building(compose: Compose, services: list[docker.Service]) -> set[str]:
    """Deep learning workers not running yet because the background build is still going."""
    if not docker.background_build_running(_build_pid()):
        return set()
    running = {s.name for s in services if s.state == "running"}
    return {s for s in _heavy(compose) if s not in running}


def _start_heavy(compose: Compose, images: dict[str, str]) -> set[str]:
    """Start the deep learning workers whose images exist and build the others in the background.

    Returns the services that are being built.
    """
    heavy = _heavy(compose)
    if docker.background_build_running(_build_pid()):
        return _building(compose, compose.ps())
    missing = [s for s in heavy if not docker.image_exists(images.get(s, ""))]
    ready = [s for s in heavy if s not in missing]
    if ready:
        compose.up_only(*ready, timeout=120)
    if missing:
        compose.build_in_background(missing, missing, _build_log(), _build_pid())
    return set(missing)


def _require_install() -> None:
    ok, msg = docker.docker_available()
    if not ok:
        ui.step("Docker", "Unavailable", False)
        ui.error(msg)
        ui.hint("Run `velmo doctor` for details.")
        raise typer.Exit(1)
    if not paths.compose_file().exists():
        ui.step("Checking installation", "Missing", False)
        ui.error(f"Application files not found at {paths.app_dir()}")
        ui.hint("Reinstall with: bash install.sh, from a copy of https://github.com/bahaztariq/velmo")
        raise typer.Exit(1)


def _require_moved() -> None:
    """Commands that talk to running services need them under the new name first."""
    if docker.legacy_containers():
        ui.error("The services still run under the old name, Kerniq.")
        ui.hint("Move them over first with: velmo launch studio")
        raise typer.Exit(1)


def _print_services(services: list[docker.Service], building: set[str] = frozenset()) -> bool:
    """Print one line per service. `building` services count as fine: they start on their own."""
    by_name = {s.name: s for s in services}
    all_ok = True
    for key, label in SERVICES:
        gpu = by_name.get(f"{key}-gpu")  # deep learning workers have a GPU variant
        s = gpu or by_name.get(key)
        label = f"{label} (GPU)" if gpu or f"{key}-gpu" in building else label
        if s is None and (key in building or f"{key}-gpu" in building):
            ui.step(label, "Building in background", None)
        elif s is None:
            ui.step(label, "Not created", False)
            all_ok = False
        elif s.state == "running" and s.health in ("", "healthy"):
            ui.step(label, "Running", True)
        elif s.state == "running":
            ui.step(label, s.health.capitalize(), None)
            all_ok = False
        else:
            ui.step(label, s.state.capitalize() or "Stopped", False)
            all_ok = False
    if "gpu-monitor" in by_name:
        s = by_name["gpu-monitor"]
        ui.step("GPU Monitor", "Running" if s.state == "running" else s.state.capitalize(),
                s.state == "running")
    return all_ok


def _print_urls(values: dict[str, str]) -> None:
    port, bind = values["VELMO_PORT"], values["VELMO_BIND"]
    ui.info(f"Local:   [bold]http://localhost:{port}[/bold]")
    if bind not in ("127.0.0.1", "localhost"):
        ip = hardware.lan_ip() if bind == "0.0.0.0" else bind
        ui.info(f"Network: [bold]http://{ip or 'SERVER_IP'}:{port}[/bold]")
    else:
        ui.hint("Bound to localhost only. Use --host 0.0.0.0 to allow remote access,")
        ui.hint(f"or reach it over an SSH tunnel: ssh -L {port}:localhost:{port} user@server")


def _print_gpu(hw: hardware.Hardware) -> None:
    if hw.gpus:
        for g in hw.gpus:
            ui.info(f"GPU {g.index}:  {g.name} ({g.memory_mb // 1024} GB)")
    else:
        ui.info("GPU:     none detected (CPU mode)")


# ---------------------------------------------------------------- commands

@launch_app.command("studio")
def launch_studio(
    port: Annotated[int | None, typer.Option("--port", "-p", help="Dashboard port.")] = None,
    host: Annotated[str | None, typer.Option("--host", "-H",
                                             help="Bind address (default 127.0.0.1).")] = None,
) -> None:
    """Start Velmo Studio and print the dashboard URL."""
    ui.banner()
    _require_install()
    ui.step("Checking installation", "OK")

    values = _load_config()
    changed = False
    if port is not None and str(port) != values["VELMO_PORT"]:
        values["VELMO_PORT"], changed = str(port), True
    if host is not None and host != values["VELMO_BIND"]:
        values["VELMO_BIND"], changed = host, True
    try:
        config.validate(values)
    except config.ConfigError as exc:
        ui.step("Validating configuration", "Invalid", False)
        ui.error(str(exc))
        raise typer.Exit(1) from None
    ui.step("Validating configuration", "OK")
    created = paths.ensure_layout(paths.velmo_home())
    if created:
        ui.step("Data directories", f"Created {len(created)}")

    hw = hardware.detect(paths.velmo_home())
    ui.step("Detecting hardware", "OK")
    if hw.gpus:
        ui.step("NVIDIA GPU", f"Detected ({len(hw.gpus)})")
    else:
        ui.step("NVIDIA GPU", "Not detected", None)

    compose = _compose(values)
    running = {s.name for s in compose.ps() if s.state == "running"}
    port_num = int(values["VELMO_PORT"])
    legacy = docker.legacy_containers()  # still running under the old name, and holding the port
    if "frontend" not in running and not legacy and hardware.port_in_use(port_num):
        ui.step(f"Port {port_num}", "In use", False)
        ui.error(f"Port {port_num} is already used by another program. Try --port 8989.")
        raise typer.Exit(1)
    ui.step(f"Port {port_num}", "Available" if "frontend" not in running else "Velmo")

    if changed:
        config.save(paths.config_file(), values)

    if legacy:
        ui.info("Moving your Kerniq services to Velmo. Your data stays where it is.")
        ui.info("Building the new images first, so the old services keep running until then…")
        try:
            heavy = set(_heavy(compose))
            compose.build(*[s for s, image in compose.images().items() if s not in heavy and image.startswith("velmo/")])
        except DockerError as exc:
            ui.error(f"{exc}. The running services were left untouched.")
            raise typer.Exit(1) from None

    # The dashboard, API and classic worker come up first; the large deep learning images are
    # built afterwards in the background so the first launch doesn't wait for them.
    with ui.console.status("  Starting services (the first launch builds the dashboard images, a few minutes)…"):
        try:
            images = compose.images()
            heavy = set(_heavy(compose))
            compose.up_only(*[s for s in images if s not in heavy], timeout=300)
            building = _start_heavy(compose, images)
        except DockerError as exc:
            _print_services(compose.ps())
            ui.error("Services did not become healthy.")
            ui.console.print(f"[dim]{exc}[/dim]")
            ui.hint("Inspect with: velmo logs")
            raise typer.Exit(1) from None

    ok = _print_services(compose.ps(), building)
    ui.console.print()
    if not ok:
        ui.error("Some services are not healthy. Inspect with: velmo logs")
        raise typer.Exit(1)
    ui.console.print("  [bold green]Studio is ready![/bold green]")
    ui.console.print()
    _print_urls(values)
    if building:
        ui.console.print()
        ui.hint("Deep learning workers are building in the background and start on their own.")
        ui.hint("Their jobs wait in the queue until then. Follow it with:")
        ui.hint(f"  tail -f {_build_log()}")
    ui.console.print()
    _print_gpu(hw)
    if values["VELMO_BIND"] not in ("127.0.0.1", "localhost"):
        ui.console.print()
        ui.hint("Remote access is on. Put HTTPS in front (see docs) before exposing it to the internet.")
    ui.console.print()


@stop_app.command("studio")
def stop_studio() -> None:
    """Stop Velmo Studio. Data is kept."""
    _require_install()
    values = _load_config()
    with ui.console.status("  Stopping services…"):
        docker.remove_legacy()
        _compose(values).stop()
    ui.step("Velmo Studio", "Stopped", True)


@restart_app.command("studio")
def restart_studio(
    port: Annotated[int | None, typer.Option("--port", "-p")] = None,
    host: Annotated[str | None, typer.Option("--host", "-H")] = None,
) -> None:
    """Restart Velmo Studio."""
    stop_studio()
    launch_studio(port=port, host=host)


@app.command()
def status() -> None:
    """Show whether Velmo services are running."""
    ui.banner()
    _require_install()
    _require_moved()
    values = _load_config()
    compose = _compose(values)
    services = compose.ps()
    building = _building(compose, services)
    ok = _print_services(services, building)
    ui.console.print()
    if ok:
        _print_urls(values)
        if building:
            ui.hint(f"Deep learning workers are still building: tail -f {_build_log()}")
    else:
        if _build_log().exists() and not building and not any(s.name in _heavy(compose) for s in services):
            ui.hint(f"The last background build of the deep learning workers stopped. See {_build_log()}")
        ui.hint("Start with: velmo launch studio")
    ui.console.print()
    raise typer.Exit(0 if ok else 1)


@app.command()
def doctor() -> None:
    """Check the system and installation for problems."""
    ui.banner("Velmo Doctor")
    problems = 0
    hw = hardware.detect(paths.velmo_home())
    ui.step("Operating system", f"{hw.os} {hw.arch}", hw.os == "Linux" or None)
    ui.step("CPU cores", str(hw.cpu_count), hw.cpu_count >= 2 or None)
    if hw.ram_mb is not None:
        ui.step("Memory", f"{hw.ram_mb / 1024:.1f} GB", hw.ram_mb >= 4096 or None)
    ui.step("Free disk", f"{hw.disk_free_gb} GB", hw.disk_free_gb >= 20 or None)

    ok, msg = docker.docker_available()
    ui.step("Docker", msg if ok else "Unavailable", ok)
    if not ok:
        problems += 1
        ui.hint(f"  {msg}")
    else:
        cok, cver = docker.compose_available()
        ui.step("Docker Compose", cver if cok else "Missing", cok)
        problems += not cok

    if hw.gpus:
        for g in hw.gpus:
            ui.step(f"GPU {g.index}", f"{g.name}, driver {g.driver}", True)
        if ok:
            nv = docker.nvidia_runtime_available()
            ui.step("NVIDIA Container Toolkit", "OK" if nv else "Missing", nv or None)
            if not nv:
                ui.hint("  GPU training will need it: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/")
    elif hw.gpu_error:
        ui.step("NVIDIA GPU", "Driver error", False)
        ui.hint(f"  {hw.gpu_error}")
        problems += 1
    else:
        ui.step("NVIDIA GPU", "None (CPU mode)", None)

    ui.step("Application files", "OK" if paths.compose_file().exists() else "Missing",
            paths.compose_file().exists())
    problems += not paths.compose_file().exists()
    config.migrate(paths.config_file())
    cfg = config.load(paths.config_file())
    try:
        config.validate({**config.DEFAULTS, **cfg})
        ui.step("Configuration", "OK", True)
    except config.ConfigError as exc:
        ui.step("Configuration", "Not initialized" if not cfg else "Invalid", None if not cfg else False)
        if cfg:
            ui.hint(f"  {exc}")
            problems += 1

    ui.console.print()
    if problems:
        ui.error(f"{problems} problem(s) found.")
        raise typer.Exit(1)
    ui.console.print("  [green]No problems found.[/green]\n")


@app.command()
def logs(
    service: Annotated[str | None, typer.Argument(help="api, frontend, postgres or redis.")] = None,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Stream new log lines.")] = False,
    tail: Annotated[int, typer.Option("--tail", "-n", help="Lines to show.")] = 200,
) -> None:
    """Show service logs."""
    _require_install()
    _require_moved()
    raise typer.Exit(_compose(_load_config()).logs(service, follow, tail))


@app.command()
def update() -> None:
    """Rebuild Velmo from the installed application files and restart.

    Fetching new releases is handled by re-running install.sh, which keeps your data.
    """
    _require_install()
    values = _load_config()
    compose = _compose(values)
    ui.info("Pulling base images…")
    compose.pull()
    ui.info("Building images…")
    try:
        compose.build()
    except DockerError as exc:
        ui.error(f"{exc}. The running version was left untouched.")
        raise typer.Exit(1) from None
    launch_studio(port=None, host=None)


@app.command("backup")
def backup_cmd(
    output: Annotated[str | None, typer.Option("--output", "-o", help="Archive path (default ~/.velmo/backups/velmo-backup-<time>.tar.gz).")] = None,
    no_files: Annotated[bool, typer.Option("--no-files", help="Only the database and key, without datasets, models and artifacts.")] = False,
) -> None:
    """Back up the database, datasets, models and artifacts into one archive. Velmo keeps running."""
    import tempfile
    from pathlib import Path

    from velmo_cli import backup

    _require_install()
    _require_moved()
    values = _load_config()
    home = Path(values["VELMO_HOME"]).expanduser()
    out = Path(output).expanduser().resolve() if output else backup.default_path(home)
    compose = _compose(values)
    try:
        compose.up_only("postgres")
        with tempfile.TemporaryDirectory(prefix="velmo-backup-") as tmp:
            dump = Path(tmp) / "database.dump"
            ui.info("Dumping the database…")
            compose.exec_to_file("postgres", ["pg_dump", "-U", "kerniq", "-d", "kerniq", "-Fc"], dump)
            ui.info("Packing files…" if not no_files else "Packing…")
            m = backup.create(home, dump, values.get("VELMO_SECRET_KEY", ""), out, __version__, with_files=not no_files)
    except DockerError as exc:
        ui.error(f"Backup failed: {exc}")
        raise typer.Exit(1) from None
    size = out.stat().st_size / 1e6
    ui.step("Backup", f"{out} ({size:,.1f} MB)")
    if m["files"]:
        ui.hint(", ".join(f"{n:,} {d} files" for d, n in m["counts"].items()))
    ui.hint("The archive holds the server key and your data. Keep it somewhere private.")


@app.command("restore")
def restore_cmd(
    archive: Annotated[str, typer.Argument(help="A .tar.gz made by `velmo backup`.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
) -> None:
    """Replace the current database and files with a backup, then start Velmo again."""
    from datetime import datetime
    from pathlib import Path

    from velmo_cli import backup

    src = Path(archive).expanduser().resolve()
    if not src.is_file():
        ui.error(f"{src} not found")
        raise typer.Exit(1)
    try:
        m = backup.read_manifest(src)
    except (ValueError, OSError) as exc:
        ui.error(str(exc))
        raise typer.Exit(1) from None
    _require_install()
    values = _load_config()
    home = Path(values["VELMO_HOME"]).expanduser()
    what = "the database" + (", datasets, models and artifacts" if m.get("files") else "")
    if not yes and not typer.confirm(f"Replace {what} with the backup from {m.get('created', '?')[:19]}?", default=False):
        raise typer.Exit(1)
    compose = _compose(values)
    work = home / "backups" / f"restore-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    try:
        ui.info("Stopping Velmo (the database keeps running)…")
        running = [svc.name for svc in compose.ps() if svc.state == "running" and svc.name not in ("postgres", "redis")]
        if running:
            compose.stop_only(*running)
        compose.up_only("postgres")
        dump, key, moved = backup.extract(src, home, work)
        ui.info("Restoring the database…")
        compose.exec_from_file("postgres", ["pg_restore", "-U", "kerniq", "-d", "kerniq", "--clean", "--if-exists", "--no-owner"], dump)
    except (DockerError, ValueError, OSError) as exc:
        ui.error(f"Restore failed: {exc}")
        ui.hint(f"Files that were in place before are in {work / 'before-restore'} if they were moved.")
        raise typer.Exit(1) from None
    if key and key != values.get("VELMO_SECRET_KEY"):
        values["VELMO_SECRET_KEY"] = key  # saved connection passwords and two-factor keys were sealed with it
        config.save(paths.config_file(), values)
        ui.step("Server key", "Restored from the backup")
    dump.unlink(missing_ok=True)
    if moved:
        ui.hint(f"Your previous files were moved to {moved}. Delete that folder once you're happy with the restore.")
    launch_studio(port=None, host=None)


@app.command("reset-password")
def reset_password_cmd(email: Annotated[str, typer.Argument(help="The account's email.")]) -> None:
    """Print a one-time password reset link for an account (for when nobody can sign in)."""
    _require_install()
    _require_moved()
    values = _load_config()
    compose = _compose(values)
    try:
        out = compose.exec_text("api", ["python", "-m", "velmo_api.manage", "reset-link", email])
        out = out.replace("<port>", values["VELMO_PORT"])
    except DockerError as exc:
        ui.error(str(exc).splitlines()[-1] if str(exc) else "The API service isn't running. Start it with `velmo launch studio`.")
        raise typer.Exit(1) from None
    ui.console.print(out.strip())


@app.command()
def uninstall(
    purge: Annotated[bool, typer.Option("--purge",
                                        help="Also delete ALL data: datasets, models, database.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
) -> None:
    """Remove Velmo services. Your data is kept unless you pass --purge."""
    home = paths.velmo_home()
    what = f"Velmo services{' AND all data in ' + str(home) if purge else ''}"
    if not yes and not typer.confirm(f"Remove {what}?", default=False):
        raise typer.Exit(1)
    if paths.compose_file().exists() and docker.docker_available()[0]:
        docker.remove_legacy()
        _compose(_load_config(write=False)).down()
        ui.step("Services", "Removed")
    app_d = paths.app_dir()
    if app_d.exists():
        shutil.rmtree(app_d)
        ui.step("Application files", "Removed")
    if purge and home.exists():
        shutil.rmtree(home)
        ui.step("Data", "Deleted")
    else:
        ui.hint(f"Data kept in {home}")
    ui.hint("Remove the CLI itself with: uv tool uninstall velmo")


def legacy_app() -> None:
    """The old `kerniq` command, kept so scripts and habits don't break."""
    typer.echo("Kerniq is now Velmo: use `velmo` instead of `kerniq`.", err=True)
    app()


if __name__ == "__main__":
    app()
