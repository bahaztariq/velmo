"""Thin wrapper over `docker compose` so users never have to touch Docker."""

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

PROJECT = "velmo"
LEGACY_PROJECT = "kerniq"  # the Compose project of installs from before the rename
BUILD_MARKER = "velmo-build-workers"  # $0 of the background build, to recognise it in /proc


def image_exists(tag: str) -> bool:
    r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", tag], capture_output=True, text=True, check=False)
    return r.returncode == 0


def background_build_running(pid_file: Path) -> bool:
    """True while the process started by Compose.build_in_background is still alive."""
    try:
        pid = int(pid_file.read_text().strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return False
    return BUILD_MARKER.encode() in cmdline


class DockerError(RuntimeError):
    pass


def legacy_containers() -> bool:
    """True if containers from before the rename still exist, running or not."""
    r = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={LEGACY_PROJECT}"],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise DockerError(r.stderr.strip() or "docker ps failed")
    return bool(r.stdout.strip())


def remove_legacy() -> bool:
    """Take down the containers from before the rename. The data is in folders on the host, so it stays.

    They use the same data folder and port as the new ones. Two PostgreSQL servers on one data folder
    corrupt it, so Compose calls this before it starts anything.
    """
    if not legacy_containers():
        return False
    # From / so Compose works from the containers' labels and doesn't read a docker-compose.yml.
    r = subprocess.run(["docker", "compose", "-p", LEGACY_PROJECT, "down", "--remove-orphans"], capture_output=True, text=True,
                       cwd="/", check=False)
    if r.returncode != 0 or legacy_containers():
        raise DockerError(r.stderr.strip() or "The containers from before the rename could not be removed")
    return True


@dataclass
class Service:
    name: str
    state: str  # running, exited, ...
    health: str  # healthy, unhealthy, starting, or ""


def docker_available() -> tuple[bool, str]:
    if not shutil.which("docker"):
        return False, "docker is not installed"
    r = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        msg = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "daemon unreachable"
        return False, msg
    return True, r.stdout.strip()


def compose_available() -> tuple[bool, str]:
    r = subprocess.run(["docker", "compose", "version", "--short"], capture_output=True, text=True, check=False)
    return (r.returncode == 0, r.stdout.strip() or r.stderr.strip())


def nvidia_runtime_available() -> bool:
    r = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"],
                       capture_output=True, text=True, check=False)
    return r.returncode == 0 and "nvidia" in r.stdout


class Compose:
    def __init__(self, compose_file: Path, env_file: Path, env: dict[str, str] | None = None):
        self.compose_file = compose_file
        self.env_file = env_file
        self.env = env or {}

    def _cmd(self, *args: str) -> list[str]:
        return ["docker", "compose", "-p", PROJECT, "-f", str(self.compose_file),
                "--env-file", str(self.env_file), *args]

    def _run(self, *args: str, capture: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(self._cmd(*args), capture_output=capture, text=True,
                              env={**os.environ, **self.env},
                              cwd=self.compose_file.parent, check=False)

    def up(self, timeout: int = 300) -> None:
        remove_legacy()
        r = self._run("up", "-d", "--wait", "--wait-timeout", str(timeout))
        if r.returncode != 0:
            raise DockerError(r.stderr.strip() or r.stdout.strip())

    def stop(self) -> None:
        r = self._run("stop", "--timeout", "30")
        if r.returncode != 0:
            raise DockerError(r.stderr.strip())

    def down(self, volumes: bool = False) -> None:
        args = ["down", "--remove-orphans"] + (["--volumes"] if volumes else [])
        r = self._run(*args)
        if r.returncode != 0:
            raise DockerError(r.stderr.strip())

    def build(self, *services: str) -> None:
        r = self._run("build", *services, capture=False)
        if r.returncode != 0:
            raise DockerError("image build failed")

    def pull(self) -> None:
        self._run("pull", "--ignore-buildable", "--quiet")

    def ps(self) -> list[Service]:
        r = self._run("ps", "--all", "--format", "json")
        if r.returncode != 0:
            raise DockerError(r.stderr.strip())
        return parse_ps(r.stdout)

    def up_only(self, *services: str, timeout: int = 120) -> None:
        remove_legacy()
        r = self._run("up", "-d", "--wait", "--wait-timeout", str(timeout), *services)
        if r.returncode != 0:
            raise DockerError(r.stderr.strip() or r.stdout.strip())

    def images(self) -> dict[str, str]:
        """Image tag of every service in the active profiles."""
        r = self._run("config", "--format", "json")
        if r.returncode != 0:
            raise DockerError(r.stderr.strip())
        return {name: svc.get("image", "") for name, svc in json.loads(r.stdout).get("services", {}).items()}

    def background_script(self, build: list[str], start: list[str]) -> str:
        """Shell script that builds `build` one at a time, then starts `start`.

        One at a time keeps memory use down: the deep learning images are large.
        """
        cmd = shlex.join(self._cmd())
        return ("set -e\n" + "".join(f"{cmd} build {shlex.quote(s)}\n" for s in build)
                + f"{cmd} up -d {shlex.join(start)}\n")

    def build_in_background(self, build: list[str], start: list[str], log: Path, pid_file: Path) -> int:
        """Run background_script in a process that outlives the CLI, writing its output to `log`."""
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as out:
            p = subprocess.Popen(["sh", "-c", self.background_script(build, start), BUILD_MARKER],
                                 stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env={**os.environ, **self.env}, cwd=self.compose_file.parent, start_new_session=True)
        pid_file.write_text(str(p.pid))
        return p.pid

    def stop_only(self, *services: str) -> None:
        r = self._run("stop", "--timeout", "30", *services)
        if r.returncode != 0:
            raise DockerError(r.stderr.strip())

    def exec_to_file(self, service: str, args: list[str], out: Path) -> None:
        """Run a command in a service and write its standard output to a file (binary safe)."""
        with out.open("wb") as f:
            r = subprocess.run(self._cmd("exec", "-T", service, *args), stdout=f, stderr=subprocess.PIPE,
                               env={**os.environ, **self.env}, cwd=self.compose_file.parent, check=False)
        if r.returncode != 0:
            raise DockerError(r.stderr.decode(errors="replace").strip() or f"{args[0]} failed")

    def exec_from_file(self, service: str, args: list[str], src: Path) -> str:
        """Run a command in a service with a file as its standard input. Returns stderr (warnings)."""
        with src.open("rb") as f:
            r = subprocess.run(self._cmd("exec", "-T", service, *args), stdin=f, capture_output=True,
                               env={**os.environ, **self.env}, cwd=self.compose_file.parent, check=False)
        if r.returncode != 0:
            raise DockerError(r.stderr.decode(errors="replace").strip() or f"{args[0]} failed")
        return r.stderr.decode(errors="replace")

    def exec_text(self, service: str, args: list[str]) -> str:
        r = self._run("exec", "-T", service, *args)
        if r.returncode != 0:
            raise DockerError(r.stderr.strip() or r.stdout.strip())
        return r.stdout

    def logs(self, service: str | None, follow: bool, tail: int) -> int:
        args = ["logs", "--tail", str(tail)] + (["--follow"] if follow else [])
        if service:
            args.append(service)
        return self._run(*args, capture=False).returncode


def parse_ps(output: str) -> list[Service]:
    """`docker compose ps --format json` prints a JSON array (older) or JSON lines (newer)."""
    output = output.strip()
    if not output:
        return []
    if output.startswith("["):
        rows = json.loads(output)
    else:
        rows = [json.loads(line) for line in output.splitlines() if line.strip()]
    return [Service(r.get("Service", r.get("Name", "?")), r.get("State", ""), r.get("Health", ""))
            for r in rows]
