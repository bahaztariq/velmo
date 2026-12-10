"""Real hardware detection. Reports only what the system actually exposes."""

import os
import platform
import shutil
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Gpu:
    index: int
    name: str
    memory_mb: int
    driver: str


@dataclass
class Hardware:
    os: str
    arch: str
    cpu_count: int
    ram_mb: int | None
    disk_free_gb: float
    gpus: list[Gpu] = field(default_factory=list)
    gpu_error: str | None = None


def parse_nvidia_smi(output: str) -> list[Gpu]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,driver_version
    --format=csv,noheader,nounits` output."""
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx, name, mem, driver = parts
        try:
            gpus.append(Gpu(int(idx), name, int(float(mem)), driver))
        except ValueError:
            continue
    return gpus


def detect_gpus() -> tuple[list[Gpu], str | None]:
    if not shutil.which("nvidia-smi"):
        return [], None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        return [], f"nvidia-smi failed: {exc}"
    return parse_nvidia_smi(out), None


def read_ram_mb(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def detect(path: Path) -> Hardware:
    gpus, err = detect_gpus()
    probe = path if path.exists() else Path.home()
    return Hardware(
        os=platform.system(),
        arch=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        ram_mb=read_ram_mb(),
        disk_free_gb=round(shutil.disk_usage(probe).free / 1e9, 1),
        gpus=gpus,
        gpu_error=err,
    )


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def lan_ip() -> str | None:
    """Best-effort primary IPv4 address (no packets are sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None
