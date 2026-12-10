import socket

from kerniq_cli import hardware


def test_parse_nvidia_smi_multiple_gpus():
    out = "0, NVIDIA A100-SXM4-80GB, 81920, 550.54.15\n1, NVIDIA RTX 4090, 24564, 550.54.15\n"
    gpus = hardware.parse_nvidia_smi(out)
    assert [g.name for g in gpus] == ["NVIDIA A100-SXM4-80GB", "NVIDIA RTX 4090"]
    assert gpus[0].memory_mb == 81920
    assert gpus[1].driver == "550.54.15"


def test_parse_nvidia_smi_skips_garbage():
    assert hardware.parse_nvidia_smi("No devices were found\n") == []


def test_read_ram(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16384000 kB\nMemFree: 1 kB\n")
    assert hardware.read_ram_mb(f) == 16000


def test_port_in_use_detects_listener():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert hardware.port_in_use(s.getsockname()[1])
