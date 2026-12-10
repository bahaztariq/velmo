from kerniq_api import gpu

SMI = ("0, NVIDIA RTX 4090, GPU-abc, 37, 2048, 24564, 51, 88.12, 450.00, 550.54.15\n"
       "1, NVIDIA A100, GPU-def, [N/A], 0, 81920, [N/A], [N/A], [N/A], 550.54.15\n")


def test_gpu_parse_handles_not_available_fields():
    gpus = gpu.parse(SMI)
    assert gpus[0]["utilization_pct"] == 37.0 and gpus[0]["memory_total_mb"] == 24564.0
    assert gpus[1]["temperature_c"] is None and gpus[1]["name"] == "NVIDIA A100"


async def test_hardware_reports_real_host_stats(client, user):
    hw = (await client.get("/api/system/hardware")).json()
    assert hw["cpu"]["cores"] >= 1
    assert 0 <= hw["memory"]["percent"] <= 100
    assert hw["disk"]["total"] > 0
    # no Redis/GPU monitor in tests: must say so, not invent numbers
    assert hw["gpu"]["status"] in {"unavailable", "no_monitor"} and hw["gpu"]["gpus"] == []
