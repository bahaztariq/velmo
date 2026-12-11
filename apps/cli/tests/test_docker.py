from kerniq_cli.docker import parse_ps


def test_parse_ps_json_lines():
    out = ('{"Service":"api","State":"running","Health":"healthy"}\n'
           '{"Service":"redis","State":"exited","Health":""}\n')
    svcs = parse_ps(out)
    assert [(s.name, s.state, s.health) for s in svcs] == [
        ("api", "running", "healthy"), ("redis", "exited", "")]


def test_parse_ps_json_array_and_empty():
    assert parse_ps('[{"Service":"api","State":"running"}]')[0].name == "api"
    assert parse_ps("") == []


def test_background_script_builds_one_at_a_time_then_starts(tmp_path):
    from kerniq_cli.docker import Compose

    c = Compose(tmp_path / "docker-compose.yml", tmp_path / "kerniq.env")
    lines = c.background_script(["worker-torch", "worker-keras"], ["worker-torch", "worker-keras"]).splitlines()
    assert lines[0] == "set -e"
    assert lines[1].endswith(" build worker-torch") and lines[2].endswith(" build worker-keras")
    assert lines[3].endswith(" up -d worker-torch worker-keras")


def test_background_build_running_checks_the_process(tmp_path):
    import os

    from kerniq_cli.docker import background_build_running

    pid = tmp_path / "b.pid"
    assert background_build_running(pid) is False  # no pid file
    pid.write_text(str(os.getpid()))  # alive, but not the build process
    assert background_build_running(pid) is False
    pid.write_text("not a pid")
    assert background_build_running(pid) is False
