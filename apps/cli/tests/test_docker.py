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
