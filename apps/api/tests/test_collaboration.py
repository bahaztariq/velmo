from test_experiments import CSV, body


async def _team(client, project, workspace):
    """A second account added to the owner's workspace; returns a helper to act as them."""
    r = await client.post("/api/users", json={"email": "bo@example.com", "name": "Bo", "password": "correct-horse"})
    assert r.status_code == 201, r.text
    return r.json()


async def _as(client, email):
    await client.post("/api/auth/logout")
    r = await client.post("/api/auth/login", json={"email": email, "password": "correct-horse"})
    assert r.status_code == 200, r.text


async def test_viewers_read_but_cannot_change(client, project, workspace):
    ds = (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("c.csv", CSV)})).json()
    bo = await _team(client, project, workspace)
    r = await client.post(f"/api/workspaces/{workspace['id']}/members", json={"email": "bo@example.com", "role": "viewer"})
    assert r.status_code == 201 and r.json()["role"] == "viewer"
    await _as(client, "bo@example.com")
    assert (await client.get(f"/api/projects/{project['id']}")).status_code == 200
    assert (await client.get(f"/api/projects/{project['id']}/datasets")).status_code == 200
    r = await client.post(f"/api/projects/{project['id']}/experiments?launch=false", json=body(ds))
    assert r.status_code == 403 and "Viewers" in r.text
    assert (await client.delete(f"/api/projects/{project['id']}")).status_code == 403
    # an admin promotes them; now they can work
    await _as(client, "ada@example.com")
    r = await client.patch(f"/api/workspaces/{workspace['id']}/members/{bo['id']}", json={"role": "member"})
    assert r.json()["role"] == "member"
    assert (await client.patch(f"/api/workspaces/{workspace['id']}/members/{bo['id']}", json={"role": "owner"})).status_code == 400
    await _as(client, "bo@example.com")
    assert (await client.post(f"/api/projects/{project['id']}/experiments?launch=false", json=body(ds))).status_code == 201


async def test_notes_on_runs_notify_the_runner(client, project, workspace):
    ds = (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("c.csv", CSV)})).json()
    exp = (await client.post(f"/api/projects/{project['id']}/experiments?launch=false", json=body(ds))).json()
    await _team(client, project, workspace)
    await client.post(f"/api/workspaces/{workspace['id']}/members", json={"email": "bo@example.com", "role": "member"})
    await _as(client, "bo@example.com")
    note = (await client.post(f"/api/experiments/{exp['id']}/notes", json={"body": "Recall looks low on the pro plan"})).json()
    assert note["author"] == "Bo"
    await _as(client, "ada@example.com")
    notes = (await client.get(f"/api/experiments/{exp['id']}/notes")).json()
    assert [n["body"] for n in notes] == ["Recall looks low on the pro plan"]
    assert any("Bo commented" in n["title"] for n in (await client.get("/api/notifications")).json())
    assert (await client.delete(f"/api/notes/{note['id']}")).status_code == 403
