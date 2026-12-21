from conftest import register


async def test_create_workspace_and_overview(client, user):
    ws = (await client.post("/api/workspaces", json={"name": "Research"})).json()
    assert ws["role"] == "owner"
    ov = (await client.get(f"/api/workspaces/{ws['id']}/overview")).json()
    assert ov == {"projects": 0, "active_projects": 0, "archived_projects": 0, "datasets": 0,
                  "dataset_bytes": 0, "members": 1}


async def test_project_lifecycle(client, workspace, project):
    wid, pid = workspace["id"], project["id"]
    assert project["status"] == "active"
    r = await client.patch(f"/api/projects/{pid}", json={"description": "Predict churn"})
    assert r.json()["description"] == "Predict churn"
    assert (await client.post(f"/api/projects/{pid}/archive")).json()["status"] == "archived"
    assert (await client.get(f"/api/workspaces/{wid}/projects")).json() == []
    listed = (await client.get(f"/api/workspaces/{wid}/projects?include_archived=true")).json()
    assert len(listed) == 1
    await client.post(f"/api/projects/{pid}/unarchive")
    dup = (await client.post(f"/api/projects/{pid}/duplicate")).json()
    assert dup["name"] == "Churn (copy)"
    assert (await client.delete(f"/api/projects/{pid}")).status_code == 204
    assert (await client.get(f"/api/projects/{pid}")).status_code == 404


async def test_other_users_cannot_see_workspace(client, workspace, project):
    await client.post("/api/users", json={"email": "bob@example.com", "name": "Bob",
                                          "password": "hunter2hunter2"})
    client.cookies.clear()
    await client.post("/api/auth/login", json={"email": "bob@example.com",
                                               "password": "hunter2hunter2"})
    assert (await client.get(f"/api/workspaces/{workspace['id']}")).status_code == 404
    assert (await client.get(f"/api/projects/{project['id']}")).status_code == 404
    names = [w["name"] for w in (await client.get("/api/workspaces")).json()]
    assert names == ["Bob's workspace"]


async def test_member_access_and_roles(client, workspace, project):
    await client.post("/api/users", json={"email": "bob@example.com", "name": "Bob",
                                          "password": "hunter2hunter2"})
    r = await client.post(f"/api/workspaces/{workspace['id']}/members",
                          json={"email": "bob@example.com"})
    assert r.status_code == 201 and r.json()["role"] == "member"
    client.cookies.clear()
    await client.post("/api/auth/login", json={"email": "bob@example.com",
                                               "password": "hunter2hunter2"})
    assert (await client.get(f"/api/projects/{project['id']}")).status_code == 200
    # members can't delete projects or rename the workspace
    assert (await client.delete(f"/api/projects/{project['id']}")).status_code == 403
    assert (await client.patch(f"/api/workspaces/{workspace['id']}",
                               json={"name": "x"})).status_code == 403


async def test_workspace_with_projects_cannot_be_deleted(client, workspace, project):
    assert (await client.delete(f"/api/workspaces/{workspace['id']}")).status_code == 409


async def test_unauthenticated_requests_rejected(client):
    await register(client)
    client.cookies.clear()
    assert (await client.get("/api/workspaces")).status_code == 401
    assert (await client.get("/api/system/hardware")).status_code == 401


async def test_automl_project_remembers_workflow(client, workspace):
    result = await client.post(f"/api/workspaces/{workspace['id']}/projects", json={
        "name": "Compare classifiers", "category": "classic_ml", "workflow": "automl",
    })
    assert result.status_code == 201
    project = (await client.get(f"/api/projects/{result.json()['id']}")).json()
    assert project["settings"]["workflow"] == "automl"
