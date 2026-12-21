import { useQueries, useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, Navigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { ProjectDialog } from '@/components/ProjectDialog'
import { Button } from '@/components/ui/button'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { useSession } from '@/lib/session'
import { formatBytes, timeAgo } from '@/lib/utils'
import { flows, workflows } from '@/lib/workflows'

function useProjects() {
  const { workspace } = useSession()
  return useQuery({ queryKey: ['projects', workspace.id, false], queryFn: () => api.projects(workspace.id) })
}

export function BuildPage() {
  const { kind } = useParams()
  const flow = flows.find(k => k === kind)
  const projects = useProjects()
  const [open, setOpen] = useState(false)
  if (!flow) return <Navigate replace to="/projects" />
  const { label, category, description } = workflows[flow]
  const available = projects.data?.filter(p => p.category === category || p.category === 'custom' ||
    (flow === 'neural' && p.category === 'computer_vision'))
  return <>
    <PageHeader crumbs="Build" title={label} actions={<Button variant="primary" onClick={() => setOpen(true)}>New project</Button>}>
      <p className="pb-4 text-body-regular text-dim">{description}</p>
      {flow === "finetune" && <Link className="mb-4 inline-block text-accent" to="/finetune">Manage base models →</Link>}
    </PageHeader>
    <div className="space-y-6 p-4 sm:p-8">
      <Panel title="Continue a project">
        <ErrorText error={projects.error} />
        {available?.length === 0 && <Empty title="No matching projects">Create a project to get started.</Empty>}
        {available?.map(p => <Link key={p.id} to={`/projects/${p.id}?flow=${flow}&resume=1`} className="flex flex-wrap items-center justify-between gap-3 border-b border-line p-4 last:border-0 hover:bg-hover">
          <span className="text-body-medium">{p.name}<span className="block text-body-2-regular text-dim">{p.description}</span></span>
          <span className="text-body-2-medium text-accent">Open project →</span>
        </Link>)}
      </Panel>
    </div>
    <ProjectDialog key={flow} flow={flow} open={open} onOpenChange={setOpen} />
  </>
}

export function DeploymentsPage() {
  const projects = useProjects()
  const lists = useQueries({ queries: (projects.data ?? []).map(p => ({
    queryKey: ['deployments', p.id], queryFn: () => api.deployments(p.id),
  })) })
  return <>
    <PageHeader crumbs="Manage" title="Deployments" />
    <div className="space-y-4 p-4 sm:p-8">
      <ErrorText error={projects.error} />
      {projects.data?.length === 0 && <Link className="text-accent" to="/projects">Create a project to train your first model →</Link>}
      {projects.data?.map((p, i) => <Panel key={p.id} title={p.name} action={<Link className="text-accent" to={`/projects/${p.id}/deploy`}>Deploy a model →</Link>}>
        <ErrorText error={lists[i].error} />
        {!lists[i].data?.length && <p className="p-4 text-dim">{lists[i].isLoading ? 'Loading…' : 'No endpoints'}</p>}
        {lists[i].data?.map(d => <Link key={d.id} className="flex flex-wrap justify-between gap-2 p-4 hover:bg-hover" to={`/projects/${p.id}/deploy?run=${d.experiment_id}`}>
          <span>{d.name}</span><span className="text-dim">{d.status} · {d.requests} requests</span>
        </Link>)}
      </Panel>)}
    </div>
  </>
}

export function StoragePage() {
  const { workspace } = useSession()
  const datasets = useQuery({ queryKey: ['workspace-datasets', workspace.id], queryFn: () => api.workspaceDatasets(workspace.id) })
  const rows = (datasets.data ?? []).map(d => ({ ...d, bytes: d.versions.reduce((n,v) => n + v.size_bytes, 0) })).sort((a,b) => b.bytes - a.bytes)
  return <>
    <PageHeader crumbs="Infrastructure" title="Storage" actions={<Link className="text-accent" to="/compute">Disk capacity →</Link>} />
    <div className="p-4 sm:p-8">
      <Panel title="Dataset storage · all versions" action={formatBytes(rows.reduce((n,d) => n + d.bytes, 0))}>
        <ErrorText error={datasets.error} />
        {datasets.isSuccess && !rows.length && <Empty title="No datasets yet"><Link to="/datasets">Add a dataset</Link></Empty>}
        {rows.map(d => <Link key={d.id} className="flex flex-wrap justify-between gap-2 border-b border-line p-4 hover:bg-hover" to={'/datasets/' + d.id}>
          <span>{d.name} · {d.versions.length} {d.versions.length === 1 ? 'version' : 'versions'}</span>
          <span className="text-dim">{timeAgo(d.created_at)} · {formatBytes(d.bytes)}</span>
        </Link>)}
      </Panel>
    </div>
  </>
}
