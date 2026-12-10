import { useQuery } from '@tanstack/react-query'
import { Database, FolderKanban, Plus } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { HardwareStrip } from '@/components/HardwareStrip'
import { PageHeader } from '@/components/AppShell'
import { ProjectDialog } from '@/components/ProjectDialog'
import { TypeBar } from '@/components/TypeBar'
import { Button } from '@/components/ui/button'
import { Empty, Panel } from '@/components/ui/misc'
import { api, CATEGORY_COLOR, CATEGORY_LABEL } from '@/lib/api'
import { useSession } from '@/lib/session'
import { formatBytes, formatCount, timeAgo } from '@/lib/utils'

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="min-w-[120px]">
      <div className="tabular font-display text-2xl font-semibold tracking-[-0.01em]">{value}</div>
      <div className="text-xs text-dim">{label}{note && <span className="text-faint"> · {note}</span>}</div>
    </div>
  )
}

export function OverviewPage() {
  const { workspace, user } = useSession()
  const [newProject, setNewProject] = useState(false)
  const overview = useQuery({ queryKey: ['overview', workspace.id], queryFn: () => api.overview(workspace.id) })
  const projects = useQuery({ queryKey: ['projects', workspace.id], queryFn: () => api.projects(workspace.id) })
  const datasets = useQuery({ queryKey: ['workspace-datasets', workspace.id], queryFn: () => api.workspaceDatasets(workspace.id) })
  const ov = overview.data
  const projectName = Object.fromEntries((projects.data ?? []).map((p) => [p.id, p.name]))

  return (
    <>
      <PageHeader
        title={`Good to see you, ${user.name.split(' ')[0]}`}
        crumbs={workspace.name}
        actions={<Button variant="primary" onClick={() => setNewProject(true)}><Plus />New project</Button>}
      />
      <div className="space-y-6 px-8 py-6">
        <HardwareStrip />

        <div className="flex flex-wrap gap-x-12 gap-y-4 px-1">
          <Stat label="Projects" value={ov ? String(ov.active_projects) : '—'} note={ov?.archived_projects ? `${ov.archived_projects} archived` : undefined} />
          <Stat label="Datasets" value={ov ? String(ov.datasets) : '—'} />
          <Stat label="Data stored" value={ov ? formatBytes(ov.dataset_bytes) : '—'} />
          <Stat label="Members" value={ov ? String(ov.members) : '—'} />
          <div className="ml-auto self-center text-xs text-faint">Models, experiments and training jobs arrive in Phase 2.</div>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <Panel title="Recent projects" action={<Link to="/projects" className="text-xs text-dim hover:text-fg">View all</Link>}>
            {projects.data?.length ? (
              <ul className="divide-y divide-line">
                {projects.data.slice(0, 6).map((p) => (
                  <li key={p.id}>
                    <Link to={`/projects/${p.id}`} className="flex items-center gap-3 px-4 py-2.5 hover:bg-hover/50">
                      <span className="size-2 shrink-0 rounded-full" style={{ background: CATEGORY_COLOR[p.category] }} />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-medium">{p.name}</span>
                        <span className="block text-[11px] text-faint">{CATEGORY_LABEL[p.category]}</span>
                      </span>
                      <span className="tabular text-xs text-dim">{p.dataset_count} {p.dataset_count === 1 ? 'dataset' : 'datasets'}</span>
                      <span className="w-16 text-right text-[11px] text-faint">{timeAgo(p.updated_at)}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            ) : (
              <Empty icon={<FolderKanban />} title="No projects yet">
                A project holds the datasets, models and experiments for one problem.
                <div className="mt-3"><Button size="sm" variant="primary" onClick={() => setNewProject(true)}>Create a project</Button></div>
              </Empty>
            )}
          </Panel>

          <Panel title="Recent datasets" action={<Link to="/datasets" className="text-xs text-dim hover:text-fg">View all</Link>}>
            {datasets.data?.length ? (
              <ul className="divide-y divide-line">
                {datasets.data.slice(0, 6).map((d) => {
                  const v = d.versions.at(-1)
                  return (
                    <li key={d.id}>
                      <Link to={`/datasets/${d.id}`} className="grid grid-cols-[1fr_90px_70px] items-center gap-3 px-4 py-2.5 hover:bg-hover/50">
                        <span className="min-w-0">
                          <span className="block truncate font-medium">{d.name}</span>
                          <span className="block truncate text-[11px] text-faint">{projectName[d.project_id] ?? 'Project'} · {d.format.toUpperCase()}</span>
                        </span>
                        <span>{v && <TypeBar profile={v.profile} />}</span>
                        <span className="tabular text-right text-xs text-dim">{v?.row_count != null ? `${formatCount(v.row_count)} rows` : formatBytes(v?.size_bytes)}</span>
                      </Link>
                    </li>
                  )
                })}
              </ul>
            ) : (
              <Empty icon={<Database />} title="No datasets yet">Open a project to upload a file or pick one from Hugging Face or Kaggle.</Empty>
            )}
          </Panel>
        </div>
      </div>
      <ProjectDialog open={newProject} onOpenChange={setNewProject} />
    </>
  )
}
