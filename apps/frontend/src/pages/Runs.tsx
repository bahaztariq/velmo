import { useQuery } from '@tanstack/react-query'
import { Boxes, Download, FlaskConical, Timer } from 'lucide-react'
import { Link } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { fmt } from '@/components/charts'
import { BaseModelsPanel } from '@/components/BaseModels'
import { ExperimentTable } from '@/components/ExperimentTable'
import { headline } from '@/components/RunStatus'
import { Badge, Empty, Panel } from '@/components/ui/misc'
import { ACTIVE, api } from '@/lib/api'
import { useSession } from '@/lib/session'
import { timeAgo } from '@/lib/utils'

function useProjectNames() {
  const { workspace } = useSession()
  const q = useQuery({ queryKey: ['projects', workspace.id, true], queryFn: () => api.projects(workspace.id, true) })
  return Object.fromEntries((q.data ?? []).map((p) => [p.id, p.name]))
}

export function ExperimentsPage() {
  const { workspace } = useSession()
  const names = useProjectNames()
  const q = useQuery({ queryKey: ['experiments', 'ws', workspace.id], queryFn: () => api.workspaceExperiments(workspace.id) })
  return (
    <>
      <PageHeader title="Experiments" />
      <div className="px-8 py-6">
        {q.isSuccess && !q.data.length
          ? <Panel><Empty icon={<FlaskConical />} title="No runs in this workspace yet">Open a project and start one from Model selection.</Empty></Panel>
          : <ExperimentTable rows={q.data ?? []} showProject={names} />}
      </div>
    </>
  )
}

export function JobsPage() {
  const { workspace } = useSession()
  const names = useProjectNames()
  const q = useQuery({
    queryKey: ['experiments', 'ws-active', workspace.id], queryFn: () => api.workspaceExperiments(workspace.id, true),
    refetchInterval: 3000,
  })
  const workers = useQuery({ queryKey: ['workers'], queryFn: api.workers, refetchInterval: 10000 })
  const online = Object.entries(workers.data?.workers ?? {})
  return (
    <>
      <PageHeader title="Training jobs" />
      <div className="space-y-5 px-8 py-6">
        <Panel title="Workers">
          <div className="flex flex-wrap gap-4 px-4 py-3 text-[12px]">
            {!workers.data ? <span className="text-faint">Checking…</span>
              : !workers.data.reachable ? <span className="text-bad">The job queue can't be reached: {workers.data.error}</span>
                : online.length === 0 ? <span className="text-sun">No engine workers are online. Queued jobs wait until one starts.</span>
                  : online.map(([w, qs]) => <span key={w} className="flex items-center gap-2"><i className="size-1.5 rounded-full bg-ok" />{w}<span className="text-faint">{qs.join(', ')}</span></span>)}
            {workers.data?.reachable && Object.entries(workers.data.queued).filter(([, n]) => n > 0).map(([qn, n]) => <Badge key={qn}>{n} waiting in {qn}</Badge>)}
          </div>
        </Panel>
        {q.isSuccess && !q.data.length
          ? <Panel><Empty icon={<Timer />} title="No jobs are running">Queued and running training jobs across the workspace show up here.</Empty></Panel>
          : <ExperimentTable rows={(q.data ?? []).filter((e) => ACTIVE.includes(e.status))} showProject={names} />}
      </div>
    </>
  )
}

export function ModelsPage() {
  const { workspace } = useSession()
  const names = useProjectNames()
  const q = useQuery({ queryKey: ['experiments', 'ws', workspace.id], queryFn: () => api.workspaceExperiments(workspace.id) })
  const done = q.data?.filter((e) => e.status === 'completed') ?? []
  return (
    <>
      <PageHeader title="Models" />
      <div className="space-y-6 px-8 py-6">
        <section className="space-y-3">
          <h2 className="text-[13px] font-semibold">Base models for fine-tuning</h2>
          <BaseModelsPanel />
        </section>
        <h2 className="text-[13px] font-semibold">Trained models</h2>
        {q.isSuccess && !done.length ? <Panel><Empty icon={<Boxes />} title="No trained models yet">Every completed run saves a model you can download, export to ONNX, or test here.</Empty></Panel> : (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {done.map((e) => {
              const h = headline(e)
              return (
                <Link key={e.id} to={`/experiments/${e.id}`} className="group rounded-lg border border-line bg-panel p-4 transition-colors hover:border-line-strong">
                  <div className="flex items-start justify-between gap-2">
                    <p className="truncate font-medium group-hover:underline">{e.name}</p>
                    <Download className="size-3.5 shrink-0 text-faint" />
                  </div>
                  <p className="mt-0.5 text-[11px] text-faint">{names[e.project_id] ?? 'Project'} · {timeAgo(e.created_at)}</p>
                  <div className="mt-3 flex items-end justify-between">
                    <span className="text-[12px] text-dim">{e.algorithm.replace(/_/g, ' ')}</span>
                    {h && <span className="tabular text-right"><span className="block text-[10px] text-faint">{h[0]}</span><span className="text-lg font-semibold">{fmt(h[1])}</span></span>}
                  </div>
                </Link>
              )
            })}
          </div>
        )}
      </div>
    </>
  )
}
