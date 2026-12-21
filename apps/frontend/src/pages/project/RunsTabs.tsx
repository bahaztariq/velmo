import { useQuery } from '@tanstack/react-query'
import { FlaskConical, Timer } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { EvaluationView } from '@/components/Evaluation'
import { ExperimentTable } from '@/components/ExperimentTable'
import { Select } from '@/components/ui/input'
import { Empty, Panel } from '@/components/ui/misc'
import { ACTIVE, api, type Experiment, type Project } from '@/lib/api'
import { useLiveEvents } from '@/lib/live'

function useRuns(projectId: string) {
  const q = useQuery({
    queryKey: ['experiments', projectId], queryFn: () => api.experiments(projectId),
    refetchInterval: (s) => (s.state.data?.some((e) => ACTIVE.includes(e.status)) ? 4000 : false),
  })
  useLiveEvents('projects', projectId, !!q.data?.some((e) => ACTIVE.includes(e.status)))
  return q
}

export function TrainingTab({ project, setup }: { project: Project; setup: string }) {
  const q = useRuns(project.id)
  const active = q.data?.filter((e) => ACTIVE.includes(e.status)) ?? []
  const recent = q.data?.filter((e) => !ACTIVE.includes(e.status)).slice(0, 5) ?? []
  return (
    <div className="space-y-5">
      <h2 className="text-[13px] font-medium">Running and queued</h2>
      {active.length ? <ExperimentTable rows={active} /> : <Panel><Empty icon={<Timer />} title="Nothing is training">Start a run from <Link className="underline" to={setup}>training setup</Link>.</Empty></Panel>}
      {recent.length > 0 && <><h2 className="text-[13px] font-medium">Recently finished</h2><ExperimentTable rows={recent} /></>}
    </div>
  )
}

export function ExperimentsTab({ project }: { project: Project }) {
  const q = useRuns(project.id)
  if (q.isSuccess && !q.data.length) return <Panel><Empty icon={<FlaskConical />} title="No runs yet">Every training run is recorded here with its data version, settings, metrics and model files.</Empty></Panel>
  return <ExperimentTable rows={q.data ?? []} />
}

export function EvaluationTab({ project, completed }: { project: Project; completed: Experiment[] }) {
  const q = useRuns(project.id)
  const done = completed
  const [id, setId] = useState('')
  useEffect(() => { if (!id && done.length) setId(done[0].id) }, [done, id])
  const exp = useQuery({ queryKey: ['experiment', id], queryFn: () => api.experiment(id), enabled: !!id })
  const series = useQuery({ queryKey: ['metrics', id], queryFn: () => api.experimentMetrics(id), enabled: !!id })
  if (q.isSuccess && !done.length) return <Panel><Empty title="No finished runs to evaluate">Results show up here when a run completes.</Empty></Panel>
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <Select value={id} onChange={(e) => setId(e.target.value)} className="max-w-80">{done.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}</Select>
        {id && <Link to={`/experiments/${id}`} className="text-xs text-dim hover:text-fg">Open run</Link>}
      </div>
      {exp.data && <EvaluationView exp={exp.data} series={series.data} />}
    </div>
  )
}
