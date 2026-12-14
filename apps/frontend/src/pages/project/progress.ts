import { useQuery } from '@tanstack/react-query'
import { headline } from '@/components/RunStatus'
import { ACTIVE, api, type Experiment, type Project } from '@/lib/api'
import { useLiveEvents } from '@/lib/live'
import { formatCount } from '@/lib/utils'

/** The project's workflow, in the order the work happens. */
export const STEP_LABEL: Record<string, string> = {
  data: 'Data',
  eda: 'Explore',
  preprocessing: 'Prepare',
  model: 'Model',
  finetune: 'Fine-tune',
  training: 'Train',
  evaluation: 'Evaluate',
  deploy: 'Deploy',
}
export const STEP_IDS = Object.keys(STEP_LABEL)

export type State = 'done' | 'active' | 'warn' | 'open'
export type StepStatus = { state: State; detail: string }

/** Runs of this project, shared with the Training tab's query so both stay in sync. */
export function useProjectRuns(projectId: string) {
  const q = useQuery({
    queryKey: ['experiments', projectId], queryFn: () => api.experiments(projectId),
    refetchInterval: (s) => (s.state.data?.some((e) => ACTIVE.includes(e.status)) ? 4000 : false),
  })
  useLiveEvents('projects', projectId, !!q.data?.some((e) => ACTIVE.includes(e.status)))
  return q
}

/** Completed runs, best headline score first (higher is better for every headline metric), then newest. */
export function bestRuns(runs: Experiment[]) {
  return runs.filter((e) => e.status === 'completed' && e.framework !== 'python').sort((a, b) => {
    const ha = headline(a)?.[1], hb = headline(b)?.[1]
    if (ha != null && hb != null && ha !== hb) return hb - ha
    if ((ha == null) !== (hb == null)) return ha == null ? 1 : -1
    return b.created_at.localeCompare(a.created_at)
  })
}

export const plural = (n: number, one: string, many = `${one}s`) => `${formatCount(n)} ${n === 1 ? one : many}`

/** Where each step stands, from the project's datasets, saved pipelines and runs. */
export function useProjectProgress(project: Project) {
  const datasets = useQuery({ queryKey: ['datasets', project.id], queryFn: () => api.datasets(project.id) })
  const pipelines = useQuery({ queryKey: ['pipelines', project.id], queryFn: () => api.pipelines(project.id) })
  const runsQ = useProjectRuns(project.id)
  const deps = useQuery({ queryKey: ['deployments', project.id], queryFn: () => api.deployments(project.id) })
  const catalog = useQuery({ queryKey: ['catalog'], queryFn: api.catalog, staleTime: Infinity })
  const algoName = (id: string) => catalog.data?.algorithms[id]?.label ?? id.replace(/_/g, ' ')
  // Code Studio scripts are runs too, but they sit outside this workflow.
  const runs: Experiment[] = (runsQ.data ?? []).filter((e) => e.framework !== 'python')
  const ready = datasets.isSuccess && runsQ.isSuccess

  const ds = datasets.data ?? []
  const rows = ds.reduce((n, d) => n + (d.versions.at(-1)?.row_count ?? 0), 0)
  const prepSteps = Math.max(0, ...(pipelines.data ?? []).map((p) => p.steps.length))
  const modelRuns = runs.filter((e) => e.framework !== 'finetune')
  const tuneRuns = runs.filter((e) => e.framework === 'finetune')
  const active = runs.filter((e) => ACTIVE.includes(e.status))
  const completed = runs.filter((e) => e.status === 'completed')
  const failed = runs.filter((e) => e.status === 'failed')
  const live = (deps.data ?? []).filter((d) => d.status === 'active')
  const latest = (list: Experiment[]) => [...list].sort((a, b) => b.created_at.localeCompare(a.created_at))[0]

  const status: Record<string, StepStatus> = {
    data: ds.length
      ? { state: 'done', detail: rows ? plural(rows, 'row') : plural(ds.length, 'dataset') }
      : { state: 'open', detail: 'Add a dataset' },
    // Exploring leaves nothing behind to check, so it never shows as done.
    eda: { state: 'open', detail: ds.length ? 'Charts and checks' : 'Needs data' },
    preprocessing: prepSteps
      ? { state: 'done', detail: plural(prepSteps, 'step') }
      : { state: 'open', detail: 'Optional' },
    model: modelRuns.length
      ? { state: 'done', detail: algoName(latest(modelRuns).algorithm) }
      : { state: 'open', detail: 'Not chosen' },
    finetune: tuneRuns.length
      ? { state: 'done', detail: plural(tuneRuns.length, 'run') }
      : { state: 'open', detail: 'No runs' },
    training: active.length
      ? { state: 'active', detail: `${formatCount(active.length)} running` }
      : completed.length
        ? { state: 'done', detail: `${formatCount(completed.length)} finished` }
        : failed.length
          ? { state: 'warn', detail: `${formatCount(failed.length)} failed` }
          : { state: 'open', detail: 'No runs' },
    evaluation: completed.length
      ? { state: 'done', detail: completed.length > 1 ? `${formatCount(completed.length)} to compare` : '1 result' }
      : { state: 'open', detail: 'After a run' },
    deploy: live.length
      ? { state: 'done', detail: `${formatCount(live.length)} live` }
      : (deps.data ?? []).length
        ? { state: 'open', detail: 'All stopped' }
        : { state: 'open', detail: completed.length ? 'Ready to deploy' : 'After a run' },
  }
  return { ready, status, datasets: ds, rows, runs, active, completed, failed, prepSteps, latestFailed: latest(failed), best: bestRuns(runs), live, deployments: deps.data ?? [] }
}
export type Progress = ReturnType<typeof useProjectProgress>
