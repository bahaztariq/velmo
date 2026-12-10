import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Copy, Download, FileDown, RotateCcw, Square, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { EvaluationView } from '@/components/Evaluation'
import { duration, StatusPill } from '@/components/RunStatus'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Meter, Panel } from '@/components/ui/misc'
import { ACTIVE, api, type Experiment } from '@/lib/api'
import { useLiveEvents } from '@/lib/live'
import { formatBytes, timeAgo } from '@/lib/utils'

function Predict({ exp }: { exp: Experiment }) {
  const features: string[] = (exp.results?.features_in as string[]) ?? []
  const [text, setText] = useState(() => JSON.stringify([Object.fromEntries(features.map((f) => [f, null]))], null, 2))
  const run = useMutation({ mutationFn: () => api.predict(exp.id, JSON.parse(text)) })
  return (
    <Panel title="Try the model">
      <div className="grid gap-4 p-4 lg:grid-cols-2">
        <div className="space-y-2">
          <p className="text-xs text-dim">Rows as JSON. Use the original column names; preprocessing runs automatically.</p>
          <Textarea spellCheck={false} className="min-h-40 font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} />
          <Button onClick={() => run.mutate()} disabled={run.isPending}>{run.isPending ? 'Predicting…' : 'Predict'}</Button>
        </div>
        <div className="space-y-2">
          <ErrorText error={run.error} />
          {run.data && (
            <ul className="space-y-1.5 text-[12px]">
              {run.data.predictions.map((p, i) => (
                <li key={i} className="rounded-md border border-line px-3 py-2">
                  <span className="text-faint">Row {i + 1}: </span><span className="font-medium">{Array.isArray(p) ? p.map((v) => Number(v).toFixed(3)).join(', ') : String(p)}</span>
                  {run.data.probabilities?.[i] && <span className="ml-2 text-dim">{Object.entries(run.data.probabilities[i]).map(([k, v]) => `${k} ${(v * 100).toFixed(1)}%`).join(' · ')}</span>}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Panel>
  )
}

export function ExperimentDetailPage() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ['experiment', id], queryFn: () => api.experiment(id),
    refetchInterval: (s) => (s.state.data && ACTIVE.includes(s.state.data.status) ? 4000 : false),
  })
  const exp = q.data
  const active = !!exp && ACTIVE.includes(exp.status)
  useLiveEvents('experiments', id, active)
  const series = useQuery({ queryKey: ['metrics', id], queryFn: () => api.experimentMetrics(id), enabled: !!exp, refetchInterval: active ? 5000 : false })
  const artifacts = useQuery({ queryKey: ['artifacts', id], queryFn: () => api.artifacts(id), enabled: exp?.status === 'completed' })
  const project = useQuery({ queryKey: ['project', exp?.project_id], queryFn: () => api.project(exp!.project_id), enabled: !!exp })
  const refresh = () => { qc.invalidateQueries({ queryKey: ['experiment', id] }); qc.invalidateQueries({ queryKey: ['experiments'] }) }
  const cancel = useMutation({ mutationFn: () => api.cancelExperiment(id), onSuccess: refresh })
  const rerun = useMutation({ mutationFn: () => api.reproduceExperiment(id), onSuccess: (e) => { refresh(); nav(`/experiments/${e.id}`) } })
  const remove = useMutation({ mutationFn: () => api.deleteExperiment(id), onSuccess: () => { refresh(); nav(exp ? `/projects/${exp.project_id}/experiments` : '/experiments') } })
  const exportTo = useMutation({ mutationFn: (v: { art: string; format: 'pickle' | 'onnx' }) => api.exportArtifact(v.art, v.format), onSuccess: () => qc.invalidateQueries({ queryKey: ['artifacts', id] }) })

  if (q.isError) return <div className="p-8"><Empty title="Run not found">It may have been deleted, or you don't have access.</Empty></div>
  if (!exp) return null
  const model = artifacts.data?.find((a) => a.format === 'joblib')
  const cfg = exp.config
  return (
    <>
      <PageHeader
        crumbs={<>
          <Link to="/projects" className="hover:text-fg">Projects</Link><span className="mx-1.5">/</span>
          <Link to={`/projects/${exp.project_id}/experiments`} className="hover:text-fg">{project.data?.name ?? 'Project'}</Link>
        </>}
        title={<span className="flex items-center gap-3">{exp.name}<StatusPill status={exp.status} /></span>}
        actions={<div className="flex gap-2">
          {active && <Button onClick={() => cancel.mutate()} disabled={cancel.isPending}><Square />Cancel</Button>}
          {!active && <Button onClick={() => rerun.mutate()} disabled={rerun.isPending} title="Same data version, settings and seed"><RotateCcw />Run again</Button>}
          {!active && <Button variant="danger" onClick={() => { if (confirm('Delete this run and its saved model files?')) remove.mutate() }}><Trash2 />Delete</Button>}
        </div>}
      />
      <div className="space-y-5 px-8 py-6">
        <ErrorText error={cancel.error ?? rerun.error ?? remove.error} />
        {active && (
          <Panel>
            <div className="space-y-2 p-4">
              <div className="flex justify-between text-[12px]"><span className="text-dim">{exp.message || 'Waiting'}</span><span className="tabular">{Math.round(exp.progress * 100)}%</span></div>
              <Meter value={exp.progress * 100} />
              {exp.status === 'queued' && <p className="text-[11px] text-faint">Queued {exp.queued_at ? timeAgo(exp.queued_at) : ''}. If this doesn't start, check that the classic ML worker is running in Compute.</p>}
            </div>
          </Panel>
        )}
        {exp.status === 'failed' && (
          <Panel title="Why it failed">
            <pre className="overflow-auto whitespace-pre-wrap p-4 font-mono text-[12px] text-bad">{exp.error || 'No error message was recorded.'}</pre>
          </Panel>
        )}

        <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
          <div className="min-w-0 space-y-4">
            {exp.status === 'completed' && <EvaluationView exp={exp} series={series.data} />}
            {active && series.data && Object.keys(series.data).length > 0 && <EvaluationView exp={{ ...exp, results: {}, metrics: {} }} series={series.data} />}
            {exp.status === 'completed' && exp.task !== 'dimensionality_reduction' && exp.task !== 'clustering' && <Predict exp={exp} />}
          </div>
          <div className="space-y-4">
            <Panel title="Run details">
              <dl className="divide-y divide-line text-[12px]">
                {[
                  ['Algorithm', exp.algorithm.replace(/_/g, ' ')],
                  ['Task', exp.task.replace(/_/g, ' ')],
                  ['Dataset', exp.dataset_id ? <Link key="d" to={`/datasets/${exp.dataset_id}`} className="hover:underline">version {exp.dataset_version}</Link> : '—'],
                  ['Target', cfg.target ?? '—'],
                  ['Seed', cfg.seed],
                  ['Duration', duration(exp)],
                  ['Worker', exp.worker || '—'],
                  ['Rows (train / val / test)', exp.results?.split_sizes ? `${exp.results.split_sizes.train} / ${exp.results.split_sizes.validation} / ${exp.results.split_sizes.test}` : '—'],
                  ['Created', new Date(exp.created_at).toLocaleString()],
                ].map(([k, v]) => <div key={String(k)} className="flex justify-between gap-3 px-4 py-2"><dt className="text-dim">{k}</dt><dd className="truncate text-right">{v}</dd></div>)}
              </dl>
              {exp.parent_id && <p className="border-t border-line px-4 py-2 text-[11px] text-faint">Rerun of <Link className="hover:underline" to={`/experiments/${exp.parent_id}`}>an earlier run</Link></p>}
            </Panel>
            {exp.status === 'completed' && (
              <Panel title="Model files">
                <ul className="divide-y divide-line">
                  {artifacts.data?.map((a) => (
                    <li key={a.id} className="flex items-center gap-2 px-4 py-2 text-[12px]">
                      <Badge>{a.format}</Badge><span className="flex-1 text-dim">{formatBytes(a.size_bytes)}</span>
                      <a href={api.artifactUrl(a.id)} className="text-dim hover:text-fg" aria-label={`Download ${a.format}`}><Download className="size-3.5" /></a>
                    </li>
                  ))}
                </ul>
                {model && (
                  <div className="flex gap-2 border-t border-line p-3">
                    {(['onnx', 'pickle'] as const).filter((f) => !artifacts.data?.some((a) => a.format === f)).map((f) => (
                      <Button key={f} size="sm" onClick={() => exportTo.mutate({ art: model.id, format: f })} disabled={exportTo.isPending}><FileDown />Export {f.toUpperCase()}</Button>
                    ))}
                  </div>
                )}
                <div className="px-3 pb-3"><ErrorText error={exportTo.error} /></div>
                {artifacts.data?.some((a) => a.format === 'onnx') && <p className="border-t border-line px-4 py-2 text-[11px] text-faint">The ONNX file takes preprocessed features. The joblib file includes preprocessing.</p>}
              </Panel>
            )}
            <Panel title="Configuration" action={<Button size="icon" variant="ghost" aria-label="Copy configuration" onClick={() => navigator.clipboard.writeText(JSON.stringify(cfg, null, 2))}><Copy /></Button>}>
              <pre className="max-h-80 overflow-auto p-4 font-mono text-[11px] text-dim">{JSON.stringify(cfg, null, 2)}</pre>
            </Panel>
            {Object.keys(exp.hardware ?? {}).length > 0 && (
              <Panel title="Hardware used">
                <pre className="overflow-auto p-4 font-mono text-[11px] text-dim">{JSON.stringify(exp.hardware, null, 2)}</pre>
              </Panel>
            )}
          </div>
        </div>
      </div>
    </>
  )
}
