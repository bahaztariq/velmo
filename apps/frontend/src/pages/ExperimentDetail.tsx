import { runFlow } from '@/lib/workflows'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Code2, Copy, Download, FileDown, Pause, Play, RotateCcw, Shuffle, Square, Trash2, Upload } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { ChartFrame, fmt, LineSeries } from '@/components/charts'
import { CodeDialog } from '@/components/CodeDialog'
import { DeployPanel } from '@/components/Deploy'
import { EvaluationView } from '@/components/Evaluation'
import { ForecastPredict } from '@/components/ForecastView'
import { Notes } from '@/components/Notes'
import { ChatTest, FineTuneCharts, Samples } from '@/components/FineTuneRun'
import { duration, StatusPill } from '@/components/RunStatus'
import { ScriptOutput } from '@/components/ScriptOutput'
import { Button } from '@/components/ui/button'
import { Input, Select, Textarea } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Meter, Panel } from '@/components/ui/misc'
import { ACTIVE, api, type ColumnSummary, type Experiment, type ExportFormat, type RowExplanation } from '@/lib/api'
import { useLiveEvents } from '@/lib/live'
import { formatBytes, timeAgo } from '@/lib/utils'

const EXPORTS: Record<string, { format: ExportFormat; label: string }[]> = {
  joblib: [{ format: 'onnx', label: 'ONNX' }, { format: 'pickle', label: 'Pickle' }],
  pt: [{ format: 'onnx', label: 'ONNX' }, { format: 'torchscript', label: 'TorchScript' }, { format: 'safetensors', label: 'safetensors' }],
  keras: [{ format: 'savedmodel', label: 'SavedModel' }],
  'hf-adapter': [{ format: 'merged', label: 'Merged model' }, { format: 'gguf', label: 'GGUF' }],
  hf: [{ format: 'gguf', label: 'GGUF' }],
}
const EXPORT_NOTE: Record<string, string> = {
  joblib: 'The ONNX file takes preprocessed features. The joblib file includes preprocessing.',
  pt: 'Exports take preprocessed inputs (scaled, one-hot encoded, or normalized images). model.pt includes the preprocessing.',
  keras: 'SavedModel takes preprocessed inputs. model.keras is the native Keras file.',
  'hf-adapter': 'The adapter loads on top of the base model with PEFT. Merged is a standalone Hugging Face model (safetensors). GGUF runs in llama.cpp, Ollama and LM Studio.',
  hf: 'A full Hugging Face model in safetensors. GGUF runs in llama.cpp, Ollama and LM Studio.',
}

export function ModelTest({ exp, classic }: { exp: Experiment; classic: boolean }) {
  if (exp.task === 'forecasting') return <ForecastPredict exp={exp} />
  if (exp.results?.input_shape?.length === 3) return <PredictImage exp={exp} />
  if (['dimensionality_reduction', 'clustering'].includes(exp.task))
    return <Panel><Empty title="No prediction form for this task">Open the run to inspect the fitted results.</Empty></Panel>
  return <Predict exp={exp} classic={classic} />
}

function PredictImage({ exp }: { exp: Experiment }) {
  const [file, setFile] = useState<File | null>(null)
  const run = useMutation({ mutationFn: (f: File) => api.predictImage(exp.id, f) })
  const top = run.data?.probabilities?.[0]
  return (
    <Panel title="Try the model">
      <div className="grid gap-4 p-4 lg:grid-cols-2">
        <div className="space-y-3">
          <p className="text-xs text-dim">Upload an image. It is resized and normalized the same way as the training images.</p>
          <label className="flex h-9 w-fit cursor-pointer items-center gap-2 rounded-md px-3 text-xs ring-1 ring-inset ring-line hover:bg-hover">
            <Upload className="size-3.5" />Choose image
            <input type="file" accept="image/*" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; if (f) { setFile(f); run.mutate(f) } }} />
          </label>
          {file && <img src={URL.createObjectURL(file)} alt="Uploaded" className="max-h-48 rounded-md border border-line" />}
        </div>
        <div className="space-y-2">
          <ErrorText error={run.error} />
          {run.isPending && <p className="text-xs text-dim">Predicting…</p>}
          {run.data && <p className="text-[13px]">Predicted class <span className="font-medium">{String(run.data.predictions[0])}</span></p>}
          {top && (
            <ul className="space-y-1.5">
              {Object.entries(top).map(([k, v]) => (
                <li key={k} className="space-y-1 text-[12px]">
                  <div className="flex justify-between"><span>{k}</span><span className="tabular text-dim">{(v * 100).toFixed(1)}%</span></div>
                  <Meter value={v * 100} />
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Panel>
  )
}

type Field = { name: string; kind: 'numeric' | 'categorical'; options: string[] }

/** One input per feature, typed from the training data, with a button to copy in a real row. */
function PredictForm({ exp, fields, values, onChange }: { exp: Experiment; fields: Field[]; values: Record<string, string>; onChange: (v: Record<string, string>) => void }) {
  const fill = useMutation({
    mutationFn: async () => {
      const ds = await api.dataset(exp.dataset_id!)
      const total = ds.versions.find((v) => v.version === exp.dataset_version)?.row_count ?? ds.versions.at(-1)?.row_count ?? 1
      const pv = await api.preview(ds.id, exp.dataset_version ?? undefined, Math.floor(Math.random() * Math.max(1, total)), 1)
      const row = pv.rows[0] ?? []
      return Object.fromEntries(fields.map((f) => { const k = pv.columns.indexOf(f.name); const v = k >= 0 ? row[k] : null; return [f.name, v == null ? '' : String(v)] }))
    },
    onSuccess: onChange,
  })
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {exp.dataset_id && <Button type="button" size="sm" onClick={() => fill.mutate()} disabled={fill.isPending}><Shuffle />{fill.isPending ? 'Loading…' : 'Fill from a real row'}</Button>}
        <Button type="button" size="sm" variant="ghost" onClick={() => onChange({})}>Clear</Button>
        <span className="text-[11px] text-faint">Empty fields are sent as missing; preprocessing fills them the same way as in training.</span>
      </div>
      <ErrorText error={fill.error} />
      <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
        {fields.map((f) => (
          <label key={f.name} className="block min-w-0 text-[12px] text-dim">
            <span className="flex items-baseline justify-between gap-2"><span className="truncate">{f.name}</span><span className="text-[11px] text-faint">{f.kind === 'numeric' ? 'number' : 'category'}</span></span>
            <Input className="mt-1" inputMode={f.kind === 'numeric' ? 'decimal' : undefined} list={f.options.length ? `opts-${f.name}` : undefined}
              value={values[f.name] ?? ''} placeholder={f.kind === 'numeric' ? 'Missing' : f.options[0] ? `e.g. ${f.options[0]}` : 'Missing'}
              onChange={(e) => onChange({ ...values, [f.name]: e.target.value })} />
            {f.options.length > 0 && <datalist id={`opts-${f.name}`}>{f.options.map((o) => <option key={o} value={o} />)}</datalist>}
          </label>
        ))}
      </div>
    </div>
  )
}

function Probabilities({ p }: { p: Record<string, number> }) {
  const rows = Object.entries(p).sort((a, b) => b[1] - a[1]).slice(0, 6)
  return (
    <div className="mt-2 space-y-1">
      {rows.map(([k, v], i) => (
        <div key={k} className="grid grid-cols-[minmax(0,8rem)_1fr_3.5rem] items-center gap-2">
          <span className="truncate text-dim">{k}</span>
          <div className="h-2 overflow-hidden rounded-full bg-line"><div className={i === 0 ? 'h-full rounded-full bg-accent' : 'h-full rounded-full bg-line-strong'} style={{ width: `${v * 100}%` }} /></div>
          <span className="tabular text-right">{(v * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  )
}

function Predict({ exp, classic }: { exp: Experiment; classic: boolean }) {
  const features: string[] = (exp.results?.features_in as string[]) ?? []
  const summary = useQuery({
    queryKey: ['eda', exp.dataset_id, 'summary', exp.dataset_version], enabled: !!exp.dataset_id && features.length > 0, retry: false,
    queryFn: () => api.eda<{ columns: ColumnSummary[] }>(exp.dataset_id!, 'summary', { version: exp.dataset_version ?? undefined }),
  })
  const byName = Object.fromEntries((summary.data?.columns ?? []).map((c) => [c.name, c]))
  const fields: Field[] = features.map((f) => ({ name: f, kind: byName[f]?.kind ?? 'numeric', options: byName[f]?.kind === 'categorical' ? (byName[f].top ?? []).map((t) => t.value) : [] }))
  const [mode, setMode] = useState<'form' | 'json'>(features.length ? 'form' : 'json')
  const [values, setValues] = useState<Record<string, string>>({})
  const [text, setText] = useState(() => JSON.stringify([Object.fromEntries(features.map((f) => [f, null]))], null, 2))
  const [explain, setExplain] = useState(false)
  const formRow = () => Object.fromEntries(fields.map((f) => {
    const v = (values[f.name] ?? '').trim()
    return [f.name, v === '' ? null : f.kind === 'numeric' && !Number.isNaN(Number(v)) ? Number(v) : v]
  }))
  const run = useMutation({ mutationFn: () => api.predict(exp.id, mode === 'form' ? [formRow()] : JSON.parse(text), classic && explain) })
  return (
    <>
    <Panel title="Try the model" action={features.length > 0 && (
      <div className="flex gap-1" role="tablist" aria-label="Input mode">
        {(['form', 'json'] as const).map((m) => (
          <button key={m} type="button" role="tab" aria-selected={mode === m} onClick={() => setMode(m)}
            className={mode === m ? 'h-6 rounded bg-hover px-2 text-[11px] text-fg' : 'h-6 rounded px-2 text-[11px] text-dim hover:text-fg'}>{m === 'form' ? 'Form' : 'JSON (many rows)'}</button>
        ))}
      </div>
    )}>
      <form className="grid gap-4 p-4 lg:grid-cols-[3fr_2fr]" onSubmit={(e) => { e.preventDefault(); run.mutate() }}>
        <div className="min-w-0 space-y-3">
          {mode === 'form'
            ? <PredictForm exp={exp} fields={fields} values={values} onChange={setValues} />
            : <>
                <p className="text-xs text-dim">Rows as JSON. Use the original column names; preprocessing runs automatically.</p>
                <Textarea spellCheck={false} className="min-h-40 font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} />
              </>}
          <div className="flex flex-wrap items-center gap-4">
            <Button variant="primary" disabled={run.isPending}>{run.isPending ? 'Predicting…' : 'Predict'}</Button>
            {classic && <label className="flex items-center gap-2 text-xs text-dim"><input type="checkbox" className="accent-[var(--color-accent)]" checked={explain} onChange={(e) => setExplain(e.target.checked)} />Explain the prediction (SHAP)</label>}
          </div>
        </div>
        <div className="min-w-0 space-y-2" aria-live="polite">
          <p className="text-[12px] font-medium">Prediction</p>
          <ErrorText error={run.error} />
          {!run.data && !run.error && <p className="rounded-md border border-dashed border-line px-3 py-6 text-center text-[12px] text-faint">Fill in the fields and press Predict.</p>}
          {run.data && (
            <ul className="space-y-1.5 text-[12px]">
              {run.data.predictions.map((p, i) => (
                <li key={i} className="rounded-md border border-line px-3 py-2">
                  {run.data.predictions.length > 1 && <span className="text-faint">Row {i + 1}: </span>}
                  <span className="text-[15px] font-semibold">{Array.isArray(p) ? p.map((v) => Number(v).toFixed(3)).join(', ') : p && typeof p === 'object' ? Object.entries(p).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ') : typeof p === 'number' ? fmt(p) : String(p)}</span>
                  {run.data.probabilities?.[i] && <Probabilities p={run.data.probabilities[i]} />}
                  {run.data.explanations?.[i] && <RowContrib e={run.data.explanations[i]} />}
                </li>
              ))}
            </ul>
          )}
          {run.data && explain && classic && run.data.explanations == null && <p className="text-[11px] text-faint">This model has no saved background rows, so rows can't be explained. Retrain it to add them.</p>}
        </div>
      </form>
    </Panel>
    {classic && <BatchPredict exp={exp} />}
    </>
  )
}

/** Top feature contributions for one row, as signed bars around zero. */
function RowContrib({ e }: { e: RowExplanation }) {
  const top = Math.max(1e-9, ...e.contributions.map((c) => Math.abs(c.shap)))
  return (
    <div className="mt-2 space-y-1 border-t border-line pt-2">
      <p className="text-[11px] text-faint">Starts from the average output {e.base.toFixed(3)}; each feature pushes it up or down. Feature values are shown after preprocessing (scaled, one-hot encoded).</p>
      {e.contributions.map((c) => (
        <div key={c.feature} className="grid grid-cols-[minmax(0,10rem)_1fr_4rem] items-center gap-2">
          <span className="truncate text-dim" title={`${c.feature} = ${String(c.value)}`}>{c.feature} = {typeof c.value === 'number' ? fmt(c.value) : String(c.value)}</span>
          <div className="relative h-2">
            <div className="absolute inset-y-0 left-1/2 w-px bg-line" />
            <div className={c.shap >= 0 ? 'absolute inset-y-0 left-1/2 rounded-r bg-chart-1' : 'absolute inset-y-0 right-1/2 rounded-l bg-chart-2'} style={{ width: `${(Math.abs(c.shap) / top) * 50}%` }} />
          </div>
          <span className="tabular text-right">{c.shap >= 0 ? '+' : ''}{c.shap.toFixed(3)}</span>
        </div>
      ))}
    </div>
  )
}

/** Score a whole file or dataset; the result is saved as a new dataset in the project. */
function BatchPredict({ exp }: { exp: Experiment }) {
  const qc = useQueryClient()
  const datasets = useQuery({ queryKey: ['datasets', exp.project_id], queryFn: () => api.datasets(exp.project_id) })
  const tables = (datasets.data ?? []).filter((d) => !['images', 'text'].includes(d.format))
  const [dsId, setDsId] = useState('')
  const run = useMutation({
    mutationFn: (src: { file?: File; datasetId?: string }) => api.predictBatch(exp.id, src),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['datasets', exp.project_id] }),
  })
  return (
    <Panel title="Predict a whole table">
      <div className="space-y-3 p-4">
        <p className="text-xs text-dim">Adds a prediction column{exp.task === 'classification' ? ' and one probability column per class' : ''} to every row. The result is saved as a new dataset in this project.</p>
        <div className="flex flex-wrap items-center gap-2">
          <Select className="w-64" value={dsId} onChange={(e) => setDsId(e.target.value)} aria-label="Dataset to score">
            <option value="">Choose a dataset…</option>
            {tables.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </Select>
          <Button onClick={() => run.mutate({ datasetId: dsId })} disabled={!dsId || run.isPending}><Play />Predict dataset</Button>
          <span className="text-xs text-faint">or</span>
          <label className="flex h-8 cursor-pointer items-center gap-2 rounded-md px-3 text-xs ring-1 ring-inset ring-line hover:bg-hover">
            <Upload className="size-3.5" />Upload a file
            <input type="file" accept=".csv,.parquet,.json,.jsonl,.xlsx,.xls,.tsv" className="sr-only" disabled={run.isPending}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) run.mutate({ file: f }); e.target.value = '' }} />
          </label>
        </div>
        {run.isPending && <p className="text-xs text-dim">Predicting on the classic worker…</p>}
        <ErrorText error={run.error} />
        {run.data && (
          <p className="text-[13px]">Saved <Link className="font-medium text-accent hover:underline" to={`/datasets/${run.data.id}`}>{run.data.name}</Link>
            {run.data.versions?.[0]?.row_count != null && <span className="text-dim"> with {run.data.versions[0].row_count.toLocaleString()} rows</span>}.</p>
        )}
      </div>
    </Panel>
  )
}

export function ExperimentDetailPage() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const qc = useQueryClient()
  const [showCode, setShowCode] = useState(false)
  const q = useQuery({
    queryKey: ['experiment', id], queryFn: () => api.experiment(id),
    refetchInterval: (s) => (s.state.data && ACTIVE.includes(s.state.data.status) ? 4000 : false),
  })
  const exp = q.data
  const active = !!exp && ACTIVE.includes(exp.status)
  useLiveEvents('experiments', id, active)
  const series = useQuery({ queryKey: ['metrics', id], queryFn: () => api.experimentMetrics(id), enabled: !!exp, refetchInterval: active ? 5000 : false })
  const artifacts = useQuery({ queryKey: ['artifacts', id], queryFn: () => api.artifacts(id), enabled: exp?.status === 'completed' })
  const me = useQuery({ queryKey: ['me'], queryFn: api.me })
  const project = useQuery({ queryKey: ['project', exp?.project_id], queryFn: () => api.project(exp!.project_id), enabled: !!exp })
  const refresh = () => { qc.invalidateQueries({ queryKey: ['experiment', id] }); qc.invalidateQueries({ queryKey: ['experiments'] }) }
  const cancel = useMutation({ mutationFn: () => api.cancelExperiment(id), onSuccess: refresh })
  const pause = useMutation({ mutationFn: () => api.pauseExperiment(id), onSuccess: refresh })
  const resume = useMutation({ mutationFn: () => api.resumeExperiment(id), onSuccess: refresh })
  const rerun = useMutation({ mutationFn: () => api.reproduceExperiment(id), onSuccess: (e) => { refresh(); nav(`/experiments/${e.id}`) } })
  const remove = useMutation({ mutationFn: () => api.deleteExperiment(id), onSuccess: () => { refresh(); nav(exp ? `/projects/${exp.project_id}/experiments` : '/experiments') } })
  if (q.isError) return <div className="p-8"><Empty title="Run not found">It may have been deleted, or you don't have access.</Empty></div>
  if (!exp) return null
  // Forecasters are saved as joblib too, but they have no feature table to export to ONNX.
  const model = exp?.task === 'forecasting' ? undefined : artifacts.data?.find((a) => a.format in EXPORTS)
  const deep = exp.framework === 'pytorch' || exp.framework === 'keras'
  const ft = exp.framework === 'finetune'
  const pausable = deep || ft
  const script = exp.framework === 'python'
  const cfg = exp.config
  return (
    <>
      <PageHeader
        crumbs={<>
          <Link to="/projects" className="hover:text-fg">Projects</Link><span className="mx-1.5">/</span>
          <Link to={`/projects/${exp.project_id}/experiments`} className="hover:text-fg">{project.data?.name ?? 'Project'}</Link>
        </>}
        title={<span className="flex items-center gap-3">{exp.name}<StatusPill status={exp.status} /></span>}
        actions={<div className="flex flex-wrap gap-2">
          {!script && exp.status === 'completed' && !['clustering', 'dimensionality_reduction'].includes(exp.task) &&
            <Button variant="primary" onClick={() => nav(`/projects/${exp.project_id}/${ft ? 'playground' : 'test'}?flow=${runFlow(exp)}&run=${exp.id}`)}>Test model</Button>}
          {pausable && (exp.status === 'running' || exp.status === 'preparing') && <Button onClick={() => pause.mutate()} disabled={pause.isPending} title="Stops at the next step and keeps a checkpoint"><Pause />Pause</Button>}
          {exp.status === 'paused' && <Button variant="primary" onClick={() => resume.mutate()} disabled={resume.isPending} title="Continues from the last checkpoint"><Play />Resume</Button>}
          {active && <Button onClick={() => cancel.mutate()} disabled={cancel.isPending}><Square />Cancel</Button>}
          {!active && <Button onClick={() => rerun.mutate()} disabled={rerun.isPending} title="Same data version, settings and seed"><RotateCcw />Run again</Button>}
          {!active && <Button variant="danger" onClick={() => { if (confirm('Delete this run and its saved model files?')) remove.mutate() }}><Trash2 />Delete</Button>}
        </div>}
      />
      <div className="space-y-5 px-8 py-6">
        <ErrorText error={cancel.error ?? pause.error ?? resume.error ?? rerun.error ?? remove.error} />
        {active && (
          <Panel>
            <div className="space-y-2 p-4">
              <div className="flex justify-between text-[12px]"><span className="text-dim">{exp.message || 'Waiting'}</span><span className="tabular">{Math.round(exp.progress * 100)}%</span></div>
              <Meter value={exp.progress * 100} />
              {exp.status === 'queued' && <p className="text-[11px] text-faint">Queued {exp.queued_at ? timeAgo(exp.queued_at) : ''}. If this doesn't start, run kerniq status on the server and check that the {ft ? 'fine-tuning' : deep ? (exp.framework === 'pytorch' ? 'PyTorch' : 'Keras') : 'classic ML'} worker is running.</p>}
            </div>
          </Panel>
        )}
        {exp.status === 'paused' && (
          <Panel>
            <div className="space-y-2 p-4">
              <div className="flex justify-between text-[12px]"><span className="text-dim">{exp.message || 'Paused'}</span><span className="tabular">{Math.round(exp.progress * 100)}%</span></div>
              <Meter value={exp.progress * 100} />
              <p className="text-[11px] text-faint">Paused with its checkpoint saved. Resume continues from the last {ft ? 'checkpoint' : 'finished epoch'}.</p>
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
            {ft && <FineTuneCharts exp={exp.status === 'completed' ? exp : { ...exp, metrics: {} }} series={series.data} />}
            {ft && exp.status === 'completed' && <><ChatTest exp={exp} /><Samples exp={exp} /></>}
            {script && <ScriptOutput runId={exp.id} />}
            {script && series.data && Object.keys(series.data).length > 0 && (
              <div className="grid gap-4 lg:grid-cols-2">
                {Object.entries(series.data).map(([k, v]) => <ChartFrame key={k} title={k.replace(/_/g, ' ')} note="Logged with kerniq.log_metric"><LineSeries series={{ [k]: v }} xLabel="step" /></ChartFrame>)}
              </div>
            )}
            {script && <Panel title="Script"><pre className="max-h-[480px] overflow-auto p-4 font-mono text-[12px]">{cfg.code}</pre></Panel>}
            {!ft && !script && exp.status === 'completed' && <EvaluationView exp={exp} series={series.data} />}
            {!ft && !script && (active || exp.status === 'paused') && series.data && Object.keys(series.data).length > 0 && <EvaluationView exp={{ ...exp, results: {}, metrics: {} }} series={series.data} />}
            {!ft && !script && exp.status === 'completed' && exp.task !== 'dimensionality_reduction' && exp.task !== 'clustering' && <ModelTest key={exp.id} exp={exp} classic={model?.format === 'joblib'} />}
            {!script && exp.status === 'completed' && artifacts.data?.some((a) => a.kind === 'model') && <DeployPanel exp={exp} />}
          </div>
          <div className="space-y-4">
            <Panel title="Run details">
              <dl className="divide-y divide-line text-[12px]">
                {[
                  [deep ? 'Network' : ft ? 'Method' : 'Algorithm', exp.algorithm.replace(/_/g, ' ')],
                  ...(ft ? [['Base model', cfg.base_model?.ref ?? '—'], ['Backend', cfg.backend ?? 'transformers'], ['Data format', exp.results?.format_used ?? cfg.data?.format ?? '—'], ['Device', exp.results?.device ?? '—']] : []),
                  ...(deep ? [['Framework', exp.framework === 'pytorch' ? 'PyTorch' : 'Keras'], ['Parameters', exp.metrics.parameters?.toLocaleString() ?? '—'], ['Epochs run', exp.metrics.epochs_run ?? '—'], ['Device', exp.results?.device ?? '—']] : []),
                  ['Task', exp.task.replace(/_/g, ' ')],
                  ['Dataset', exp.dataset_id ? <Link key="d" to={`/datasets/${exp.dataset_id}`} className="hover:underline">version {exp.dataset_version}</Link> : '—'],
                  ...(ft ? [] : [['Target', cfg.target ?? '—']]),
                  ['Seed', cfg.seed],
                  ['Duration', duration(exp)],
                  ['Worker', exp.worker || '—'],
                  ...(ft ? [['Rows (train / eval)', exp.metrics.train_rows != null ? `${exp.metrics.train_rows} / ${exp.metrics.eval_rows ?? 0}` : '—']] : []),
                  ...(ft ? [] : [['Rows (train / val / test)', exp.results?.split_sizes ? `${exp.results.split_sizes.train} / ${exp.results.split_sizes.validation} / ${exp.results.split_sizes.test}` : '—']]),
                  ['Created', new Date(exp.created_at).toLocaleString()],
                ].map(([k, v]) => <div key={String(k)} className="flex justify-between gap-3 px-4 py-2"><dt className="text-dim">{k}</dt><dd className="truncate text-right">{v}</dd></div>)}
              </dl>
              {exp.parent_id && <p className="border-t border-line px-4 py-2 text-[11px] text-faint">Rerun of <Link className="hover:underline" to={`/experiments/${exp.parent_id}`}>an earlier run</Link></p>}
            </Panel>
            {exp.status === 'completed' && (
              <ModelFiles exp={exp} key={exp.id} />
            )}
            <Panel title="Configuration" action={<span className="flex gap-1">
              {['sklearn', 'pytorch', 'keras'].includes(exp.framework) && <Button size="sm" variant="ghost" onClick={() => setShowCode(true)}><Code2 />Code</Button>}
              <Button size="icon" variant="ghost" aria-label="Copy configuration" onClick={() => navigator.clipboard.writeText(JSON.stringify(cfg, null, 2))}><Copy /></Button></span>}>
              <pre className="max-h-80 overflow-auto p-4 font-mono text-[11px] text-dim">{JSON.stringify(cfg, null, 2)}</pre>
            </Panel>
            <Notes expId={exp.id} me={me.data?.id} />
            <CodeDialog open={showCode} onOpenChange={setShowCode} title={`${exp.name} as code`} load={() => api.experimentCode(exp.id)} />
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


export function ModelFiles({ exp }: { exp: Experiment }) {
  const id = exp.id
  const qc = useQueryClient()
  const artifacts = useQuery({ queryKey: ['artifacts', id], queryFn: () => api.artifacts(id) })
  const model = exp.task === 'forecasting' ? undefined : artifacts.data?.find(a => a.format in EXPORTS)
  const [gguf, setGguf] = useState('f16')
  const exportTo = useMutation({ mutationFn: (v: { art: string; format: ExportFormat }) => api.exportArtifact(v.art, v.format, v.format === 'gguf' ? gguf : undefined), onSuccess: () => qc.invalidateQueries({ queryKey: ['artifacts', id] }) })

  if (artifacts.isError) return <ErrorText error={artifacts.error} />
  return (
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
        <div className="flex flex-wrap items-center gap-2 border-t border-line p-3">
          {EXPORTS[model.format].some((f) => f.format === 'gguf') && (
            <select aria-label="GGUF type" className="h-7 rounded-md bg-transparent px-2 text-[12px] ring-1 ring-inset ring-line" value={gguf} onChange={(e) => setGguf(e.target.value)}>
              {['f16', 'bf16', 'q8_0', 'f32'].map((o) => <option key={o}>{o}</option>)}
            </select>
          )}
          {EXPORTS[model.format].filter((f) => !artifacts.data?.some((a) => a.format === (f.format === 'gguf' ? `gguf-${gguf}` : f.format))).map((f) => (
            <Button key={f.format} size="sm" onClick={() => exportTo.mutate({ art: model.id, format: f.format })} disabled={exportTo.isPending}><FileDown />{exportTo.isPending && exportTo.variables?.format === f.format ? 'Exporting…' : f.label}</Button>
          ))}
        </div>
      )}
      <div className="px-3 pb-3"><ErrorText error={exportTo.error} /></div>
      {model && <p className="border-t border-line px-4 py-2 text-[11px] text-faint">{EXPORT_NOTE[model.format]}</p>}
    </Panel>
  )
}
