import { useDatasetChoice } from '@/lib/selection'
import { useMutation, useQuery } from '@tanstack/react-query'
import { AlertTriangle, Code2, Play, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router'
import { CodeDialog } from '@/components/CodeDialog'
import { columnsOf, DatasetSelect, useTabularDatasets } from '@/components/DatasetSelect'
import { ParamInput } from '@/components/ParamInput'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type ParamSpec, type Project, type Step } from '@/lib/api'
import { cn } from '@/lib/utils'
import { AutoMLForm } from './AutoMLForm'
import { ForecastForm } from './ForecastForm'
import { NetworkBuilder } from './NetworkBuilder'
import { StepsSummary, stripIds } from './PreprocessTab'
import { usePipeline } from '@/hooks/usePipeline'
import { PipelinePicker } from './PipelinePicker'

const TASK_LABEL: Record<string, string> = {
  classification: 'Classification', regression: 'Regression', clustering: 'Clustering',
  dimensionality_reduction: 'Dimensionality reduction', anomaly_detection: 'Anomaly detection',
}
const RECOMMENDED: Step[] = [
  { type: 'impute', params: { strategy: 'median' } },
  { type: 'encode', params: { method: 'onehot' } },
  { type: 'scale', params: { method: 'standard' } },
]
type Range = { min: number; max: number } | (string | number | boolean)[]
const searchable = (p: ParamSpec) => ['int', 'float', 'choice'].includes(p.type) && !(p.type !== 'choice' && (p.min == null || p.max == null)) && !['n_jobs', 'verbose'].includes(p.name)

const MANY_FITS = 1000

/** How many models a search trains. Mirrors the classic engine: ranges become 5 points on a grid, and search uses 3 folds by default. */
function searchSize(method: string, space: Record<string, Range>, specs: ParamSpec[], trials: number, folds: number, repeats: number) {
  const grid = Object.entries(space).reduce((n, [name, r]) => {
    if (Array.isArray(r)) return n * r.length
    const p = specs.find((s) => s.name === name)
    const points = [0, 1, 2, 3, 4].map((i) => (p?.log && r.min > 0 ? r.min * (r.max / r.min) ** (i / 4) : r.min + ((r.max - r.min) * i) / 4))
    return n * (p?.type === 'int' ? new Set(points.map(Math.round)).size : points.length)
  }, 1)
  const combinations = method === 'grid' ? grid : trials
  const rounds = Math.max(2, folds || 3) * repeats
  return { combinations, rounds, fits: combinations * rounds }
}

export function ModelTab({ project, flow, transform }: { project: Project; flow: string; transform: boolean }) {
  const [forecast, setForecast] = useState(false)
  if (flow === 'automl') return <AutoMLForm project={project} />
  if (flow === 'neural') return <NetworkBuilder project={project} transform={transform} />
  return <div className="space-y-4">
    <div className="flex gap-2">
      <Button aria-pressed={!forecast} variant={forecast ? 'ghost' : 'secondary'} onClick={() => setForecast(false)}>Classic ML</Button>
      <Button aria-pressed={forecast} variant={forecast ? 'secondary' : 'ghost'} onClick={() => setForecast(true)}>Forecasting</Button>
    </div>
    {forecast ? <ForecastForm project={project} /> : <ClassicModel project={project} />}
  </div>
}

function ClassicModel({ project }: { project: Project }) {
  const nav = useNavigate()
  const catalog = useQuery({ queryKey: ['catalog'], queryFn: api.catalog, staleTime: Infinity })
  const datasets = useTabularDatasets(project.id)
  const [dsId, setDsId] = useDatasetChoice(datasets.data)
  const [task, setTask] = useState('classification')
  const [algorithm, setAlgorithm] = useState('random_forest')
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<string[]>([])
  const pipeline = usePipeline(project.id, dsId, RECOMMENDED)
  const [params, setParams] = useState<Record<string, any>>({})
  const [testSize, setTestSize] = useState(20)
  const [valSize, setValSize] = useState(10)
  const [stratify, setStratify] = useState(true)
  const [seed, setSeed] = useState(42)
  const [folds, setFolds] = useState(0)
  const [splitMethod, setSplitMethod] = useState('random')
  const [orderBy, setOrderBy] = useState('')
  const [groupBy, setGroupBy] = useState('')
  const [cvStrategy, setCvStrategy] = useState('auto')
  const [repeats, setRepeats] = useState(3)
  const [metric, setMetric] = useState('')
  const [method, setMethod] = useState('none')
  const [trials, setTrials] = useState(20)
  const [space, setSpace] = useState<Record<string, Range>>({})
  const [name, setName] = useState('')
  const [calibration, setCalibration] = useState('none')
  const [thrMetric, setThrMetric] = useState('none')
  const [explain, setExplain] = useState(true)
  const [moreTargets, setMoreTargets] = useState<string[]>([])

  const ds = datasets.data?.find((d) => d.id === dsId)
  const columns = columnsOf(ds)
  const algos = useMemo(() => Object.entries(catalog.data?.algorithms ?? {}).filter(([, a]) => a.task === task), [catalog.data, task])
  useEffect(() => { if (algos.length && !algos.some(([k]) => k === algorithm)) setAlgorithm(algos[0][0]) }, [algos, algorithm])
  const pending = useRef<{ params?: Record<string, any>; space?: Record<string, Range> } | null>(null)
  useEffect(() => { setParams(pending.current?.params ?? {}); setSpace(pending.current?.space ?? {}); pending.current = null }, [algorithm])
  useEffect(() => { if (columns.length && !columns.includes(target)) setTarget(columns.at(-1)!) }, [columns.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  const spec = catalog.data?.algorithms[algorithm]
  const supervised = catalog.data?.supervised.includes(task) ?? true

  const [showCode, setShowCode] = useState(false)
  const config = () => ({
    target: supervised ? target : undefined,
    targets: task === 'regression' && moreTargets.length ? [target, ...moreTargets.filter((t) => t !== target)] : undefined,
    features: features.length ? features : undefined,
    preprocessing: stripIds(pipeline.steps),
    params,
    seed,
    split: { test_size: testSize / 100, val_size: valSize / 100, stratify, method: splitMethod,
      order_by: splitMethod === 'time' ? orderBy || columns[0] : undefined, group_by: splitMethod === 'group' ? groupBy || columns[0] : undefined },
    cv: { folds: multi ? 0 : folds, strategy: cvStrategy, repeats, metric: metric || undefined },
    search: method === 'none' || multi ? { method: 'none' } : { method, n_trials: trials, space, metric: metric || undefined },
    ...(task === 'classification' ? { calibration: { method: calibration }, threshold: { metric: thrMetric } } : {}),
    explain: supervised ? { enabled: explain } : undefined,
  })
  const body = () => ({ name: name || `${spec?.label ?? algorithm} on ${ds?.name ?? 'data'}`, task, algorithm, dataset_id: dsId, config: config() })
  // Loads an edited setup back into the form. Unknown keys are ignored; missing ones keep their current value.
  const applySetup = (c: any) => {
    if (c.task) setTask(c.task)
    const se = c.search ?? {}
    if (c.algorithm && c.algorithm !== algorithm) {
      pending.current = { params: c.params ?? {}, space: se.space ?? {} }  // applied once the new algorithm's form is in place
      setAlgorithm(c.algorithm)
    } else {
      if (c.params) setParams(c.params)
      if (se.space) setSpace(se.space)
    }
    if (c.target !== undefined) setTarget(c.target ?? '')
    if (Array.isArray(c.targets)) { setTarget(c.targets[0] ?? ''); setMoreTargets(c.targets.slice(1)) } else setMoreTargets([])
    if (Array.isArray(c.features)) setFeatures(c.features)
    if (Array.isArray(c.preprocessing)) pipeline.choose({ id: 'custom', custom: c.preprocessing })
    if (c.seed !== undefined) setSeed(+c.seed)
    const sp = c.split ?? {}
    if (sp.test_size !== undefined) setTestSize(Math.round(sp.test_size * 100))
    if (sp.val_size !== undefined) setValSize(Math.round(sp.val_size * 100))
    if (sp.stratify !== undefined) setStratify(!!sp.stratify)
    if (sp.method) setSplitMethod(sp.method)
    if (sp.order_by) setOrderBy(sp.order_by)
    if (sp.group_by) setGroupBy(sp.group_by)
    const cv = c.cv ?? {}
    if (cv.folds !== undefined) setFolds(+cv.folds)
    if (cv.strategy) setCvStrategy(cv.strategy)
    if (cv.repeats) setRepeats(+cv.repeats)
    if (cv.metric !== undefined) setMetric(cv.metric ?? '')
    if (se.method) setMethod(se.method)
    if (se.n_trials) setTrials(+se.n_trials)
    if (c.calibration?.method) setCalibration(c.calibration.method)
    if (c.threshold?.metric) setThrMetric(c.threshold.metric)
    if (c.explain?.enabled !== undefined) setExplain(!!c.explain.enabled)
  }

  const launch = useMutation({
    mutationFn: () => api.createExperiment(project.id, body()),
    onSuccess: (e) => nav(`/experiments/${e.id}`),
  })

  if (datasets.isSuccess && !datasets.data?.length) return <Panel><Empty title="No tabular datasets yet">Add one under Data to train a model.</Empty></Panel>
  if (!catalog.data || !spec) return null
  const multi = task === 'regression' && moreTargets.length > 0
  const size = method !== 'none' && supervised && !multi && Object.keys(space).length > 0
    ? searchSize(method, space, spec.params, trials, folds, cvStrategy === 'repeated' ? repeats || 3 : 1) : null
  const featureChoices = columns.filter((c) => c !== target && !(multi && moreTargets.includes(c)))

  return (
    <form className="grid gap-5 xl:grid-cols-[1fr_320px]" onSubmit={(e) => { e.preventDefault(); if (!pipeline.missing) launch.mutate() }}>
      <div className="space-y-5">
        <Panel title="Data and task">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Dataset"><DatasetSelect datasets={datasets.data ?? []} value={dsId} onChange={setDsId} /></Field>
            <Field label="Task">
              <Select value={task} onChange={(e) => setTask(e.target.value)}>{catalog.data.tasks.filter((t) => t !== 'forecasting').map((t) => <option key={t} value={t}>{TASK_LABEL[t] ?? t}</option>)}</Select>
            </Field>
            {supervised && <Field label="Target column" hint="What the model learns to predict"><Select value={target} onChange={(e) => setTarget(e.target.value)}>{columns.map((c) => <option key={c}>{c}</option>)}</Select></Field>}
            <Field label="Algorithm"><Select value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>{algos.map(([k, a]) => <option key={k} value={k}>{a.label}</option>)}</Select></Field>
            {task === 'regression' && (
              <div className="md:col-span-2">
                <ParamInput spec={{ name: 'more_targets', type: 'multi', default: [], choices: columns.filter((c) => c !== target) }} value={moreTargets} onChange={setMoreTargets} />
                <p className="mt-1 text-[11px] text-faint">Optional. Predicts these columns together with the target. Search, cross-validation and ensembles take one target, so they are off for several.</p>
              </div>
            )}
            <div className="md:col-span-2">
              <ParamInput spec={{ name: 'feature_columns', type: 'columns', default: [] }} value={features} onChange={setFeatures} columns={featureChoices} />
            </div>
          </div>
        </Panel>

        <PipelinePicker pipeline={pipeline} flow="classic"
          summary={<StepsSummary catalog={catalog.data} steps={pipeline.steps} split={`Split ${100 - testSize - valSize} / ${valSize} / ${testSize}`} />} />

        <Panel title={`${spec.label} settings`}>
          <div className="grid gap-4 p-4 md:grid-cols-3">
            {spec.params.map((p) => <div key={p.name} className={p.type === 'multi' ? 'md:col-span-3' : undefined}><ParamInput spec={p} value={params[p.name]} onChange={(v) => setParams({ ...params, [p.name]: v })} /></div>)}
          </div>
        </Panel>

        {supervised && !multi && (
          <Panel title="Probabilities and explanations">
            <div className="grid gap-4 p-4 md:grid-cols-3">
              {task === 'classification' && (
                <>
                  <Field label="Calibrate probabilities" hint="Fitted by cross-validation on the training rows">
                    <Select value={calibration} onChange={(e) => setCalibration(e.target.value)}>
                      <option value="none">Off</option>
                      <option value="sigmoid">Sigmoid (Platt), good for small data</option>
                      <option value="isotonic">Isotonic, needs more rows</option>
                    </Select>
                  </Field>
                  <Field label="Tune the decision threshold" hint="Two classes only. Picked on validation rows, never the test split.">
                    <Select value={thrMetric} onChange={(e) => setThrMetric(e.target.value)}>
                      <option value="none">Off (cut at 0.5)</option>
                      <option value="f1">Best F1</option>
                      <option value="balanced_accuracy">Best balanced accuracy</option>
                      <option value="youden">Best Youden J (recall + specificity)</option>
                      <option value="mcc">Best Matthews correlation</option>
                      <option value="accuracy">Best accuracy</option>
                    </Select>
                  </Field>
                </>
              )}
              <label className="flex items-start justify-between gap-3 text-xs text-dim md:col-span-1">
                <span>Explain the model<span className="mt-0.5 block text-[11px] text-faint">SHAP values and partial dependence on the evaluation rows. Adds up to a minute.</span></span>
                <input type="checkbox" className="mt-0.5 accent-[var(--color-accent)]" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
              </label>
            </div>
          </Panel>
        )}

        {supervised && !multi && (
          <Panel title="Hyperparameter search" action={<Search className="size-3.5 text-faint" />}>
            <div className="space-y-4 p-4">
              <div className="flex flex-wrap gap-2">
                {[['none', 'Off'], ['grid', 'Grid'], ['random', 'Random'], ['bayesian', 'Bayesian (Optuna)']].map(([k, l]) => (
                  <button type="button" key={k} onClick={() => setMethod(k)} className={cn('h-7 rounded-md px-3 text-xs ring-1 ring-inset', method === k ? 'bg-accent/20 text-fg ring-accent/60' : 'text-dim ring-line hover:text-fg')}>{l}</button>
                ))}
              </div>
              {method !== 'none' && (
                <>
                  <p className="text-xs text-dim">Each candidate is scored with cross-validation on the training split. {method === 'grid' ? 'Ranges are sampled at 5 points.' : ''}</p>
                  {method !== 'grid' && <Field label="Trials"><Input type="number" min={1} max={500} value={trials} onChange={(e) => setTrials(+e.target.value)} className="w-28" /></Field>}
                  <div className="divide-y divide-line rounded-md border border-line">
                    {spec.params.filter(searchable).map((p) => {
                      const on = p.name in space
                      const r = space[p.name]
                      return (
                        <div key={p.name} className="flex flex-wrap items-center gap-3 px-3 py-2">
                          <label className="flex w-44 items-center gap-2 text-xs">
                            <input type="checkbox" className="accent-[var(--color-accent)]" checked={on} onChange={(e) => {
                              const next = { ...space }
                              if (e.target.checked) next[p.name] = p.type === 'choice' ? [...(p.choices ?? [])] : { min: p.min!, max: p.max! }
                              else delete next[p.name]
                              setSpace(next)
                            }} />{p.name.replace(/_/g, ' ')}
                          </label>
                          {on && !Array.isArray(r) && r && (
                            <span className="flex items-center gap-2 text-xs text-dim">
                              <Input type="number" step="any" className="h-7 w-24" value={r.min} onChange={(e) => setSpace({ ...space, [p.name]: { ...r, min: +e.target.value } })} />to
                              <Input type="number" step="any" className="h-7 w-24" value={r.max} onChange={(e) => setSpace({ ...space, [p.name]: { ...r, max: +e.target.value } })} />
                              {p.log && <span className="text-faint">log scale</span>}
                            </span>
                          )}
                          {on && Array.isArray(r) && <span className="text-xs text-dim">{r.join(', ')}</span>}
                        </div>
                      )
                    })}
                  </div>
                  {size && <SearchSize method={method} {...size} />}
                </>
              )}
            </div>
          </Panel>
        )}
      </div>

      <div className="space-y-5">
        <Panel title="Validation">
          <div className="space-y-4 p-4">
            {supervised ? (
              <>
                <Field label="How to split rows" hint="Rows are split after the Preprocessing steps that run on every row, and before any step learns from the data, so test rows never leak into training.">
                  <Select value={splitMethod} onChange={(e) => { setSplitMethod(e.target.value); if (e.target.value === 'group') setCvStrategy('group'); else if (cvStrategy === 'group') setCvStrategy('auto') }}>
                    <option value="random">Random{task === 'classification' ? ' (stratified)' : ''}</option>
                    <option value="time">By time: test on the latest rows</option>
                    <option value="group">By group: keep each group in one split</option>
                  </Select>
                </Field>
                {splitMethod === 'time' && <Field label="Order rows by"><Select value={orderBy || columns[0]} onChange={(e) => setOrderBy(e.target.value)}>{columns.map((c) => <option key={c}>{c}</option>)}</Select></Field>}
                {splitMethod === 'group' && <Field label="Group column" hint="For example a customer or patient id"><Select value={groupBy || columns[0]} onChange={(e) => setGroupBy(e.target.value)}>{columns.map((c) => <option key={c}>{c}</option>)}</Select></Field>}
                <Field label={`Test split: ${testSize}%`}><input type="range" min={5} max={50} value={testSize} onChange={(e) => setTestSize(+e.target.value)} className="w-full accent-[var(--color-accent)]" /></Field>
                <Field label={`Validation split: ${valSize}%`}><input type="range" min={0} max={30} value={valSize} onChange={(e) => setValSize(+e.target.value)} className="w-full accent-[var(--color-accent)]" /></Field>
                <p className="text-[11px] text-faint">Training gets {100 - testSize - valSize}% of rows. Preprocessing is fitted on those rows only.</p>
                {task === 'classification' && splitMethod === 'random' && <label className="flex items-center justify-between text-xs text-dim">Stratify by target<input type="checkbox" className="accent-[var(--color-accent)]" checked={stratify} onChange={(e) => setStratify(e.target.checked)} /></label>}
                <Field label="Cross-validation folds" hint="0 turns it off. Search always uses folds (3 if this is 0)."><Input type="number" min={0} max={20} value={folds} onChange={(e) => setFolds(+e.target.value)} /></Field>
                <Field label="Fold strategy">
                  <Select value={cvStrategy} onChange={(e) => setCvStrategy(e.target.value)}>
                    <option value="auto">Automatic{splitMethod === 'time' ? ' (time series)' : splitMethod === 'group' ? ' (group)' : task === 'classification' ? ' (stratified)' : ' (k-fold)'}</option>
                    <option value="kfold">K-fold</option>
                    {task === 'classification' && <option value="stratified">Stratified k-fold</option>}
                    <option value="repeated">Repeated k-fold</option>
                    {splitMethod === 'group' && <option value="group">Group k-fold</option>}
                    <option value="timeseries">Time series (expanding window)</option>
                  </Select>
                </Field>
                {cvStrategy === 'repeated' && <Field label="Repeats"><Input type="number" min={2} max={20} value={repeats} onChange={(e) => setRepeats(+e.target.value)} /></Field>}
                <Field label="Metric for folds and search">
                  <Select value={metric} onChange={(e) => setMetric(e.target.value)}>
                    <option value="">Default ({task === 'classification' ? 'weighted F1' : 'RMSE'})</option>
                    {(catalog.data.scoring?.[task] ?? []).map((m) => <option key={m} value={m}>{m.replace(/^neg_/, '').replace(/_/g, ' ')}</option>)}
                  </Select>
                </Field>
              </>
            ) : <p className="text-xs text-dim">Unsupervised runs fit on all rows after preprocessing.</p>}
            <Field label="Random seed" hint="Same seed, data and settings give the same result"><Input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></Field>
          </div>
        </Panel>
        <Panel title="Run">
          <div className="space-y-3 p-4">
            <Field label="Run name"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={`${spec.label} on ${ds?.name ?? 'data'}`} /></Field>
            {size && size.fits > MANY_FITS && <SearchSize method={method} {...size} />}
            <ErrorText error={launch.error} />
            <Button variant="primary" className="w-full" disabled={pipeline.missing || launch.isPending || !dsId}><Play />{launch.isPending ? 'Starting…' : 'Start training'}</Button>
            <Button type="button" className="w-full" disabled={!dsId || pipeline.missing} onClick={() => setShowCode(true)}><Code2 />View or edit as code</Button>
            <p className="text-[11px] text-faint">Runs on the classic ML worker. You can leave this page; progress is saved.</p>
          </div>
        </Panel>
      </div>
      <CodeDialog open={showCode} onOpenChange={setShowCode} title={`${spec.label} as code`} load={() => api.setupCode(project.id, body())}
        config={{ task, algorithm, ...config() }} onApply={applySetup} />
    </form>
  )
}

function SearchSize({ method, combinations, rounds, fits }: { method: string; combinations: number; rounds: number; fits: number }) {
  const n = (v: number) => v.toLocaleString()
  const sum = `${n(combinations)} ${method === 'grid' ? 'combinations' : 'trials'} × ${n(rounds)} folds = ${n(fits)} models to train.`
  if (fits <= MANY_FITS) return <p className="text-xs text-dim">{sum}</p>
  return (
    <p role="status" className="flex items-start gap-2 rounded-md px-3 py-2 text-xs text-sun ring-1 ring-inset ring-sun/40">
      <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
      <span>{sum} This can take hours. {method === 'grid' ? 'Search fewer settings, or use Random or Bayesian, which stop after a set number of trials.' : 'Lower the trials or folds to finish sooner.'}</span>
    </p>
  )
}
