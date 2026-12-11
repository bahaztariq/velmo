import { useMutation, useQuery } from '@tanstack/react-query'
import { Code2, Play } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'
import { CodeDialog } from '@/components/CodeDialog'
import { DatasetSelect, useTabularDatasets } from '@/components/DatasetSelect'
import { ParamInput } from '@/components/ParamInput'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Project } from '@/lib/api'

const FREQS: [string, string][] = [['', 'Detect from the dates'], ['h', 'Hourly'], ['D', 'Daily'], ['W', 'Weekly'], ['MS', 'Monthly'], ['QS', 'Quarterly'], ['YS', 'Yearly']]
const SEASON: Record<string, number> = { h: 24, D: 7, W: 52, MS: 12, QS: 4, YS: 1 }

/** One numeric column over a date column: pick the model, how far ahead, and how wide the intervals are. */
export function ForecastForm({ project }: { project: Project }) {
  const nav = useNavigate()
  const catalog = useQuery({ queryKey: ['catalog'], queryFn: api.catalog, staleTime: Infinity })
  const datasets = useTabularDatasets(project.id)
  const [dsId, setDsId] = useState('')
  const [algorithm, setAlgorithm] = useState('ets')
  const [params, setParams] = useState<Record<string, any>>({})
  const [dateCol, setDateCol] = useState('')
  const [target, setTarget] = useState('')
  const [horizon, setHorizon] = useState(12)
  const [freq, setFreq] = useState('')
  const [agg, setAgg] = useState('sum')
  const [season, setSeason] = useState<number | ''>('')
  const [interval, setLevel] = useState(0.9)
  const [name, setName] = useState('')
  const [showCode, setShowCode] = useState(false)

  useEffect(() => { if (!dsId && datasets.data?.length) setDsId(datasets.data[0].id) }, [datasets.data, dsId])
  const ds = datasets.data?.find((d) => d.id === dsId)
  const cols = useMemo(() => ds?.versions.at(-1)?.profile.columns ?? [], [ds])
  const dateCols = cols.filter((c) => /date|time/.test(c.type) || /date|time|day|month|week|period/i.test(c.name)).map((c) => c.name)
  const numCols = cols.filter((c) => /int|float|double|decimal|number/.test(c.type)).map((c) => c.name)
  useEffect(() => {
    if (!dateCols.includes(dateCol)) setDateCol(dateCols[0] ?? cols[0]?.name ?? '')
    if (!numCols.includes(target)) setTarget(numCols.at(-1) ?? '')
  }, [dsId, cols.length]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => setParams({}), [algorithm])

  const algos = Object.entries(catalog.data?.algorithms ?? {}).filter(([, a]) => a.task === 'forecasting')
  const spec = catalog.data?.algorithms[algorithm]
  const config = () => ({
    target, params, seed: 42,
    forecast: { date_column: dateCol, horizon, interval, aggregate: agg, frequency: freq || undefined, season_length: season || undefined },
  })
  const body = () => ({ name: name || `${spec?.label ?? algorithm} forecast of ${target}`, task: 'forecasting', algorithm, dataset_id: dsId, config: config() })
  const applySetup = (c: any) => {
    if (c.algorithm) setAlgorithm(c.algorithm)
    if (c.target) setTarget(c.target)
    const f = c.forecast ?? {}
    if (f.date_column) setDateCol(f.date_column)
    if (f.horizon) setHorizon(+f.horizon)
    if (f.interval) setLevel(+f.interval)
    if (f.aggregate) setAgg(f.aggregate)
    setFreq(f.frequency ?? '')
    setSeason(f.season_length ?? '')
    if (c.params) setTimeout(() => setParams(c.params))
  }
  const launch = useMutation({ mutationFn: () => api.createExperiment(project.id, body()), onSuccess: (e) => nav(`/experiments/${e.id}`) })

  if (datasets.isSuccess && !datasets.data?.length) return <Panel><Empty title="No tabular datasets yet">Add one in the Data tab to forecast from it.</Empty></Panel>
  if (!catalog.data || !spec) return null
  return (
    <form className="grid gap-5 xl:grid-cols-[1fr_320px]" onSubmit={(e) => { e.preventDefault(); launch.mutate() }}>
      <div className="space-y-5">
        <Panel title="Series">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Dataset"><DatasetSelect datasets={datasets.data ?? []} value={dsId} onChange={setDsId} /></Field>
            <Field label="Model"><Select value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>{algos.map(([k, a]) => <option key={k} value={k}>{a.label}</option>)}</Select></Field>
            <Field label="Date column"><Select value={dateCol} onChange={(e) => setDateCol(e.target.value)}>{cols.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field>
            <Field label="Value to forecast" hint={numCols.length ? undefined : 'This dataset has no numeric columns'}>
              <Select value={target} onChange={(e) => setTarget(e.target.value)}>{numCols.map((c) => <option key={c}>{c}</option>)}</Select>
            </Field>
            <Field label="Period" hint="Rows are combined into one value per period; missing periods are interpolated">
              <Select value={freq} onChange={(e) => setFreq(e.target.value)}>{FREQS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</Select>
            </Field>
            <Field label="Combine rows in a period by">
              <Select value={agg} onChange={(e) => setAgg(e.target.value)}><option value="sum">Sum (totals such as sales)</option><option value="mean">Mean (levels such as temperature)</option><option value="last">Last value (such as a price)</option></Select>
            </Field>
          </div>
        </Panel>
        {spec.params.length > 0 && (
          <Panel title={`${spec.label} settings`}>
            <div className="grid gap-4 p-4 md:grid-cols-3">
              {spec.params.map((p) => <ParamInput key={p.name} spec={p} value={params[p.name]} onChange={(v) => setParams({ ...params, [p.name]: v })} />)}
            </div>
          </Panel>
        )}
      </div>
      <div className="space-y-5">
        <Panel title="Horizon and evaluation">
          <div className="space-y-4 p-4">
            <Field label="Periods to forecast" hint="The same number of final periods is held out to score the model before it is refitted on everything">
              <Input type="number" min={1} max={1000} value={horizon} onChange={(e) => setHorizon(+e.target.value)} />
            </Field>
            <Field label="Season length" hint={`Periods in one cycle. Empty uses ${freq ? SEASON[freq] : 'the default for the period'}.`}>
              <Input type="number" min={1} max={366} value={season} placeholder="auto" onChange={(e) => setSeason(e.target.value === '' ? '' : +e.target.value)} />
            </Field>
            <Field label="Prediction interval">
              <Select value={interval} onChange={(e) => setLevel(+e.target.value)}><option value={0.8}>80%</option><option value={0.9}>90%</option><option value={0.95}>95%</option></Select>
            </Field>
            <p className="text-[11px] text-faint">Every run is also scored against a seasonal naive baseline (repeat the last season), so you can see whether the model adds anything.</p>
          </div>
        </Panel>
        <Panel title="Run">
          <div className="space-y-3 p-4">
            <Field label="Run name"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={`${spec.label} forecast of ${target || '…'}`} /></Field>
            <ErrorText error={launch.error} />
            <Button variant="primary" className="w-full" disabled={launch.isPending || !dsId || !target || !dateCol}><Play />{launch.isPending ? 'Starting…' : 'Start forecasting'}</Button>
            <Button type="button" className="w-full" disabled={!dsId} onClick={() => setShowCode(true)}><Code2 />View or edit as code</Button>
          </div>
        </Panel>
      </div>
      <CodeDialog open={showCode} onOpenChange={setShowCode} title={`${spec.label} forecast as code`} load={() => api.setupCode(project.id, body())}
        config={{ task: 'forecasting', algorithm, ...config() }} onApply={applySetup} />
    </form>
  )
}
