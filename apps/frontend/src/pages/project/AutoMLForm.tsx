import { useMutation, useQuery } from '@tanstack/react-query'
import { Sparkles } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router'
import { columnsOf, DatasetSelect, useTabularDatasets } from '@/components/DatasetSelect'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Project } from '@/lib/api'

/** AutoML: pick the data and target; Kerniq recommends preprocessing and compares algorithms with cross-validation. */
export function AutoMLForm({ project }: { project: Project }) {
  const nav = useNavigate()
  const catalog = useQuery({ queryKey: ['catalog'], queryFn: api.catalog, staleTime: Infinity })
  const datasets = useTabularDatasets(project.id)
  const [dsPick, setDsId] = useState('')
  const [task, setTask] = useState<'classification' | 'regression'>('classification')
  const [targetPick, setTarget] = useState('')
  const [picked, setPicked] = useState<Record<string, string[]>>({})
  const [budget, setBudget] = useState(600)
  const [folds, setFolds] = useState(5)
  const [metric, setMetric] = useState('')
  const [testSize, setTestSize] = useState(20)
  const [recommend, setRecommend] = useState(true)
  const dsId = dsPick || datasets.data?.[0]?.id || ''
  const ds = datasets.data?.find((d) => d.id === dsId)
  const columns = columnsOf(ds)
  const target = columns.includes(targetPick) ? targetPick : columns.at(-1) ?? ''
  const defaults = catalog.data?.automl_candidates?.[task] ?? []
  const chosen = picked[task] ?? defaults
  const launch = useMutation({
    mutationFn: () => api.createExperiment(project.id, {
      name: `AutoML on ${ds?.name ?? 'data'}`, task, algorithm: 'automl', dataset_id: dsId,
      config: { target, preprocessing: [], seed: 42, split: { test_size: testSize / 100, val_size: 0 },
                cv: { folds, metric: metric || undefined }, automl: { algorithms: chosen, time_budget_s: budget, recommend_preprocessing: recommend } },
    }),
    onSuccess: (e) => nav(`/experiments/${e.id}`),
  })
  if (datasets.isSuccess && !datasets.data?.length) return <Panel><Empty title="No tabular datasets yet">Add one in the Data tab to run AutoML.</Empty></Panel>
  if (!catalog.data) return null
  const algos = catalog.data.algorithms
  const all = Object.entries(algos).filter(([, a]) => a.task === task)
  return (
    <div className="grid gap-5 xl:grid-cols-[1fr_320px]">
      <div className="space-y-5">
        <Panel title="Data and goal">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Dataset"><DatasetSelect datasets={datasets.data ?? []} value={dsId} onChange={setDsId} /></Field>
            <Field label="Task">
              <Select value={task} onChange={(e) => setTask(e.target.value as typeof task)} className="w-64">
                <option value="classification">Classification</option><option value="regression">Regression</option>
              </Select>
            </Field>
            <Field label="Target column"><Select value={target} onChange={(e) => setTarget(e.target.value)} className="w-64">{columns.map((c) => <option key={c}>{c}</option>)}</Select></Field>
            <Field label="Held-out test share (%)" hint="Never used to choose; scores only the winner"><Input type="number" value={testSize} onChange={(e) => setTestSize(+e.target.value)} className="w-24" /></Field>
          </div>
        </Panel>
        <Panel title="Candidates" action={<span className="flex gap-2"><Button size="sm" variant="ghost" onClick={() => setPicked({ ...picked, [task]: all.map(([k]) => k) })}>All</Button><Button size="sm" variant="ghost" onClick={() => setPicked({ ...picked, [task]: defaults })}>Recommended</Button></span>}>
          <div className="grid gap-x-4 gap-y-2 p-4 text-[12px] sm:grid-cols-2 lg:grid-cols-3">
            {all.map(([k, a]) => (
              <label key={k} className="flex items-center gap-2">
                <input type="checkbox" checked={chosen.includes(k)} onChange={(e) => setPicked({ ...picked, [task]: e.target.checked ? [...chosen, k] : chosen.filter((x) => x !== k) })} />
                {a.label}
              </label>
            ))}
          </div>
        </Panel>
        <Panel title="How to compare">
          <div className="grid gap-4 p-4 md:grid-cols-3">
            <Field label="Cross-validation folds"><Input type="number" min={2} max={20} value={folds} onChange={(e) => setFolds(+e.target.value)} /></Field>
            <Field label="Metric">
              <Select value={metric} onChange={(e) => setMetric(e.target.value)} className="w-full">
                <option value="">Default ({task === 'classification' ? 'weighted F1' : 'RMSE'})</option>
                {(catalog.data.scoring[task] ?? []).map((m) => <option key={m}>{m}</option>)}
              </Select>
            </Field>
            <Field label="Time budget (s)" hint="Candidates not started by then are skipped"><Input type="number" min={10} value={budget} onChange={(e) => setBudget(+e.target.value)} /></Field>
            <label className="flex items-start gap-2 text-[12px] md:col-span-3">
              <input type="checkbox" className="mt-0.5" checked={recommend} onChange={(e) => setRecommend(e.target.checked)} />
              <span><span className="font-medium">Recommend preprocessing</span><span className="block text-faint">Looks at the columns and picks imputation, encoding, outlier clipping and scaling. Every choice is explained on the run page.</span></span>
            </label>
          </div>
        </Panel>
      </div>
      <Panel>
        <div className="space-y-3 p-4">
          <Button variant="primary" className="w-full" disabled={!dsId || !target || !chosen.length || launch.isPending} onClick={() => launch.mutate()}><Sparkles />Run AutoML</Button>
          <ErrorText error={launch.error} />
          <p className="text-[11px] leading-4 text-faint">
            Each candidate is cross-validated on the training rows, with preprocessing re-fitted inside every fold. The best one is then trained on all training rows and scored once on the held-out test rows.
          </p>
        </div>
      </Panel>
    </div>
  )
}
