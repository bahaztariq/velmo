import { Link } from 'react-router'
import { choosePipeline } from '@/hooks/usePipeline'
import { useDatasetChoice } from '@/lib/selection'
import '@xyflow/react/dist/style.css'
import { hashKey, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Background, Controls, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from '@xyflow/react'
import { ArrowDown, ArrowUp, Code2, Database, Download, Eye, Plus, Save, Split, Target, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { CodeDialog } from '@/components/CodeDialog'
import { columnsOf, useTabularDatasets } from '@/components/DatasetSelect'
import { ParamInput } from '@/components/ParamInput'
import { Button } from '@/components/ui/button'
import { Dialog } from '@/components/ui/dialog'
import { Field, Input, Select } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Catalog, type Dataset, type Frame, type Pipeline, type Project, type Step } from '@/lib/api'
import { cn } from '@/lib/utils'

const STAGE_NOTE: Record<string, string> = {
  rows: 'Runs on every row before the split',
  fit: 'Learned from training rows only',
  train_rows: 'Changes training rows only',
}
const STAGE_COLOR: Record<string, string> = { rows: 'var(--color-dim)', fit: 'var(--color-chart-1)', train_rows: 'var(--color-chart-2)' }
const uid = () => Math.random().toString(36).slice(2, 9)

type StepData = { step: Step; label: string; stage: string; summary: string; selected: boolean; index: number }

function StepNode({ data }: NodeProps<Node<StepData>>) {
  return (
    <div className={cn('w-60 rounded-md border bg-raised px-3 py-2 text-left shadow-sm', data.selected ? 'border-accent' : 'border-line-strong')}>
      <Handle type="target" position={Position.Top} className="!size-1.5 !border-0 !bg-line-strong" />
      <div className="flex items-center gap-2">
        <span className="tabular text-[10px] text-faint">{data.index + 1}</span>
        <span className="flex-1 truncate text-[12px] font-medium">{data.label}</span>
        <i className="size-1.5 rounded-full" style={{ background: STAGE_COLOR[data.stage] }} title={STAGE_NOTE[data.stage]} />
      </div>
      {data.summary && <p className="mt-0.5 truncate text-[11px] text-dim">{data.summary}</p>}
      <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-line-strong" />
    </div>
  )
}

function EndNode({ data }: NodeProps<Node<{ label: string; icon: 'data' | 'model' }>>) {
  return (
    <div className="flex w-60 items-center gap-2 rounded-md border border-dashed border-line-strong bg-panel px-3 py-2 text-[12px] text-dim">
      {data.icon === 'data' ? <Database className="size-3.5" /> : <Target className="size-3.5" />}
      <span className="truncate">{data.label}</span>
      {data.icon === 'data' ? <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-line-strong" />
        : <Handle type="target" position={Position.Top} className="!size-1.5 !border-0 !bg-line-strong" />}
    </div>
  )
}

/** Where training splits the rows: after the every-row steps, before anything learns from the data. */
function SplitNode() {
  return (
    <div className="w-60 rounded-md border border-accent/50 bg-accent/10 px-3 py-2 text-[12px]">
      <Handle type="target" position={Position.Top} className="!size-1.5 !border-0 !bg-line-strong" />
      <span className="flex items-center gap-2 font-medium"><Split className="size-3.5 rotate-90 text-accent" />Split: train, validation, test</span>
      <p className="mt-0.5 text-[11px] text-dim">Sizes are set in Build</p>
      <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-line-strong" />
    </div>
  )
}

const nodeTypes = { step: StepNode, end: EndNode, split: SplitNode }

/** Training runs steps by stage, whatever order they were added in: every-row steps, then the split,
 *  then steps learned from training rows, then steps that change training rows only. */
const STAGE_ORDER = ['rows', 'fit', 'train_rows']
function inRunOrder(steps: Step[], catalog: Catalog): Step[] {
  const rank = (s: Step) => Math.max(0, STAGE_ORDER.indexOf(catalog.preprocessing[s.type]?.stage ?? 'fit'))
  return steps.map((s, i) => [s, i] as const).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(([s]) => s)
}

/** Outlier steps show the factor for IQR and z-score, and the percentiles for the percentile method.
 *  Type changes show only the settings that the chosen type uses. */
function relevant(step: Step, name: string): boolean {
  if (step.type === 'change_type') {
    const to = step.params?.convert_to ?? 'number'
    return name === 'decimal_mark' ? to === 'number' : name === 'date_order' ? to === 'date' : name === 'if_invalid' ? to !== 'text' : true
  }
  if (step.type !== 'clip_outliers' && step.type !== 'remove_outliers') return true
  const pct = (step.params?.method ?? 'iqr') === 'percentile'
  return name.endsWith('_pct') ? pct : name === 'factor' ? !pct : true
}

function summarize(step: Step): string {
  const p = step.params ?? {}
  if (step.type === 'change_type') {
    const cols: string[] = p.columns ?? []
    const to = String(p.convert_to ?? 'number').replace('_', '/')
    return cols.length ? `${cols.length > 2 ? `${cols.length} cols` : cols.join(', ')} to ${to}` : 'Pick columns to convert'
  }
  const bits = Object.entries(p).filter(([k, v]) => k !== 'code' && !k.startsWith('_') && k !== 'dataset' && relevant(step, k) && v !== '' && v != null && !(Array.isArray(v) && !v.length))
    .map(([k, v]) => (Array.isArray(v) ? `${v.length} col${v.length > 1 ? 's' : ''}` : k === 'query' || k === 'expression' ? String(v) : `${k} ${v}`))
  return bits.join(' · ')
}

/** The steps in the order training runs them, as one line of chips with the split marked. */
export function StepsSummary({ catalog, steps, split }: { catalog: Catalog; steps: Step[]; split: string }) {
  const ordered = inRunOrder(steps, catalog)
  const nRows = ordered.filter((s) => catalog.preprocessing[s.type]?.stage === 'rows').length
  const chips: { key: string; text: string; detail?: string; split?: boolean }[] = [
    { key: 'in', text: 'Dataset' },
    ...ordered.slice(0, nRows).map((s) => ({ key: s.id ?? s.type, text: catalog.preprocessing[s.type]?.label ?? s.type, detail: summarize(s) })),
    { key: 'split', text: split, split: true },
    ...ordered.slice(nRows).map((s) => ({ key: s.id ?? s.type, text: catalog.preprocessing[s.type]?.label ?? s.type, detail: summarize(s) })),
  ]
  return (
    <ol className="flex flex-wrap items-center gap-1.5 text-[12px]" aria-label="Preprocessing steps in run order">
      {chips.map((c, i) => (
        <li key={c.key} className="flex items-center gap-1.5">
          {i > 0 && <span className="text-faint" aria-hidden>›</span>}
          <span title={c.detail} className={cn('rounded-md border px-2 py-1', c.split ? 'border-accent/60 bg-accent/10 text-accent' : 'border-line')}>
            {c.text}{c.detail && <span className="text-faint">, {c.detail}</span>}
          </span>
        </li>
      ))}
      {!steps.length && <li className="text-faint">No preprocessing; the model gets the columns as they are.</li>}
    </ol>
  )
}

export function StepsEditor({ catalog, steps, setSteps, columns }: { catalog: Catalog; steps: Step[]; setSteps: (s: Step[]) => void; columns: string[] }) {
  const [sel, setSel] = useState<string | null>(null)
  const groups = useMemo(() => {
    const g: Record<string, [string, Catalog['preprocessing'][string]][]> = {}
    Object.entries(catalog.preprocessing).forEach(([k, v]) => (g[v.group] ??= []).push([k, v]))
    return g
  }, [catalog])
  const ordered = inRunOrder(steps, catalog)
  const stageOf = (s: Step) => catalog.preprocessing[s.type]?.stage ?? 'fit'
  const nRows = ordered.filter((s) => stageOf(s) === 'rows').length
  // Display slots: the split takes the slot after the last every-row step.
  const slotY = (slot: number) => 70 + slot * 76
  const slotOf = (i: number) => (i < nRows ? i : i + 1)
  const nodes: Node[] = [
    { id: 'in', type: 'end', position: { x: 0, y: 0 }, data: { label: 'Dataset', icon: 'data' }, draggable: false },
    ...ordered.map((s, i) => ({ id: s.id!, type: 'step', position: { x: 0, y: slotY(slotOf(i)) }, data: { step: s, index: i, label: catalog.preprocessing[s.type]?.label ?? s.type, stage: stageOf(s), summary: summarize(s), selected: s.id === sel } })),
    { id: 'split', type: 'split', position: { x: 0, y: slotY(nRows) }, data: {}, draggable: false, selectable: false },
    { id: 'out', type: 'end', position: { x: 0, y: slotY(ordered.length + 1) }, data: { label: 'Model training', icon: 'model' }, draggable: false },
  ]
  const order = ['in', ...ordered.slice(0, nRows).map((s) => s.id!), 'split', ...ordered.slice(nRows).map((s) => s.id!), 'out']
  const edges: Edge[] = order.slice(1).map((id, i) => ({ id: `${order[i]}-${id}`, source: order[i], target: id, style: { stroke: 'var(--color-line-strong)' } }))
  /** Move a step to position `to` in run order, staying inside its own stage. */
  const place = (id: string, to: number) => {
    const from = ordered.findIndex((s) => s.id === id)
    const stage = stageOf(ordered[from])
    const first = ordered.findIndex((s) => stageOf(s) === stage)
    const last = ordered.length - 1 - [...ordered].reverse().findIndex((s) => stageOf(s) === stage)
    const j = Math.max(first, Math.min(last, to))
    if (j === from) return setSteps(ordered)
    const next = [...ordered]
    next.splice(from, 1)
    next.splice(j, 0, ordered[from])
    setSteps(next)
  }
  const current = steps.find((s) => s.id === sel)
  const spec = current && catalog.preprocessing[current.type]
  const move = (d: number) => {
    const i = ordered.findIndex((s) => s.id === sel)
    if (i >= 0) place(sel!, i + d)
  }
  const add = (type: string) => {
    const s = { id: uid(), type, params: Object.fromEntries(catalog.preprocessing[type].params.map((p) => [p.name, p.default])) }
    setSteps([...steps, s])
    setSel(s.id)
  }
  return (
    <div className="grid gap-4 xl:grid-cols-[200px_1fr_300px]">
      <Panel title="Steps">
        <div className="max-h-[460px] space-y-3 overflow-auto p-3">
          {Object.entries(groups).map(([g, items]) => (
            <div key={g}>
              <p className="mb-1 text-[11px] text-faint">{g}</p>
              {items.map(([k, v]) => (
                <button key={k} onClick={() => add(k)} className="flex w-full items-center gap-2 rounded px-2 py-1 text-left text-[12px] text-dim hover:bg-hover hover:text-fg">
                  <Plus className="size-3" />{v.label}
                </button>
              ))}
            </div>
          ))}
        </div>
      </Panel>
      <div className="h-[500px] overflow-hidden rounded-lg border border-line bg-canvas">
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ maxZoom: 1, padding: 0.2 }}
          nodesConnectable={false} onNodeClick={(_, n) => setSel(n.type === 'step' ? n.id : null)}
          onNodeDragStop={(_, n) => {
            if (n.type !== 'step') return
            const slot = Math.round((n.position.y - 70) / 76)
            place(n.id, slot > nRows ? slot - 1 : slot)
          }} proOptions={{ hideAttribution: true }}>
          <Background color="var(--color-line)" gap={20} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <Panel title={spec ? spec.label : 'Step settings'} action={current && (
        <div className="flex gap-1">
          <Button size="icon" variant="ghost" onClick={() => move(-1)} aria-label="Move up"><ArrowUp /></Button>
          <Button size="icon" variant="ghost" onClick={() => move(1)} aria-label="Move down"><ArrowDown /></Button>
          <Button size="icon" variant="ghost" onClick={() => { setSteps(steps.filter((s) => s.id !== sel)); setSel(null) }} aria-label="Remove step"><Trash2 /></Button>
        </div>
      )}>
        {current && spec ? (
          <div className="space-y-3 p-3">
            <p className="text-[11px] text-faint">{STAGE_NOTE[spec.stage]}</p>
            {spec.params.length === 0 && <p className="text-xs text-dim">No settings.</p>}
            {spec.params.filter((p) => relevant(current, p.name)).map((p) => (
              <ParamInput key={p.name} spec={p} columns={columns} value={current.params?.[p.name]}
                onChange={(v) => setSteps(steps.map((s) => (s.id === sel ? { ...s, params: { ...s.params, [p.name]: v } } : s)))} />
            ))}
            {current.type === 'change_type' && current.params?.convert_to === 'date' && <p className="text-[11px] text-faint">Add Date and time parts after this step, so the model gets the year, month and day as numbers.</p>}
            {current.type === 'custom_python' && <p className="text-[11px] text-faint">Runs inside the isolated worker, never in the API.</p>}
          </div>
        ) : <p className="p-4 text-xs text-dim">Add steps from the list, then select one to change its settings. Drag a step up or down to reorder it.</p>}
      </Panel>
    </div>
  )
}

/** Whole numbers in full, others to 4 significant digits. */
const formatCell = (n: number) => String(Number.isInteger(n) ? n : Number(n.toPrecision(4)))

function FrameTable({ frame, highlight }: { frame: Frame; highlight?: Set<string> }) {
  return (
    <div className="max-h-72 overflow-auto">
      <table className="text-left text-[11px]">
        <thead className="sticky top-0 bg-panel text-dim"><tr>{frame.columns.map((c) => <th key={c} className={cn('whitespace-nowrap px-2 py-1.5 font-medium', highlight?.has(c) && 'text-chart-1')}>{c}</th>)}</tr></thead>
        <tbody className="divide-y divide-line">
          {frame.rows.map((r, i) => <tr key={i}>{frame.columns.map((c) => <td key={c} className="tabular whitespace-nowrap px-2 py-1 text-dim">{r[c] == null ? <span className="text-sun">∅</span> : typeof r[c] === 'number' ? formatCell(r[c] as number) : String(r[c])}</td>)}</tr>)}
        </tbody>
      </table>
    </div>
  )
}

/** The pipeline's result as a file, or as a new dataset in this project. */
function ExportDialog({ open, onOpenChange, project, source, steps, target }: { open: boolean; onOpenChange: (o: boolean) => void; project: Project; source: Dataset; steps: Step[]; target?: string }) {
  const qc = useQueryClient()
  const [name, setName] = useState(`${source.name} cleaned`)
  const body = { dataset_id: source.id, steps: stripIds(steps), target }
  const save = useMutation({
    mutationFn: () => api.saveCleaned(project.id, { ...body, name: name.trim() }),
    onSuccess: () => qc.invalidateQueries({ predicate: (q) => ['datasets', 'project', 'projects', 'overview'].includes(String(q.queryKey[0])) }),
  })
  const download = useMutation({
    mutationFn: (format: 'csv' | 'parquet') => api.exportCleaned(project.id, { ...body, format }),
    onSuccess: (blob, format) => {
      const url = URL.createObjectURL(blob)
      Object.assign(document.createElement('a'), { href: url, download: `${source.name} cleaned.${format}` }).click()
      setTimeout(() => URL.revokeObjectURL(url), 10_000)
    },
  })
  const busy = save.isPending || download.isPending
  const balances = steps.some((s) => s.type === 'smote')
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Export cleaned dataset" description={`Runs your steps on every row of ${source.name}. The original dataset doesn't change.`}>
      <div className="space-y-5">
        <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); if (name.trim() && !busy) save.mutate() }}>
          <Field label="New dataset name"><Input value={name} maxLength={200} onChange={(e) => { save.reset(); setName(e.target.value) }} /></Field>
          <Button type="submit" variant="primary" disabled={busy || !name.trim() || save.isSuccess}><Database />{save.isPending ? 'Saving…' : 'Save as new dataset'}</Button>
          {save.data && <p role="status" className="text-xs text-ok">Saved {save.data.versions[0]?.row_count?.toLocaleString()} rows. <Link className="text-accent" to={`/datasets/${save.data.id}`}>Open {save.data.name} →</Link></p>}
          <ErrorText error={save.error} />
        </form>
        <div className="space-y-2 border-t border-line pt-4">
          <p className="text-xs text-dim">Or download it as a file</p>
          <div className="flex gap-2">
            <Button disabled={busy} onClick={() => download.mutate('csv')}><Download />{download.isPending && download.variables === 'csv' ? 'Preparing…' : 'CSV'}</Button>
            <Button disabled={busy} onClick={() => download.mutate('parquet')}><Download />{download.isPending && download.variables === 'parquet' ? 'Preparing…' : 'Parquet'}</Button>
          </div>
          <ErrorText error={download.error} />
        </div>
        {balances && <p className="text-[11px] text-faint">Balance classes is left out. It adds or repeats rows, which would mix training and test data later.</p>}
      </div>
    </Dialog>
  )
}

export function withIds(steps: Step[]): Step[] {
  return steps.map((s) => ({ ...s, id: s.id ?? uid(), params: s.params ?? {} }))
}
export const stripIds = (steps: Step[]) => steps.map(({ type, params }) => ({ type, params }))

export function PreprocessTab({ project, flow, edit }: { project: Project; flow: string; edit: string | null }) {
  const pipelines = useQuery({ queryKey: ['pipelines', project.id], queryFn: () => api.pipelines(project.id) })
  if (pipelines.isError) return <ErrorText error={pipelines.error} />
  if (!pipelines.data) return <p>Loading pipelines…</p>
  const initial = pipelines.data.find(p => p.id === edit)
  if (edit && !initial) return <Empty title="Pipeline no longer available" />
  return <PipelineEditor project={project} flow={flow} initial={initial} pipelines={pipelines.data} />
}

function PipelineEditor({ project, flow, initial, pipelines }: { project: Project; flow: string; initial?: Pipeline; pipelines: Pipeline[] }) {
  const qc = useQueryClient()
  const catalog = useQuery({ queryKey: ['catalog'], queryFn: api.catalog, staleTime: Infinity })
  const datasets = useTabularDatasets(project.id)
  const [dsId, setDsId] = useDatasetChoice(datasets.data)
  const [target, setTarget] = useState<string>(initial?.graph.target ?? '')
  const [steps, setSteps] = useState<Step[]>(() => withIds(initial?.steps ?? []))
  const [current, setCurrent] = useState<Pipeline | null>(initial ?? null)
  const [name, setName] = useState(initial?.name ?? 'Pipeline')
  const [showCode, setShowCode] = useState(false)
  const [showExport, setShowExport] = useState(false)
  const result = useRef<HTMLDivElement>(null)
  const ds = datasets.data?.find((d) => d.id === dsId)
  const columns = columnsOf(ds)
  const dirty = current && (current.name !== name || target !== (current.graph.target ?? '') ||
    hashKey(current.steps) !== hashKey(stripIds(steps)))
  const preview = useMutation({ mutationFn: () => api.previewPipeline(project.id, { dataset_id: dsId, steps: stripIds(steps), target: target || undefined }) })
  // The result sits below the step editor, often off screen.
  useEffect(() => { if (preview.data || preview.error) result.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }) }, [preview.data, preview.error])
  const save = useMutation({
    mutationFn: () => {
      const body = { name, dataset_id: dsId || null, steps: stripIds(steps), graph: { ...current?.graph, target } }
      return current ? api.updatePipeline(current.id, body) : api.createPipeline(project.id, body)
    },
    onSuccess: p => {
      setCurrent(p)
      qc.setQueryData<Pipeline[]>(['pipelines', project.id], old => [p, ...(old ?? []).filter(item => item.id !== p.id)])
      if (p.dataset_id) choosePipeline(qc, p.dataset_id, { id: p.id })
      qc.invalidateQueries({ queryKey: ['pipelines', project.id] })
    },
  })
  const load = (id: string) => {
    preview.reset()
    save.reset()
    const p = pipelines.find((x) => x.id === id)
    if (!p) { setCurrent(null); setSteps([]); setName('Pipeline'); setTarget(''); return }
    setCurrent(p); setSteps(withIds(p.steps)); setName(p.name); setTarget(p.graph.target ?? '')
    if (p.dataset_id) setDsId(p.dataset_id)
  }
  if (datasets.isSuccess && !datasets.data?.length) return <Panel><Empty icon={<Database />} title="No tabular datasets yet">Add one under Data, then build its preprocessing here.</Empty></Panel>
  if (!catalog.data) return null
  const before = preview.data && new Set(preview.data.before.columns)
  const added = preview.data && new Set(preview.data.after.columns.filter((c) => !before!.has(c)))
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Field label="Saved pipelines">
          <Select aria-label="Saved pipelines" value={current?.id ?? ''} onChange={e => load(e.target.value)} disabled={save.isPending}>
            <option value="">New pipeline</option>
            {pipelines.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
          </Select>
        </Field>
        <Field label="Pipeline name">
          <Input value={name} onChange={e => setName(e.target.value)} aria-label="Pipeline name" />
        </Field>
        <Field label="Dataset">
          <Select value={dsId} disabled={save.isPending} onChange={e => { load(''); setDsId(e.target.value) }}>
            {datasets.data?.map(d => <option key={d.id} value={d.id}>{d.name} · v{d.versions.at(-1)?.version}</option>)}
          </Select>
        </Field>
        <Field label="Target column">
          <Select value={target} onChange={e => { preview.reset(); setTarget(e.target.value) }} aria-label="Target column">
            <option value="">No target column</option>
            {columns.map(c => <option key={c}>{c}</option>)}
          </Select>
        </Field>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        {current && (dirty ? <span className="text-sun">Unsaved changes</span> : <>
          {save.isSuccess && <span role="status" className="text-ok">Pipeline saved</span>}
          <Link className="text-accent" onClick={() => choosePipeline(qc, dsId, { id: current.id })}
            to={`/projects/${project.id}/model?flow=${flow}&dataset=${dsId}`}>Use saved pipeline in Build →</Link>
        </>)}
        <div className="flex-1" />
        <Button onClick={() => setShowCode(true)} disabled={!dsId}><Code2 />Code</Button>
        <Button onClick={() => preview.mutate()} disabled={!dsId || preview.isPending}><Eye />{preview.isPending ? 'Running…' : 'Preview'}</Button>
        <Button onClick={() => setShowExport(true)} disabled={!ds || !steps.length}><Download />Export</Button>
        <Button variant="primary" onClick={() => save.mutate()} disabled={save.isPending || !dsId || !name.trim()}><Save />{current ? 'Save changes' : 'Save pipeline'}</Button>
      </div>
      <ErrorText error={save.error} />
      <StepsEditor catalog={catalog.data} steps={steps} setSteps={next => { preview.reset(); setSteps(next) }} columns={columns} />
      <CodeDialog open={showCode} onOpenChange={setShowCode} title={`${name} as code`} config={stripIds(steps)}
        load={() => api.pipelineCode(project.id, { dataset_id: dsId, steps: stripIds(steps), target: target || undefined })}
        onApply={(c) => {
          const list = Array.isArray(c) ? c : c?.steps
          if (!Array.isArray(list) || list.some((x) => !x || !catalog.data!.preprocessing[x.type])) throw new Error('Expected a list of steps, each with a known "type"')
          preview.reset()
          setSteps(withIds(list))
        }} />
      {ds && <ExportDialog key={`${ds.id}-${showExport}`} open={showExport} onOpenChange={setShowExport} project={project} source={ds} steps={steps} target={target || undefined} />}
      <div ref={result} className="scroll-m-4">
      <ErrorText error={preview.error} />
      {preview.data && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Panel title="Before" action={<span className="tabular text-[11px] text-faint">{preview.data.before.shape[0].toLocaleString()} × {preview.data.before.shape[1]}</span>}><FrameTable frame={preview.data.before} /></Panel>
          <Panel title="After" action={<span className="flex items-center gap-2 text-[11px] text-faint">
            {preview.data.missing_after > 0 ? <Badge color="var(--color-sun)">{preview.data.missing_after} missing</Badge> : <Badge color="var(--color-ok)">No missing values</Badge>}
            <span className="tabular">{preview.data.after.shape[0].toLocaleString()} × {preview.data.after.shape[1]}</span></span>}>
            <FrameTable frame={preview.data.after} highlight={added} />
          </Panel>
          <p className="text-[11px] text-faint lg:col-span-2">
            {preview.data.sampled && 'Uses the first 20,000 rows. '}
            {preview.data.skipped.length > 0 && `${preview.data.skipped.join(', ')} runs only in training, so it isn't shown. `}
            Training also turns any text left into numbers and fills the gaps left, because models need that.
          </p>
        </div>
      )}
      </div>
    </div>
  )
}
