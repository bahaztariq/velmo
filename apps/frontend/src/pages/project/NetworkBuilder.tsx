import '@xyflow/react/dist/style.css'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Background, Controls, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from '@xyflow/react'
import { ArrowDown, ArrowUp, Image as ImageIcon, Plus, Save, Table2, Target, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'
import { columnsOf, DatasetSelect } from '@/components/DatasetSelect'
import { ParamInput } from '@/components/ParamInput'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type DeepCatalog, type Layer, type NetCheck, type Project } from '@/lib/api'
import { cn } from '@/lib/utils'

const TABULAR = ['csv', 'tsv', 'json', 'jsonl', 'parquet', 'excel']
const uid = () => Math.random().toString(36).slice(2, 10)
const withIds = (ls: Layer[]) => ls.map((l) => ({ ...l, id: uid(), params: { ...(l.params ?? {}) } }))
const strip = (ls: Layer[]) => ls.map(({ type, params }) => ({ type, params }))
const shapeText = (s: number[]) => s.join(' × ')
const compact = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k` : String(n))
const STEP = 66

type LayerData = { label: string; summary: string; shape?: number[]; params?: number; error?: string; selected: boolean; index: number }

function LayerNode({ data }: NodeProps<Node<LayerData>>) {
  return (
    <div className={cn('w-64 rounded-md border bg-raised px-3 py-2 text-left shadow-sm', data.error ? 'border-bad' : data.selected ? 'border-accent' : 'border-line-strong')}>
      <Handle type="target" position={Position.Top} className="!size-1.5 !border-0 !bg-line-strong" />
      <div className="flex items-baseline gap-2">
        <span className="tabular text-[10px] text-faint">{data.index + 1}</span>
        <span className="flex-1 truncate text-[12px] font-medium">{data.label}</span>
        {data.shape && <span className="tabular text-[11px] text-dim">{shapeText(data.shape)}</span>}
      </div>
      <div className="flex gap-2 text-[11px] text-faint">
        <span className="flex-1 truncate">{data.error ?? data.summary}</span>
        {!!data.params && <span className="tabular">{compact(data.params)} params</span>}
      </div>
      <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-line-strong" />
    </div>
  )
}

function InputNode({ data }: NodeProps<Node<{ label: string; image: boolean }>>) {
  return (
    <div className="flex w-64 items-center gap-2 rounded-md border border-dashed border-line-strong bg-panel px-3 py-2 text-[12px] text-dim">
      {data.image ? <ImageIcon className="size-3.5" /> : <Table2 className="size-3.5" />}{data.label}
      <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-line-strong" />
    </div>
  )
}

const nodeTypes = { layer: LayerNode, input: InputNode }

function summarize(l: Layer): string {
  const p = l.params ?? {}
  switch (l.type) {
    case 'dense': return `${p.units ?? 64} units`
    case 'activation': return p.fn ?? 'relu'
    case 'dropout': return `rate ${p.rate ?? 0.2}`
    case 'conv2d': return `${p.filters ?? 32} filters, ${p.kernel ?? 3}×${p.kernel ?? 3}, stride ${p.stride ?? 1}, ${p.padding ?? 'same'}`
    case 'maxpool2d': case 'avgpool2d': return `${p.pool ?? 2}×${p.pool ?? 2}`
    case 'embedding': return `${p.vocab ?? 10000} tokens → ${p.dim ?? 64}`
    case 'lstm': case 'gru': return `${p.units ?? 64} units${p.bidirectional ? ', bidirectional' : ''}${p.return_sequences ? ', sequences' : ''}`
    case 'output': return 'sized from the task at training time'
    default: return ''
  }
}

/** The vertical network diagram with live shapes, plus the layer palette and inspector. */
function Canvas({ catalog, layers, setLayers, inputLabel, image, check }: {
  catalog: DeepCatalog; layers: Layer[]; setLayers: (l: Layer[]) => void; inputLabel: string; image: boolean; check?: NetCheck
}) {
  const [sel, setSel] = useState<string | null>(null)
  const groups = useMemo(() => {
    const g: Record<string, [string, DeepCatalog['layers'][string]][]> = {}
    Object.entries(catalog.layers).filter(([k]) => k !== 'output').forEach(([k, v]) => (g[v.group] ??= []).push([k, v]))
    return g
  }, [catalog])
  const errIndex = check && !check.ok ? check.index : -2
  const nodes: Node[] = [
    { id: 'in', type: 'input', position: { x: 0, y: 0 }, data: { label: inputLabel, image }, draggable: false },
    ...layers.map((l, i) => ({
      id: l.id!, type: 'layer', position: { x: 0, y: STEP + i * STEP }, draggable: l.type !== 'output',
      data: {
        label: catalog.layers[l.type]?.label ?? l.type, summary: summarize(l), index: i, selected: l.id === sel,
        shape: check?.ok ? check.layers[i]?.shape : undefined, params: check?.ok ? check.layers[i]?.params : undefined,
        error: errIndex === i && check && !check.ok ? check.error.replace(/^Layer \d+: /, '') : undefined,
      },
    })),
  ]
  const order = ['in', ...layers.map((l) => l.id!)]
  const edges: Edge[] = order.slice(1).map((id, i) => ({ id: `${order[i]}-${id}`, source: order[i], target: id, style: { stroke: 'var(--color-line-strong)' } }))
  const current = layers.find((l) => l.id === sel)
  const spec = current && catalog.layers[current.type]
  const outputAt = layers.findIndex((l) => l.type === 'output')
  const add = (type: string) => {
    const l = { id: uid(), type, params: Object.fromEntries(catalog.layers[type].params.map((p) => [p.name, p.default])) }
    const selAt = layers.findIndex((x) => x.id === sel)
    const at = selAt >= 0 && layers[selAt].type !== 'output' ? selAt + 1 : outputAt >= 0 ? outputAt : layers.length
    setLayers([...layers.slice(0, at), l, ...layers.slice(at)])
    setSel(l.id)
  }
  const move = (d: number) => {
    const i = layers.findIndex((l) => l.id === sel)
    const j = i + d
    if (j < 0 || j >= layers.length || layers[j].type === 'output') return
    const next = [...layers]
    ;[next[i], next[j]] = [next[j], next[i]]
    setLayers(next)
  }
  return (
    <div className="grid gap-4 xl:grid-cols-[190px_1fr_280px]">
      <Panel title="Layers">
        <div className="max-h-[560px] space-y-3 overflow-auto p-3">
          {Object.entries(groups).map(([g, items]) => (
            <div key={g}>
              <p className="mb-1 text-[11px] text-faint">{g}</p>
              {items.map(([k, v]) => (
                <button type="button" key={k} onClick={() => add(k)} className="flex w-full items-center gap-2 rounded px-2 py-1 text-left text-[12px] text-dim hover:bg-hover hover:text-fg">
                  <Plus className="size-3" />{v.label}
                </button>
              ))}
            </div>
          ))}
          <p className="text-[11px] text-faint">New layers go after the selected one.</p>
        </div>
      </Panel>
      <div className="h-[600px] overflow-hidden rounded-lg border border-line bg-canvas">
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ maxZoom: 1, padding: 0.15 }}
          nodesConnectable={false} onNodeClick={(_, n) => setSel(n.type === 'layer' ? n.id : null)}
          onNodeDragStop={(_, n) => {
            if (n.type !== 'layer') return
            const last = outputAt >= 0 ? outputAt - 1 : layers.length - 1
            const at = Math.max(0, Math.min(last, Math.round((n.position.y - STEP) / STEP)))
            const rest = layers.filter((l) => l.id !== n.id)
            rest.splice(at, 0, layers.find((l) => l.id === n.id)!)
            setLayers(rest)
          }} proOptions={{ hideAttribution: true }}>
          <Background color="var(--color-line)" gap={20} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <Panel title={spec ? spec.label : 'Layer settings'} action={current && current.type !== 'output' && (
        <div className="flex gap-1">
          <Button size="icon" variant="ghost" onClick={() => move(-1)} aria-label="Move up"><ArrowUp /></Button>
          <Button size="icon" variant="ghost" onClick={() => move(1)} aria-label="Move down"><ArrowDown /></Button>
          <Button size="icon" variant="ghost" onClick={() => { setLayers(layers.filter((l) => l.id !== sel)); setSel(null) }} aria-label="Remove layer"><Trash2 /></Button>
        </div>
      )}>
        {current && spec ? (
          <div className="space-y-3 p-3">
            {current.type === 'output' && <p className="text-xs text-dim">The output head has one unit per class for classification, or one unit for regression. It returns raw scores; the loss applies softmax.</p>}
            {spec.params.length === 0 && current.type !== 'output' && <p className="text-xs text-dim">No settings.</p>}
            {spec.params.map((p) => (
              <ParamInput key={p.name} spec={p} value={current.params?.[p.name]}
                onChange={(v) => setLayers(layers.map((l) => (l.id === sel ? { ...l, params: { ...l.params, [p.name]: v } } : l)))} />
            ))}
          </div>
        ) : <p className="p-4 text-xs text-dim">Add layers from the list or start from a template. Select a layer to change it, or drag it to reorder. Shapes and parameter counts update as you edit.</p>}
      </Panel>
    </div>
  )
}

export function NetworkBuilder({ project }: { project: Project }) {
  const nav = useNavigate()
  const qc = useQueryClient()
  const catalog = useQuery({ queryKey: ['deep-catalog'], queryFn: api.deepCatalog, staleTime: Infinity })
  const all = useQuery({ queryKey: ['datasets', project.id], queryFn: () => api.datasets(project.id) })
  const datasets = useMemo(() => all.data?.filter((d) => TABULAR.includes(d.format) || d.format === 'images') ?? [], [all.data])
  const saved = useQuery({ queryKey: ['architectures', project.id], queryFn: () => api.architectures(project.id) })

  const [framework, setFramework] = useState<'pytorch' | 'keras'>('pytorch')
  const [dsId, setDsId] = useState('')
  const [task, setTask] = useState('classification')
  const [target, setTarget] = useState('')
  const [features, setFeatures] = useState<string[]>([])
  const [size, setSize] = useState(64)
  const [channels, setChannels] = useState(3)
  const [augment, setAugment] = useState(true)
  const [template, setTemplate] = useState('')
  const [layers, setLayers] = useState<Layer[]>([])
  const [archId, setArchId] = useState<string | undefined>()
  const [archName, setArchName] = useState('')
  const [t, setT] = useState({ epochs: 20, batch_size: 64, optimizer: 'adamw', lr: 0.001, weight_decay: 0, scheduler: 'none', patience: 5, grad_clip: 0, mixed_precision: false, label_smoothing: 0 })
  const [testSize, setTestSize] = useState(15)
  const [valSize, setValSize] = useState(15)
  const [seed, setSeed] = useState(42)
  const [name, setName] = useState('')

  useEffect(() => { if (!dsId && datasets.length) setDsId(datasets[0].id) }, [datasets, dsId])
  const ds = datasets.find((d) => d.id === dsId)
  const image = ds?.format === 'images'
  const columns = columnsOf(ds)
  useEffect(() => { if (columns.length && !columns.includes(target)) setTarget(columns.at(-1)!) }, [columns.join()]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (image) setTask('classification') }, [image])
  // Start from the template that fits the data, until the user picks one.
  useEffect(() => {
    if (!catalog.data || !ds || layers.length) return
    const key = image ? 'small_cnn' : 'mlp'
    setTemplate(key)
    setLayers(withIds(catalog.data.templates[key].layers))
  }, [catalog.data, ds, image, layers.length])

  const classes = Object.keys(ds?.versions.at(-1)?.profile.classes ?? {})
  const nFeatures = (features.length ? features : columns).filter((c) => c !== target).length
  const inputShape = image ? [channels, size, size] : [Math.max(1, nFeatures)]
  const nOut = task === 'regression' ? 1 : image ? Math.max(2, classes.length) : 2
  const check = useQuery({
    queryKey: ['netcheck', strip(layers), inputShape, nOut], enabled: layers.length > 0,
    queryFn: () => api.checkNetwork({ layers: strip(layers), input_shape: inputShape, n_outputs: nOut }), placeholderData: keepPreviousData,
  })
  const inputLabel = image ? `Images, ${shapeText(inputShape)}` : `${nFeatures} columns (one-hot encoding may add more)`

  const save = useMutation({
    mutationFn: () => api.saveArchitecture(project.id, { name: archName || 'Untitled network', framework, graph: { input: image ? 'image' : 'tabular', layers: strip(layers) } }, archId),
    onSuccess: (a) => { setArchId(a.id); qc.invalidateQueries({ queryKey: ['architectures', project.id] }) },
  })
  const launch = useMutation({
    mutationFn: () => api.createExperiment(project.id, {
      name: name || `${archName || catalog.data?.templates[template]?.label || 'Network'} on ${ds?.name ?? 'data'}`,
      framework, task, algorithm: archName ? 'custom' : template || 'custom', dataset_id: dsId,
      config: {
        target: image ? undefined : target, features: !image && features.length ? features : undefined,
        image: image ? { size, channels, augment: augment ? { flip: true } : undefined } : undefined,
        layers: strip(layers), training: t, seed, split: { test_size: testSize / 100, val_size: valSize / 100 },
      },
    }),
    onSuccess: (e) => nav(`/experiments/${e.id}`),
  })

  if (all.isSuccess && !datasets.length) return <Panel><Empty title="No datasets yet">Add a table or a .zip of images in the Data tab to train a network.</Empty></Panel>
  if (!catalog.data) return null
  const cat = catalog.data
  const templates = Object.entries(cat.templates).filter(([, v]) => v.input === (image ? 'image' : 'tabular'))
  const setTv = (k: keyof typeof t, v: any) => setT({ ...t, [k]: v })
  const ok = check.data?.ok

  return (
    <form className="space-y-5" onSubmit={(e) => { e.preventDefault(); launch.mutate() }}>
      <Panel title="Data and task">
        <div className="grid gap-4 p-4 md:grid-cols-4">
          <Field label="Dataset"><DatasetSelect datasets={datasets} value={dsId} onChange={(v) => { setDsId(v); setLayers([]) }} /></Field>
          <Field label="Task">
            <Select value={task} onChange={(e) => setTask(e.target.value)} disabled={image}>{cat.tasks.map((x) => <option key={x} value={x}>{x[0].toUpperCase() + x.slice(1)}</option>)}</Select>
          </Field>
          <Field label="Framework">
            <Select value={framework} onChange={(e) => setFramework(e.target.value as 'pytorch' | 'keras')}><option value="pytorch">PyTorch</option><option value="keras">Keras (TensorFlow)</option></Select>
          </Field>
          {image ? (
            <div className="grid grid-cols-2 gap-2">
              <Field label="Image size"><Input type="number" min={8} max={1024} value={size} onChange={(e) => setSize(+e.target.value)} /></Field>
              <Field label="Channels"><Select value={channels} onChange={(e) => setChannels(+e.target.value)}><option value={3}>RGB</option><option value={1}>Gray</option></Select></Field>
            </div>
          ) : (
            <Field label="Target column"><Select value={target} onChange={(e) => setTarget(e.target.value)}>{columns.map((c) => <option key={c}>{c}</option>)}</Select></Field>
          )}
          {image ? (
            <p className="text-[11px] text-faint md:col-span-4">{classes.length} classes from folder names: {classes.slice(0, 8).join(', ')}{classes.length > 8 ? '…' : ''}</p>
          ) : (
            <div className="md:col-span-4"><ParamInput spec={{ name: 'feature_columns', type: 'columns', default: [] }} value={features} onChange={setFeatures} columns={columns.filter((c) => c !== target)} /></div>
          )}
        </div>
      </Panel>

      <Panel title="Network" action={
        <div className="flex items-center gap-2">
          <Select className="h-7 w-48" value="" onChange={(e) => {
            const v = e.target.value
            if (v.startsWith('t:')) { const k = v.slice(2); setTemplate(k); setArchId(undefined); setArchName(''); setLayers(withIds(cat.templates[k].layers)) }
            if (v.startsWith('a:')) { const a = saved.data?.find((x) => x.id === v.slice(2)); if (a) { setArchId(a.id); setArchName(a.name); setFramework(a.framework); setLayers(withIds(a.graph.layers ?? [])) } }
          }}>
            <option value="">Start from…</option>
            <optgroup label="Templates">{templates.map(([k, v]) => <option key={k} value={`t:${k}`}>{v.label}</option>)}</optgroup>
            {!!saved.data?.length && <optgroup label="Saved networks">{saved.data.map((a) => <option key={a.id} value={`a:${a.id}`}>{a.name}</option>)}</optgroup>}
          </Select>
          <Input className="h-7 w-40" placeholder="Network name" value={archName} onChange={(e) => setArchName(e.target.value)} />
          <Button size="sm" type="button" onClick={() => save.mutate()} disabled={save.isPending || !layers.length}><Save />{archId ? 'Save' : 'Save as new'}</Button>
        </div>
      }>
        <div className="p-3">
          <Canvas catalog={cat} layers={layers} setLayers={setLayers} inputLabel={inputLabel} image={image} check={check.data} />
          <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-1 text-[12px]">
            {ok && check.data?.ok && <>
              <span className="text-dim">Parameters <span className="tabular text-fg">{check.data.total_params.toLocaleString()}</span></span>
              <span className="text-dim">Output <span className="tabular text-fg">{shapeText(check.data.output_shape)}</span></span>
              {!image && <span className="text-faint">Counts use the input width shown; one-hot columns add weights to the first layer.</span>}
            </>}
            {check.data && !check.data.ok && <span className="text-bad">{check.data.error}</span>}
            <ErrorText error={save.error} />
          </div>
        </div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[1fr_320px]">
        <Panel title="Training">
          <div className="grid gap-4 p-4 md:grid-cols-3">
            <Field label="Epochs"><Input type="number" min={1} max={10000} value={t.epochs} onChange={(e) => setTv('epochs', +e.target.value)} /></Field>
            <Field label="Batch size"><Input type="number" min={1} value={t.batch_size} onChange={(e) => setTv('batch_size', +e.target.value)} /></Field>
            <Field label="Optimizer"><Select value={t.optimizer} onChange={(e) => setTv('optimizer', e.target.value)}>{cat.optimizers.map((o) => <option key={o}>{o}</option>)}</Select></Field>
            <Field label="Learning rate"><Input type="number" step="any" min={0} value={t.lr} onChange={(e) => setTv('lr', +e.target.value)} /></Field>
            <Field label="Weight decay"><Input type="number" step="any" min={0} value={t.weight_decay} onChange={(e) => setTv('weight_decay', +e.target.value)} /></Field>
            <Field label="Learning rate schedule"><Select value={t.scheduler} onChange={(e) => setTv('scheduler', e.target.value)}>{cat.schedulers.map((o) => <option key={o}>{o}</option>)}</Select></Field>
            <Field label="Early stopping patience" hint="Epochs without a better validation loss; 0 turns it off"><Input type="number" min={0} value={t.patience} onChange={(e) => setTv('patience', +e.target.value)} /></Field>
            <Field label="Gradient clipping" hint="Max gradient norm; 0 turns it off"><Input type="number" step="any" min={0} value={t.grad_clip} onChange={(e) => setTv('grad_clip', +e.target.value)} /></Field>
            {framework === 'pytorch' && task === 'classification' && (
              <Field label="Label smoothing"><Input type="number" step="any" min={0} max={0.5} value={t.label_smoothing} onChange={(e) => setTv('label_smoothing', +e.target.value)} /></Field>
            )}
            {framework === 'pytorch' && (
              <label className="flex items-center justify-between gap-3 text-xs text-dim md:col-span-3">Mixed precision (GPU only, ignored on CPU)
                <input type="checkbox" className="size-4 accent-[var(--color-accent)]" checked={t.mixed_precision} onChange={(e) => setTv('mixed_precision', e.target.checked)} />
              </label>
            )}
            {image && (
              <label className="flex items-center justify-between gap-3 text-xs text-dim md:col-span-3">Random horizontal flips on training images
                <input type="checkbox" className="size-4 accent-[var(--color-accent)]" checked={augment} onChange={(e) => setAugment(e.target.checked)} />
              </label>
            )}
          </div>
        </Panel>
        <div className="space-y-5">
          <Panel title="Validation">
            <div className="space-y-4 p-4">
              <Field label={`Test split: ${testSize}%`}><input type="range" min={5} max={40} value={testSize} onChange={(e) => setTestSize(+e.target.value)} className="w-full accent-[var(--color-accent)]" /></Field>
              <Field label={`Validation split: ${valSize}%`}><input type="range" min={5} max={30} value={valSize} onChange={(e) => setValSize(+e.target.value)} className="w-full accent-[var(--color-accent)]" /></Field>
              <p className="text-[11px] text-faint">Training gets {100 - testSize - valSize}%. Scaling and encoding are fitted on the training split only. The best epoch by validation loss is kept.</p>
              <Field label="Random seed"><Input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></Field>
            </div>
          </Panel>
          <Panel title="Run">
            <div className="space-y-3 p-4">
              <Field label="Run name"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={`${archName || cat.templates[template]?.label || 'Network'} on ${ds?.name ?? 'data'}`} /></Field>
              <ErrorText error={launch.error} />
              <Button variant="primary" className="w-full" disabled={launch.isPending || !dsId || !ok}><Target />{launch.isPending ? 'Starting…' : 'Start training'}</Button>
              <p className="text-[11px] text-faint">Runs on the {framework === 'pytorch' ? 'PyTorch' : 'Keras'} worker, on a GPU when the worker has one. You can pause and resume from the run page.</p>
            </div>
          </Panel>
        </div>
      </div>
    </form>
  )
}
