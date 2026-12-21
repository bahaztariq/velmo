import { useDatasetChoice } from '@/lib/selection'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, CheckCircle2, Play, XCircle } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { AddBaseModel, formatParams, useCachedModels } from '@/components/BaseModels'
import { DevicePicker } from '@/components/DevicePicker'
import { Button } from '@/components/ui/button'
import { Field, Input, Select, Textarea } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, DEFAULT_RESOURCES, type Resources, type Project } from '@/lib/api'

const TEXT_FORMATS = ['csv', 'tsv', 'json', 'jsonl', 'parquet', 'excel', 'text']
const COLUMN_ROLES: Record<string, string[]> = {
  chat: ['messages'], alpaca: ['instruction', 'input', 'output'], prompt_completion: ['prompt', 'completion'],
  text: ['text'], preference: ['prompt', 'chosen', 'rejected'],
}

function Num({ label, value, onChange, step, hint, min }: { label: string; value: number; onChange: (v: number) => void; step?: number; hint?: string; min?: number }) {
  return <Field label={label} hint={hint}><Input type="number" step={step ?? 'any'} min={min} value={value} onChange={(e) => onChange(Number(e.target.value))} /></Field>
}

function Toggle({ label, value, onChange, hint }: { label: string; value: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="flex items-start gap-2 text-[12px]">
      <input type="checkbox" className="mt-0.5" checked={value} onChange={(e) => onChange(e.target.checked)} />
      <span><span className="font-medium">{label}</span>{hint && <span className="block text-faint">{hint}</span>}</span>
    </label>
  )
}

function Example({ rec }: { rec: Record<string, any> }) {
  const turns = (v: any) => (Array.isArray(v) ? v : [{ role: 'text', content: String(v) }])
  return (
    <div className="space-y-1 rounded-md border border-line p-3 text-[12px]">
      {Object.entries(rec).map(([k, v]) => (
        <div key={k}>
          <span className="text-[10px] font-semibold text-faint">{k}</span>
          {turns(v).map((t: any, i: number) => (
            <p key={i} className="whitespace-pre-wrap"><span className="text-dim">{t.role}: </span>{String(t.content).slice(0, 400)}</p>
          ))}
        </div>
      ))}
    </div>
  )
}

export function FineTuneTab({ project, stage }: { project: Project; stage: string }) {
  const nav = useNavigate()
  const qc = useQueryClient()
  const cat = useQuery({ queryKey: ['catalog', 'finetune'], queryFn: api.finetuneCatalog })
  const models = useCachedModels()
  const datasets = useQuery({ queryKey: ['datasets', project.id], queryFn: () => api.datasets(project.id) })
  const ready = models.data?.filter((m) => m.status === 'completed') ?? []
  const textSets = datasets.data?.filter((d) => TEXT_FORMATS.includes(d.format)) ?? []

  const [name, setName] = useState('')
  const [modelPick, setModelId] = useState(() => localStorage.getItem('base:' + project.id) || '')
  const [datasetId, setDatasetId] = useDatasetChoice(textSets)
  const [method, setMethod] = useState('sft')
  const [technique, setTechnique] = useState('lora')
  const [backend, setBackend] = useState('transformers')
  const [format, setFormat] = useState('auto')
  const [columns, setColumns] = useState<Record<string, string>>({})
  const [system, setSystem] = useState('')
  const [evalSize, setEvalSize] = useState(0.1)
  const [resources, setResources] = useState<Resources>(DEFAULT_RESOURCES)
  const [tOver, setT] = useState<Record<string, any>>({})
  const [loraOver, setLora] = useState<Record<string, any>>({})
  const t = { ...cat.data?.training, ...tOver }
  const lora = { ...cat.data?.lora, ...loraOver }
  const modelId = ready.find(m => m.id === modelPick)?.id || ready[0]?.id || ''
  const setTr = (k: string, v: any) => setT((o) => ({ ...o, [k]: v }))
  const setLo = (k: string, v: any) => setLora((o) => ({ ...o, [k]: v }))
  const model = ready.find((m) => m.id === modelId)

  const cleanCols = useMemo(() => Object.fromEntries(Object.entries(columns).filter(([, v]) => v)), [columns])
  const preview = useQuery({
    queryKey: ['ft-preview', project.id, datasetId, method, format, cleanCols, system],
    queryFn: () => api.previewFinetuneData(project.id, { dataset_id: datasetId, method, format, columns: cleanCols, system_prompt: system }),
    enabled: !!datasetId && ['format', 'finetune'].includes(stage),
  })
  const fit = useQuery({
    queryKey: ['ft-fit', modelId, technique, backend, t.max_length, t.batch_size],
    queryFn: () => api.checkFit({ model_id: modelId, technique, backend, max_length: Number(t.max_length) || 1024, batch_size: Number(t.batch_size) || 1 }),
    enabled: !!modelId && !!t.max_length && ['base','format','finetune'].includes(stage),
  })
  const launch = useMutation({
    mutationFn: () => api.createExperiment(project.id, {
      name: name || `${model?.ref.split('/').at(-1)} ${method.toUpperCase()} ${technique}`, framework: 'finetune', task: 'text_generation', algorithm: `${method}-${technique}`,
      dataset_id: datasetId,
      config: { base_model: { cached_model_id: modelId }, method, technique, backend, lora, training: t,
                data: { format, columns: cleanCols, system_prompt: system, eval_size: evalSize }, resources },
    }),
    onSuccess: (e) => { qc.invalidateQueries({ queryKey: ['experiments'] }); nav(`/experiments/${e.id}`) },
  })

  if (stage !== 'format' && models.isSuccess && !ready.length) {
    return (
      <div className="space-y-4">
        <Panel><Empty title="Add a base model first">Fine-tuning starts from a pretrained language model. Download one, or import a folder. Small models (0.5B to 1.5B) train on a CPU; larger ones need an NVIDIA GPU.</Empty></Panel>
        <Panel title="Add a base model"><AddBaseModel /></Panel>
        {models.data.length > 0 && <p className="text-xs text-dim">Downloads in progress show on the <Link to="/models" className="underline">Models</Link> page.</p>}
      </div>
    )
  }
  if (!cat.data) return null
  const c = cat.data
  const roles = COLUMN_ROLES[preview.data?.ok ? preview.data.format : format] ?? []
  const fmtCols = preview.data?.columns ?? []
  const gpuOnlyOpt = c.gpu_only_optimizers.includes(t.optimizer)
  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
      <div className="min-w-0 space-y-4">
        {stage === 'base' && <Panel title="Base model">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Base model" hint={<Link to="/models" className="underline">Add or manage models</Link>}>
              <Select value={modelId} onChange={(e) => { setModelId(e.target.value); localStorage.setItem('base:' + project.id, e.target.value) }} className="w-full">
                {ready.map((m) => <option key={m.id} value={m.id}>{m.ref} ({formatParams(m.meta.params)})</option>)}
              </Select>
            </Field>
            <Field label="Run name"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder="Named after the model and method" /></Field>
          </div>
        </Panel>}
        {stage === 'finetune' && <Panel title="Fine-tuning method">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Method" hint={c.methods[method]}>
              <Select value={method} onChange={(e) => { setMethod(e.target.value); setFormat(e.target.value === 'dpo' ? 'preference' : 'auto') }} className="w-full">
                {Object.keys(c.methods).map((k) => <option key={k} value={k}>{k.toUpperCase()}</option>)}
              </Select>
            </Field>
            <Field label="Technique" hint={c.techniques[technique]}>
              <Select value={technique} onChange={(e) => setTechnique(e.target.value)} className="w-full">
                {Object.keys(c.techniques).map((k) => <option key={k} value={k}>{k === 'full' ? 'Full fine-tuning' : k.toUpperCase()}</option>)}
              </Select>
            </Field>
            <Field label="Backend" hint={c.backends[backend]}>
              <Select value={backend} onChange={(e) => setBackend(e.target.value)} className="w-full">
                {Object.keys(c.backends).map((k) => <option key={k} value={k}>{k === 'unsloth' ? 'Unsloth' : 'Transformers'}</option>)}
              </Select>
            </Field>
          </div>
        </Panel>}
        {stage === 'finetune' && <Panel title="Training data" action={<Link className="text-accent" to={`/projects/${project.id}/format?flow=finetune`}>Edit in Pipelines</Link>}>
          <div className="space-y-2 p-4">
            <p>{textSets.find(d => d.id === datasetId)?.name ?? 'Choose a dataset in Pipelines'} · {preview.data?.ok ? preview.data.format : format}</p>
            {preview.data && !preview.data.ok && <p className="text-bad">{preview.data.error}</p>}
            <ErrorText error={preview.error} />
          </div>
        </Panel>}
        {stage === 'format' && <Panel title="Training data">
          <div className="grid gap-4 p-4 md:grid-cols-2">
            <Field label="Dataset" hint="JSONL, JSON, CSV, Parquet, Excel or text, added under Data">
              <Select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className="w-full">
                {!textSets.length && <option value="">No text datasets in this project</option>}
                {textSets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.format})</option>)}
              </Select>
            </Field>
            <Field label="Format" hint={c.formats[format]}>
              <Select value={format} onChange={(e) => { setFormat(e.target.value); setColumns({}) }} className="w-full">
                {Object.keys(c.formats).map((k) => <option key={k} value={k}>{k.replace('_', ' / ')}</option>)}
              </Select>
            </Field>
            {roles.length > 0 && fmtCols.length > 0 && (
              <div className="grid gap-3 md:col-span-2 md:grid-cols-3">
                {roles.map((r) => (
                  <Field key={r} label={`${r} column`}>
                    <Select value={columns[r] ?? ''} onChange={(e) => setColumns((o) => ({ ...o, [r]: e.target.value }))} className="w-full">
                      <option value="">Detect</option>
                      {fmtCols.map((col) => <option key={col} value={col}>{col}</option>)}
                    </Select>
                  </Field>
                ))}
              </div>
            )}
            <Field label="System prompt (optional)" hint="Added to every example that has none"><Textarea value={system} onChange={(e) => setSystem(e.target.value)} className="min-h-16" /></Field>
            <Num label="Held out for evaluation" value={evalSize} step={0.05} onChange={setEvalSize} hint="Share of rows for eval loss and perplexity; never trained on. 0 turns it off." />
          </div>
          <div className="border-t border-line p-4">
            {preview.isLoading && <p className="text-xs text-dim">Reading the first rows…</p>}
            {preview.data && !preview.data.ok && <p className="flex items-center gap-1.5 text-xs text-bad"><XCircle className="size-3.5" />{preview.data.error}</p>}
            {preview.data?.ok && (
              <div className="space-y-2">
                <p className="text-xs text-dim">
                  Read as <Badge>{preview.data.format}</Badge> from the first {preview.data.rows_read} rows{preview.data.skipped > 0 && <>, {preview.data.skipped} skipped for empty fields</>}. This is what the trainer sees:
                </p>
                <div className="grid gap-2 md:grid-cols-2">{preview.data.records.slice(0, 2).map((r, i) => <Example key={i} rec={r} />)}</div>
              </div>
            )}
            <ErrorText error={preview.error} />
          </div>
        </Panel>}
        {stage === 'finetune' && <>
        {technique !== 'full' && (
          <Panel title="LoRA adapter">
            <div className="grid gap-4 p-4 md:grid-cols-4">
              <Num label="Rank (r)" value={lora.r} min={1} step={1} onChange={(v) => setLo('r', v)} hint="Adapter size; 8 to 64 is typical" />
              <Num label="Alpha" value={lora.alpha} min={1} step={1} onChange={(v) => setLo('alpha', v)} hint="Scale; often 2 × rank" />
              <Num label="Dropout" value={lora.dropout} step={0.01} onChange={(v) => setLo('dropout', v)} />
              <Field label="Target modules" hint="all-linear, or names like q_proj,v_proj"><Input value={lora.target_modules} onChange={(e) => setLo('target_modules', e.target.value)} /></Field>
              <Toggle label="rsLoRA" value={!!lora.rslora} onChange={(v) => setLo('rslora', v)} hint="Rank-stabilized scaling, better at high ranks" />
              <Toggle label="DoRA" value={!!lora.dora} onChange={(v) => setLo('dora', v)} hint="Weight-decomposed LoRA; slower, sometimes better" />
            </div>
          </Panel>
        )}

        <Panel title="Training">
          <div className="grid gap-4 p-4 md:grid-cols-4">
            <Num label="Epochs" value={t.epochs} step={0.5} onChange={(v) => setTr('epochs', v)} />
            <Num label="Max steps" value={t.max_steps} step={1} onChange={(v) => setTr('max_steps', v)} hint="0 = use epochs" />
            <Num label="Learning rate" value={t.lr} onChange={(v) => setTr('lr', v)} hint="2e-4 for LoRA, 1e-5 to 2e-5 for full" />
            <Num label="Batch size" value={t.batch_size} min={1} step={1} onChange={(v) => setTr('batch_size', v)} />
            <Num label="Gradient accumulation" value={t.grad_accum} min={1} step={1} onChange={(v) => setTr('grad_accum', v)} hint={`Effective batch ${t.batch_size * t.grad_accum}`} />
            <Num label="Max length (tokens)" value={t.max_length} min={32} step={64} onChange={(v) => setTr('max_length', v)} />
            <Num label="Warmup share" value={t.warmup_ratio} step={0.01} onChange={(v) => setTr('warmup_ratio', v)} />
            <Num label="Weight decay" value={t.weight_decay} step={0.01} onChange={(v) => setTr('weight_decay', v)} />
            <Field label="Optimizer" hint={gpuOnlyOpt ? 'Needs an NVIDIA GPU' : undefined}>
              <Select value={t.optimizer} onChange={(e) => setTr('optimizer', e.target.value)} className="w-full">{c.optimizers.map((o) => <option key={o}>{o}</option>)}</Select>
            </Field>
            <Field label="Scheduler">
              <Select value={t.scheduler} onChange={(e) => setTr('scheduler', e.target.value)} className="w-full">{c.schedulers.map((o) => <option key={o}>{o}</option>)}</Select>
            </Field>
            <Num label="Max grad norm" value={t.max_grad_norm} step={0.1} onChange={(v) => setTr('max_grad_norm', v)} />
            <Num label="Log every N steps" value={t.logging_steps} min={1} step={1} onChange={(v) => setTr('logging_steps', v)} />
            <Num label="Checkpoint every N steps" value={t.save_steps} min={1} step={10} onChange={(v) => setTr('save_steps', v)} hint="Pause and resume use these" />
            <Num label="Evaluate every N steps" value={t.eval_steps} step={10} onChange={(v) => setTr('eval_steps', v)} hint="0 = once per epoch" />
            <DevicePicker value={resources} onChange={setResources} suggestGb={fit.data?.estimate_gb} />
            {method === 'dpo' && <Num label="DPO beta" value={t.beta} step={0.05} onChange={(v) => setTr('beta', v)} hint="How far from the base model it may move" />}
            {method === 'dpo' && (
              <Field label="DPO loss">
                <Select value={t.dpo_loss} onChange={(e) => setTr('dpo_loss', e.target.value)} className="w-full">{c.dpo_losses.map((o) => <option key={o}>{o}</option>)}</Select>
              </Field>
            )}
            <div className="space-y-2 md:col-span-2">
              <Toggle label="Gradient checkpointing" value={!!t.gradient_checkpointing} onChange={(v) => setTr('gradient_checkpointing', v)} hint="Less memory, about 30% slower" />
              {method === 'sft' && <Toggle label="Packing" value={!!t.packing} onChange={(v) => setTr('packing', v)} hint="Join short examples into full-length sequences; faster on short data" />}
            </div>
          </div>
        </Panel>
        </>}
      </div>

      <div className="space-y-4">
        {stage !== 'format' && <Panel title="Will it fit?">
          <div className="space-y-3 p-4 text-[12px]">
            {fit.data ? (
              <>
                <p className="flex items-center gap-1.5 font-medium">
                  {fit.data.ok ? <CheckCircle2 className="size-4 text-ok" /> : <XCircle className="size-4 text-bad" />}
                  {fit.data.ok ? 'Ready to train here' : "Won't run as set up"}
                </p>
                <dl className="space-y-1">
                  <div className="flex justify-between"><dt className="text-dim">Parameters</dt><dd className="tabular">{formatParams(fit.data.params)}</dd></div>
                  <div className="flex justify-between"><dt className="text-dim">Estimated memory</dt><dd className="tabular">{fit.data.estimate_gb != null ? `${fit.data.estimate_gb} GB` : '—'}</dd></div>
                  <div className="flex justify-between"><dt className="text-dim">Context</dt><dd className="tabular">{fit.data.context_length?.toLocaleString() ?? '—'} tokens</dd></div>
                  {fit.data.gpus.map((g, i) => <div key={i} className="flex justify-between"><dt className="text-dim">{g.name}</dt><dd className="tabular">{(g.memory_total_mb / 1024).toFixed(0)} GB</dd></div>)}
                  {!fit.data.gpus.length && <div className="flex justify-between"><dt className="text-dim">GPU</dt><dd>None found</dd></div>}
                </dl>
                {fit.data.problems.map((p) => <p key={p} className="flex gap-1.5 text-bad"><XCircle className="mt-0.5 size-3.5 shrink-0" />{p}</p>)}
                {fit.data.warnings.map((w) => <p key={w} className="flex gap-1.5 text-sun"><AlertTriangle className="mt-0.5 size-3.5 shrink-0" />{w}</p>)}
                <p className="text-[11px] text-faint">The memory figure is an estimate for planning, from the parameter count, technique, max length and batch size.</p>
              </>
            ) : <p className="text-dim">Checking…</p>}
          </div>
        </Panel>}
        {stage === 'finetune' && <Panel>
          <div className="space-y-3 p-4">
            <p className="break-words text-dim">{ready.find(m => m.id === modelId)?.ref} · {name || 'Automatic run name'}</p>
            <Button variant="primary" className="w-full" disabled={!modelId || !datasetId || !preview.data?.ok || launch.isPending} onClick={() => launch.mutate()}>
              <Play />{launch.isPending ? 'Starting…' : 'Start fine-tuning'}
            </Button>
            <ErrorText error={launch.error} />
            <p className="text-[11px] text-faint">Runs on the fine-tuning worker. Loss, eval loss, perplexity and memory update live; you can pause and resume from the last checkpoint.</p>
          </div>
        </Panel>}
      </div>
    </div>
  )
}
