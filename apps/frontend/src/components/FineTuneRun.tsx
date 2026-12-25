import { useMutation } from '@tanstack/react-query'
import { Send } from 'lucide-react'
import { useState } from 'react'
import { ChartFrame, fmt, Legend, LineSeries } from '@/components/charts'
import { Button } from '@/components/ui/button'
import { Input, Textarea } from '@/components/ui/input'
import { ErrorText, Panel } from '@/components/ui/misc'
import { api, type ChatMessage, type Experiment } from '@/lib/api'

const TILES: [string, string][] = [
  ['train_loss', 'Train loss'], ['eval_loss', 'Eval loss'], ['eval_perplexity', 'Perplexity'], ['eval_reward_accuracy', 'Reward accuracy'],
  ['steps', 'Steps'], ['trainable_parameters', 'Trainable params'], ['train_rows', 'Training rows'], ['eval_rows', 'Eval rows'],
]

/** Live and final charts for a fine-tuning run. Every number comes from the trainer's logs. */
export function FineTuneCharts({ exp, series }: { exp: Experiment; series?: Record<string, [number, number][]> }) {
  const pick = (names: string[]) => Object.fromEntries(names.filter((n) => series?.[n]?.length).map((n) => [n.replace(/_/g, ' '), series![n]]))
  const loss = pick(['train_loss', 'eval_loss'])
  const reward = pick(['reward_accuracy', 'eval_reward_accuracy'])
  const tiles = TILES.filter(([k]) => exp.metrics?.[k] != null)
  return (
    <div className="space-y-4">
      {tiles.length > 0 && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {tiles.map(([k, label]) => (
            <div key={k} className="rounded-2xl border border-line bg-panel px-4 py-3">
              <p className="text-[11px] text-faint">{label}</p>
              <p className="tabular text-lg font-semibold">{k.includes('param') || k.endsWith('rows') || k === 'steps' ? Number(exp.metrics[k]).toLocaleString() : fmt(exp.metrics[k])}</p>
            </div>
          ))}
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        {Object.keys(loss).length > 0 && <ChartFrame title="Loss per step" legend={<Legend items={Object.keys(loss)} />}><LineSeries series={loss} xLabel="step" /></ChartFrame>}
        {series?.eval_perplexity?.length ? <ChartFrame title="Eval perplexity" note="exp(eval loss) on held-out rows"><LineSeries series={{ perplexity: series.eval_perplexity }} xLabel="step" /></ChartFrame> : null}
        {Object.keys(reward).length > 0 && <ChartFrame title="Reward accuracy" note="Share of pairs where the chosen answer wins" legend={<Legend items={Object.keys(reward)} />}><LineSeries series={reward} xLabel="step" /></ChartFrame>}
        {series?.reward_margin?.length ? <ChartFrame title="Reward margin"><LineSeries series={{ margin: series.reward_margin }} xLabel="step" /></ChartFrame> : null}
        {series?.lr?.length ? <ChartFrame title="Learning rate"><LineSeries series={{ 'learning rate': series.lr }} xLabel="step" /></ChartFrame> : null}
        {series?.gpu_memory_mb?.length ? <ChartFrame title="GPU memory (MB)" note="Peak allocated by the trainer"><LineSeries series={{ memory: series.gpu_memory_mb }} xLabel="step" /></ChartFrame> : null}
        {series?.grad_norm?.length ? <ChartFrame title="Gradient norm"><LineSeries series={{ 'grad norm': series.grad_norm }} xLabel="step" /></ChartFrame> : null}
      </div>
    </div>
  )
}

export function Samples({ exp }: { exp: Experiment }) {
  const samples: { prompt: string | ChatMessage[]; output: string }[] = exp.results?.samples ?? []
  const ask = (p: string | ChatMessage[]) => (Array.isArray(p) ? p.filter((m) => m.role === 'user').at(-1)?.content ?? '' : p)
  if (!samples.length) return null
  return (
    <Panel title="Sample answers after training" action={<span className="text-[11px] text-faint">Greedy decoding on held-out prompts</span>}>
      <ul className="divide-y divide-line">
        {samples.map((s, i) => (
          <li key={i} className="space-y-1 px-4 py-3 text-[12px]">
            <p className="text-dim">{ask(s.prompt)}</p>
            <p className="whitespace-pre-wrap">{s.output || <span className="text-faint">(empty answer)</span>}</p>
          </li>
        ))}
      </ul>
    </Panel>
  )
}

export function ChatTest({ exp }: { exp: Experiment }) {
  const [system, setSystem] = useState('')
  const [input, setInput] = useState('')
  const [history, setHistory] = useState<ChatMessage[]>([])
  const [compare, setCompare] = useState<string | null>(null)
  const [maxTokens, setMaxTokens] = useState(200)
  const [temperature, setTemperature] = useState(0.7)
  const msgs = (h: ChatMessage[]) => [...(system ? [{ role: 'system' as const, content: system }] : []), ...h]
  const send = useMutation({
    mutationFn: async (h: ChatMessage[]) => api.chat(exp.id, { messages: msgs(h), max_new_tokens: maxTokens, temperature }),
    onSuccess: (r, h) => setHistory([...h, { role: 'assistant', content: r.output }]),
  })
  const base = useMutation({
    mutationFn: (h: ChatMessage[]) => api.chat(exp.id, { messages: msgs(h), max_new_tokens: maxTokens, temperature, base_only: true }),
    onSuccess: (r) => setCompare(r.output),
  })
  const submit = () => {
    if (!input.trim()) return
    const h = [...history, { role: 'user' as const, content: input }]
    setHistory(h)
    setInput('')
    setCompare(null)
    send.mutate(h)
  }
  const lastUser = [...history].reverse().find((m) => m.role === 'user')
  return (
    <Panel title="Chat with the model" action={history.length > 0 && <Button size="sm" variant="ghost" onClick={() => { setHistory([]); setCompare(null) }}>Clear</Button>}>
      <div className="space-y-3 p-4">
        <Input value={system} onChange={(e) => setSystem(e.target.value)} placeholder="System prompt (optional)" />
        <div className="max-h-96 space-y-2 overflow-auto">
          {history.map((m, i) => (
            <div key={i} className={m.role === 'user' ? 'ml-auto w-fit max-w-[85%] rounded-lg bg-hover px-3 py-2 text-[13px]' : 'w-fit max-w-[85%] whitespace-pre-wrap rounded-lg border border-line px-3 py-2 text-[13px]'}>{m.content}</div>
          ))}
          {send.isPending && <p className="text-xs text-dim">Generating… the first answer loads the model, which can take a minute.</p>}
        </div>
        {compare != null && (
          <div className="rounded-lg border border-dashed border-line px-3 py-2 text-[13px]">
            <p className="mb-1 text-[11px] text-faint">The base model, before fine-tuning, answered:</p>
            <p className="whitespace-pre-wrap">{compare}</p>
          </div>
        )}
        <ErrorText error={send.error ?? base.error} />
        <div className="flex gap-2">
          <Textarea value={input} onChange={(e) => setInput(e.target.value)} className="min-h-10" placeholder="Ask something"
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit() } }} />
          <Button variant="primary" aria-label="Send" onClick={submit} disabled={send.isPending}><Send /></Button>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-[12px]">
          <label className="flex items-center gap-2 text-dim">Max tokens<Input type="number" className="w-20" value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} /></label>
          <label className="flex items-center gap-2 text-dim">Temperature<Input type="number" step={0.1} className="w-20" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} /></label>
          {lastUser && <Button size="sm" variant="ghost" disabled={base.isPending} onClick={() => base.mutate(history.slice(0, history.lastIndexOf(lastUser) + 1))}>{base.isPending ? 'Asking the base model…' : 'Compare with the base model'}</Button>}
        </div>
      </div>
    </Panel>
  )
}
