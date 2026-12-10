import { useQuery } from '@tanstack/react-query'
import { GitCompare, X } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { fmt } from '@/components/charts'
import { MetricGrid } from '@/components/Evaluation'
import { duration, headline, StatusPill } from '@/components/RunStatus'
import { Button } from '@/components/ui/button'
import { Meter, Panel } from '@/components/ui/misc'
import { ACTIVE, api, type Experiment } from '@/lib/api'
import { cn, timeAgo } from '@/lib/utils'

export function ExperimentTable({ rows, showProject }: { rows: Experiment[]; showProject?: Record<string, string> }) {
  const [picked, setPicked] = useState<string[]>([])
  const [comparing, setComparing] = useState(false)
  const pickedTask = rows.find((r) => r.id === picked[0])?.task
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length >= 6 ? p : [...p, id]))
  return (
    <div className="space-y-4">
      {picked.length > 0 && (
        <div className="flex items-center gap-2 text-xs text-dim">
          {picked.length} selected
          <Button size="sm" variant="primary" disabled={picked.length < 2} onClick={() => setComparing(true)}><GitCompare />Compare</Button>
          <Button size="sm" variant="ghost" onClick={() => { setPicked([]); setComparing(false) }}>Clear</Button>
        </div>
      )}
      {comparing && picked.length >= 2 && <Compare ids={picked} onClose={() => setComparing(false)} />}
      <div className="overflow-hidden rounded-lg border border-line">
        <table className="w-full text-left text-[12px]">
          <thead className="bg-panel text-[11px] text-dim">
            <tr>
              <th className="w-8 px-3 py-2" />
              <th className="px-3 py-2 font-medium">Run</th>
              {showProject && <th className="px-3 py-2 font-medium">Project</th>}
              <th className="px-3 py-2 font-medium">Status</th>
              <th className="px-3 py-2 font-medium">Algorithm</th>
              <th className="px-3 py-2 text-right font-medium">Key metric</th>
              <th className="px-3 py-2 text-right font-medium">Duration</th>
              <th className="px-3 py-2 text-right font-medium">Started</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {rows.map((e) => {
              const h = headline(e)
              return (
                <tr key={e.id} className="hover:bg-hover/40">
                  <td className="px-3 py-2"><input type="checkbox" aria-label={`Select ${e.name}`} className="accent-[var(--color-accent)]" checked={picked.includes(e.id)} onChange={() => toggle(e.id)} disabled={e.status !== 'completed' || (!!pickedTask && e.task !== pickedTask)} title={pickedTask && e.task !== pickedTask ? 'Compare runs of the same task' : undefined} /></td>
                  <td className="max-w-72 px-3 py-2"><Link to={`/experiments/${e.id}`} className="block truncate font-medium hover:underline">{e.name}</Link></td>
                  {showProject && <td className="px-3 py-2 text-dim"><Link to={`/projects/${e.project_id}/experiments`} className="hover:underline">{showProject[e.project_id] ?? '—'}</Link></td>}
                  <td className="px-3 py-2">
                    {ACTIVE.includes(e.status) && e.status !== 'queued' && e.status !== 'pending'
                      ? <div className="w-32 space-y-1"><StatusPill status={e.status} /><Meter value={e.progress * 100} /></div>
                      : <StatusPill status={e.status} />}
                  </td>
                  <td className="px-3 py-2 text-dim">{e.algorithm.replace(/_/g, ' ')}</td>
                  <td className="tabular px-3 py-2 text-right">{h ? <><span className="mr-1.5 text-faint">{h[0]}</span>{fmt(h[1])}</> : <span className="text-faint">—</span>}</td>
                  <td className="tabular px-3 py-2 text-right text-dim">{duration(e)}</td>
                  <td className="px-3 py-2 text-right text-faint">{timeAgo(e.created_at)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Compare({ ids, onClose }: { ids: string[]; onClose: () => void }) {
  const q = useQuery({ queryKey: ['compare', ids], queryFn: () => api.compare(ids) })
  const runs = q.data ?? []
  const keys = [...new Set(runs.flatMap((r) => Object.keys(r.metrics)))].filter((k) => !k.startsWith('train_')).sort()
  const higherBetter = (k: string) => !/(mae|mse|rmse|mape|log_loss|davies|seconds|std|noise)/.test(k)
  const paramKeys = [...new Set(runs.flatMap((r) => Object.keys(r.results?.params ?? {})))]
  return (
    <Panel title="Comparison" action={<Button size="icon" variant="ghost" onClick={onClose} aria-label="Close comparison"><X /></Button>}>
      <div className="overflow-auto">
        <table className="w-full text-[12px]">
          <thead><tr className="text-[11px] text-dim"><th className="px-4 py-2 text-left font-medium">Metric</th>{runs.map((r) => <th key={r.id} className="max-w-40 truncate px-4 py-2 text-right font-medium">{r.name}</th>)}</tr></thead>
          <tbody className="divide-y divide-line">
            {keys.map((k) => {
              const vals = runs.map((r) => r.metrics[k])
              const present = vals.filter((v) => v != null)
              const best = present.length > 1 ? (higherBetter(k) ? Math.max(...present) : Math.min(...present)) : null
              return (
                <tr key={k}>
                  <td className="px-4 py-1.5 text-dim">{k.replace(/_/g, ' ')}</td>
                  {vals.map((v, i) => <td key={i} className={cn('tabular px-4 py-1.5 text-right', v === best && 'font-semibold text-ok')}>{v == null ? '—' : fmt(v)}{v === best && <span className="sr-only"> (best)</span>}</td>)}
                </tr>
              )
            })}
            {paramKeys.map((k) => (
              <tr key={`p-${k}`} className="text-faint">
                <td className="px-4 py-1.5">param: {k}</td>
                {runs.map((r) => <td key={r.id} className="tabular px-4 py-1.5 text-right">{String(r.results?.params?.[k] ?? '—')}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-4 py-2 text-[11px] text-faint">Best value per metric is bold. Training-split metrics are left out.</p>
    </Panel>
  )
}

export { MetricGrid }
