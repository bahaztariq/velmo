import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Bars, ChartFrame, fmt } from '@/components/charts'
import { Button } from '@/components/ui/button'
import { Input, Select } from '@/components/ui/input'
import { ErrorText } from '@/components/ui/misc'
import { api, type DeploymentT } from '@/lib/api'

const STATUS_TONE: Record<string, string> = { shifted: 'text-bad', moderate: 'text-sun', stable: 'text-dim' }

/** Requests, errors, latency and input drift for one deployment, plus its rate limit. */
export function DeployMonitor({ dep }: { dep: DeploymentT }) {
  const qc = useQueryClient()
  const [hours, setHours] = useState(24)
  const m = useQuery({ queryKey: ['monitoring', dep.id, hours], queryFn: () => api.monitoring(dep.id, hours), refetchInterval: 30_000 })
  const [limit, setLimit] = useState<string>(dep.rate_limit == null ? '' : String(dep.rate_limit))
  const save = useMutation({
    mutationFn: () => api.setRateLimit(dep.id, limit === '' ? null : +limit),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['deployments'] }); qc.invalidateQueries({ queryKey: ['monitoring', dep.id] }) },
  })
  const d = m.data
  const label = (iso: string) => (d && d.bucket_seconds >= 86400 ? iso.slice(5, 10) : iso.slice(11, 16))
  return (
    <div className="space-y-3 rounded-md border border-line p-3">
      <div className="flex flex-wrap items-center gap-3 text-[12px]">
        <span className="font-medium">Monitoring</span>
        <Select className="h-7 w-36" value={hours} onChange={(e) => setHours(+e.target.value)} aria-label="Time range">
          <option value={1}>Last hour</option><option value={24}>Last 24 hours</option><option value={168}>Last 7 days</option><option value={720}>Last 30 days</option>
        </Select>
        <form className="ml-auto flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
          <span className="text-dim">Limit</span>
          <Input className="h-7 w-24" type="number" min={1} placeholder="none" value={limit} onChange={(e) => setLimit(e.target.value)} aria-label="Requests per minute" />
          <span className="text-dim">requests a minute</span>
          <Button size="sm" disabled={save.isPending || limit === (dep.rate_limit == null ? '' : String(dep.rate_limit))}>Save</Button>
        </form>
      </div>
      <ErrorText error={m.error ?? save.error} />
      {d && (
        <>
          <dl className="grid grid-cols-3 gap-3 sm:grid-cols-6">
            {[['Requests', d.totals.requests], ['Rows scored', d.totals.rows], ['Errors', d.totals.errors], ['Rate limited', d.totals.limited],
              ['Median latency', d.totals.p50_ms == null ? '—' : `${fmt(d.totals.p50_ms)} ms`], ['95th percentile', d.totals.p95_ms == null ? '—' : `${fmt(d.totals.p95_ms)} ms`]].map(([k, v]) => (
              <div key={k as string}><dt className="text-[11px] text-faint">{k}</dt><dd className="tabular text-[14px] font-medium">{typeof v === 'number' ? v.toLocaleString() : v}</dd></div>
            ))}
          </dl>
          {d.series.length > 0 ? (
            <div className="grid gap-3 lg:grid-cols-2">
              <ChartFrame title={`Successful requests per ${d.bucket_seconds >= 86400 ? 'day' : 'hour'}`} height={160}>
                <Bars data={d.series.map((b) => ({ time: label(b.time), requests: b.ok }))} x="time" y="requests" />
              </ChartFrame>
              <ChartFrame title="95th percentile latency (ms)" height={160}>
                <Bars data={d.series.filter((b) => b.p95_ms != null).map((b) => ({ time: label(b.time), ms: b.p95_ms }))} x="time" y="ms" />
              </ChartFrame>
            </div>
          ) : <p className="text-xs text-faint">No requests in this range.</p>}
          {d.recent_errors.length > 0 && (
            <div className="text-[12px]"><p className="mb-1 text-dim">Latest errors</p>
              <ul className="space-y-0.5">{d.recent_errors.map((e) => <li key={e.time} className="truncate text-bad" title={e.error}>{e.time.slice(0, 19).replace('T', ' ')} {e.error}</li>)}</ul>
            </div>
          )}
          <div className="text-[12px]">
            <p className="mb-1 text-dim">Inputs compared with the training data</p>
            {d.drift.available ? (
              <>
                <table className="w-full">
                  <thead className="text-left text-faint"><tr><th className="py-1 font-medium">Column</th><th className="py-1 font-medium">PSI</th><th className="py-1 font-medium">Status</th></tr></thead>
                  <tbody className="divide-y divide-line">
                    {d.drift.columns.map((c) => <tr key={c.column}><td className="py-1">{c.column}</td><td className="tabular py-1">{c.psi == null ? '—' : fmt(c.psi)}</td><td className={`py-1 ${STATUS_TONE[c.status] ?? 'text-dim'}`}>{c.status}</td></tr>)}
                  </tbody>
                </table>
                <p className="mt-1 text-[11px] text-faint">{d.drift.served_rows.toLocaleString()} recent served rows against training data version {d.drift.training_version}. PSI under 0.1 is stable, 0.1 to 0.25 moderate, above 0.25 a real shift.</p>
              </>
            ) : <p className="text-faint">{d.drift.reason}.</p>}
          </div>
        </>
      )}
    </div>
  )
}
