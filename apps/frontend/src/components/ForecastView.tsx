import { useMutation } from '@tanstack/react-query'
import { useState } from 'react'
import { Area, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axis, ChartFrame, fmt, grid, Legend, seriesColor, tip } from '@/components/charts'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ErrorText, Panel } from '@/components/ui/misc'
import { api, type Experiment } from '@/lib/api'

type Point = { date: string; history?: number | null; actual?: number | null; predicted?: number | null; baseline?: number | null; forecast?: number | null; band?: [number, number] | null }

const day = (iso: string) => iso.slice(0, iso.includes('T00:00:00') || !iso.includes('T') ? 10 : 16).replace('T', ' ')

/** History, the held-out periods with the model's and the baseline's forecasts, and the forecast ahead with its interval. */
export function ForecastCharts({ exp }: { exp: Experiment }) {
  const f = exp.results?.forecast
  if (!f) return null
  const pts = new Map<string, Point>()
  const at = (d: string) => pts.get(d) ?? (pts.set(d, { date: d }), pts.get(d)!)
  const ho = f.holdout
  const held = new Set<string>(ho.dates.slice(1))  // the first held-out point stays on the history line so the two join
  f.history.dates.forEach((d: string, i: number) => { if (!held.has(d)) at(d).history = f.history.values[i] })
  ho.dates.forEach((d: string, i: number) => {
    const p = at(d)
    p.actual = ho.actual[i]; p.predicted = ho.predicted[i]; p.baseline = ho.baseline[i]
    if (ho.lower[i] != null) p.band = [ho.lower[i], ho.upper[i]]
  })
  const last = f.history.dates.at(-1)
  if (last) at(last).forecast = f.history.values.at(-1)  // joins the forecast line to the history
  f.future.forEach((r: any) => { const p = at(r.date); p.forecast = r.forecast; if (r.lower != null) p.band = [r.lower, r.upper] })
  const data = [...pts.values()].sort((a, b) => a.date.localeCompare(b.date))
  const pct = Math.round(f.interval * 100)
  const m = exp.metrics
  const beat = m.test_mae != null && m.baseline_mae != null ? (m.test_mae < m.baseline_mae ? 'beats' : 'does not beat') : null
  return (
    <div className="space-y-4">
      <ChartFrame title={`Forecast of ${exp.config?.target ?? 'the series'}, ${f.frequency_label}`} height={340}
        note={`${f.periods} periods${f.filled_periods ? `, ${f.filled_periods} missing filled by interpolation` : ''}. Shaded: ${pct}% interval.`}
        legend={<Legend items={['history (dotted: held out)', 'forecast on held-out', 'seasonal naive', 'forecast ahead']} colors={[0, 1, 2, 3].map(seriesColor)} />}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
            {grid}
            <XAxis dataKey="date" {...axis} tickFormatter={day} minTickGap={40} />
            <YAxis {...axis} width={56} tickFormatter={fmt} domain={['auto', 'auto']} />
            <Tooltip {...tip} labelFormatter={(l) => day(String(l))} formatter={(v: any) => (Array.isArray(v) ? `${fmt(v[0])} to ${fmt(v[1])}` : fmt(v))} />
            <Area dataKey="band" name={`${pct}% interval`} stroke="none" fill={seriesColor(3)} fillOpacity={0.22} isAnimationActive={false} connectNulls={false} />
            <Line dataKey="history" name="history" stroke={seriesColor(0)} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="actual" name="held-out actual" stroke={seriesColor(0)} strokeWidth={2} strokeDasharray="2 3" dot={false} isAnimationActive={false} />
            <Line dataKey="predicted" name="forecast on held-out" stroke={seriesColor(1)} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="baseline" name="seasonal naive" stroke={seriesColor(2)} strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
            <Line dataKey="forecast" name="forecast ahead" stroke={seriesColor(3)} strokeWidth={2} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </ChartFrame>
      {beat && (
        <p className="text-[12px] text-dim">
          On the last {f.horizon} periods the model {beat} the seasonal naive baseline: MAE {fmt(m.test_mae)} against {fmt(m.baseline_mae)}.
          {m.test_interval_coverage != null && ` ${Math.round(m.test_interval_coverage * 100)}% of held-out values fell inside the ${pct}% interval.`}
        </p>
      )}
    </div>
  )
}

/** Forecast any number of periods ahead with the saved model. */
export function ForecastPredict({ exp }: { exp: Experiment }) {
  const [h, setH] = useState<number>(exp.results?.forecast?.horizon ?? 12)
  const run = useMutation({ mutationFn: () => api.predict(exp.id, [{ horizon: h }]) })
  const rows = (run.data?.predictions ?? []) as { date: string; forecast: number; lower: number | null; upper: number | null }[]
  return (
    <Panel title="Forecast ahead">
      <div className="space-y-3 p-4">
        <div className="flex flex-wrap items-end gap-2">
          <label className="space-y-1 text-xs text-dim">Periods<Input type="number" min={1} max={1000} className="w-28" value={h} onChange={(e) => setH(+e.target.value)} /></label>
          <Button onClick={() => run.mutate()} disabled={run.isPending}>{run.isPending ? 'Forecasting…' : 'Forecast'}</Button>
        </div>
        <ErrorText error={run.error} />
        {rows.length > 0 && (
          <div className="max-h-72 overflow-auto rounded-md border border-line">
            <table className="w-full text-[12px]">
              <thead className="sticky top-0 bg-panel text-left text-faint"><tr>{['Period', 'Forecast', 'Lower', 'Upper'].map((t) => <th key={t} className="px-3 py-1.5 font-medium">{t}</th>)}</tr></thead>
              <tbody className="divide-y divide-line">
                {rows.map((r) => <tr key={r.date}><td className="px-3 py-1.5">{day(r.date)}</td><td className="tabular px-3 py-1.5">{fmt(r.forecast)}</td><td className="tabular px-3 py-1.5 text-dim">{fmt(r.lower)}</td><td className="tabular px-3 py-1.5 text-dim">{fmt(r.upper)}</td></tr>)}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </Panel>
  )
}
