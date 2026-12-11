import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, CheckCircle2, Info } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Bar, BarChart, Cell, ComposedChart, Line, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axis, Bars, ChartFrame, fmt, grid, Histogram, seriesColor, tip } from '@/components/charts'
import { Select } from '@/components/ui/input'
import { ErrorText, Panel } from '@/components/ui/misc'
import { api, type ColumnSummary, type Dataset } from '@/lib/api'
import { cn, formatCount } from '@/lib/utils'

type Warning = { column: string | null; kind: string; severity: 'high' | 'medium' | 'low'; message: string; fix: string | null }

const SEVERITY: Record<Warning['severity'], { icon: ReactNode; cls: string; label: string }> = {
  high: { icon: <AlertTriangle className="size-4" />, cls: 'text-bad', label: 'High' },
  medium: { icon: <AlertTriangle className="size-4" />, cls: 'text-sun', label: 'Medium' },
  low: { icon: <Info className="size-4" />, cls: 'text-dim', label: 'Low' },
}

/** Warnings about columns that usually hurt a model, including target leakage when a target is chosen. */
export function DataQuality({ dsId, cols }: { dsId: string; cols: ColumnSummary[] }) {
  const [target, setTarget] = useState('')
  const q = useQuery({ queryKey: ['eda', dsId, 'quality', target], queryFn: () => api.eda<{ warnings: Warning[]; duplicate_rows: number }>(dsId, 'quality', { target: target || undefined }), enabled: !!dsId })
  const ws = q.data?.warnings ?? []
  return (
    <Panel title={<span className="flex items-center gap-2">Data checks {q.data && <span className="text-xs font-normal text-faint">{ws.length ? `${ws.length} to look at` : 'nothing found'}</span>}</span>}
      action={<Select aria-label="Target column for leakage checks" value={target} onChange={(e) => setTarget(e.target.value)} className="h-7 w-48">
        <option value="">No target (skip leakage)</option>{cols.map((c) => <option key={c.name}>{c.name}</option>)}
      </Select>}>
      <ErrorText error={q.error} />
      {q.data && !ws.length && <p className="flex items-center gap-2 px-4 py-3 text-[13px] text-dim"><CheckCircle2 className="size-4 text-ok" />No constant, ID-like, mostly missing, duplicated or leaking columns in this sample.</p>}
      {ws.length > 0 && (
        <ul className="max-h-72 divide-y divide-line overflow-auto">
          {ws.map((w, i) => (
            <li key={i} className="flex items-start gap-3 px-4 py-2.5">
              <span className={cn('mt-0.5', SEVERITY[w.severity].cls)} title={`${SEVERITY[w.severity].label} priority`}>{SEVERITY[w.severity].icon}</span>
              <div className="min-w-0 flex-1">
                <p className="text-[13px]">{w.column && <span className="font-medium">{w.column}: </span>}{w.message}</p>
                {w.fix && <p className="text-xs text-faint">{w.fix}</p>}
              </div>
              <span className={cn('shrink-0 text-[11px]', SEVERITY[w.severity].cls)}>{SEVERITY[w.severity].label}</span>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  )
}

type TsPoint = { t: string; y: number | null; trend: number | null; seasonal: number | null; resid: number | null; n: number }
type Ts = { freq: string; season_length: number; periods: number; missing_periods: number; points: TsPoint[]; acf: number[]; acf_band: number
  by_weekday: { label: string; mean: number | null; n: number }[]; by_month: { label: string; mean: number | null; n: number }[]; by_hour: { label: string; mean: number | null; n: number }[] }

/** Trend, seasonal pattern, autocorrelation and calendar profiles of one value over time. */
export function TimeSeries({ dsId, cols }: { dsId: string; cols: ColumnSummary[] }) {
  const timeCols = cols.filter((c) => c.kind !== 'numeric' || /date|time|timestamp/i.test(c.type))
  const numeric = cols.filter((c) => c.kind === 'numeric')
  const guess = timeCols.find((c) => /date|time|day|month|created|_at$/i.test(c.name) || /timestamp|date/i.test(c.type))
  const [time, setTime] = useState(guess?.name ?? '')
  const [value, setValue] = useState('')
  const [freq, setFreq] = useState('auto')
  const q = useQuery({ queryKey: ['eda', dsId, 'ts', time, value, freq], queryFn: () => api.eda<Ts>(dsId, 'timeseries', { time, value: value || undefined, freq }), enabled: !!time, retry: false })
  const d = q.data
  const label = value ? `Mean ${value}` : 'Rows'
  const calendar = d ? (d.by_hour.length && d.freq === 'hour' ? { name: 'hour of day', rows: d.by_hour } : d.freq === 'month' || d.freq === 'week' ? { name: 'month', rows: d.by_month } : { name: 'weekday', rows: d.by_weekday }) : null
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="mr-2 text-[13px] font-medium">Over time</h3>
        <Select aria-label="Time column" value={time} onChange={(e) => setTime(e.target.value)} className="h-7 w-44">
          <option value="">Time column…</option>{timeCols.map((c) => <option key={c.name}>{c.name}</option>)}
        </Select>
        <Select aria-label="Value" value={value} onChange={(e) => setValue(e.target.value)} className="h-7 w-44">
          <option value="">Count rows</option>{numeric.map((c) => <option key={c.name}>{c.name}</option>)}
        </Select>
        <Select aria-label="Period" value={freq} onChange={(e) => setFreq(e.target.value)} className="h-7 w-32">
          {['auto', 'hour', 'day', 'week', 'month'].map((f) => <option key={f} value={f}>{f === 'auto' ? 'Auto period' : `Per ${f}`}</option>)}
        </Select>
        {d && <span className="text-xs text-faint">{formatCount(d.periods)} {d.freq}s{d.missing_periods ? `, ${d.missing_periods} with no rows (filled in for the trend)` : ''}</span>}
      </div>
      {!time && <p className="text-xs text-faint">Pick a column with dates to see trend, seasonality and autocorrelation.</p>}
      <ErrorText error={q.error} />
      {d && (
        <div className="grid gap-4 lg:grid-cols-2">
          <ChartFrame title={`${label} per ${d.freq}, with trend`} height={260} legend={<><Key i={0} name={label} /><Key i={1} name={`Trend (${d.season_length}-${d.freq} moving average)`} /></>}>
            <ResponsiveContainer>
              <ComposedChart data={d.points} margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
                {grid}
                <XAxis dataKey="t" {...axis} tickFormatter={(t: string) => t.slice(0, d.freq === 'hour' ? 13 : 10)} minTickGap={40} />
                <YAxis {...axis} width={52} tickFormatter={fmt} domain={['auto', 'auto']} />
                <Tooltip {...tip} formatter={(v) => fmt(v)} />
                <Line dataKey="y" name={label} stroke={seriesColor(0)} strokeWidth={1.5} dot={false} isAnimationActive={false} connectNulls={false} />
                <Line dataKey="trend" name="Trend" stroke={seriesColor(1)} strokeWidth={2} dot={false} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </ChartFrame>
          <ChartFrame title="Autocorrelation" note="Bars outside the band are unlikely to be chance (95%)" height={260}>
            <ResponsiveContainer>
              <BarChart data={d.acf.map((v, lag) => ({ lag, v })).slice(1)} margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
                {grid}
                <ReferenceArea y1={-d.acf_band} y2={d.acf_band} fill="var(--color-chart-track)" fillOpacity={0.6} />
                <XAxis dataKey="lag" {...axis} />
                <YAxis {...axis} width={40} domain={[-1, 1]} tickFormatter={fmt} />
                <Tooltip {...tip} formatter={(v) => fmt(v)} labelFormatter={(l) => `Lag ${l} ${d.freq}s`} />
                <Bar dataKey="v" name="Correlation" radius={[2, 2, 0, 0]} isAnimationActive={false}>
                  {d.acf.slice(1).map((_, i) => <Cell key={i} fill={(i + 1) % d.season_length === 0 ? seriesColor(1) : seriesColor(0)} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>
          {d.points.some((p) => p.seasonal != null) && (
            <ChartFrame title={`Seasonal pattern (one ${d.season_length}-${d.freq} cycle)`} note="Average difference from the trend" height={220}>
              <Bars data={d.points.slice(0, d.season_length).map((p, i) => ({ step: calendarStep(d.freq, p.t, i), effect: p.seasonal }))} x="step" y="effect" />
            </ChartFrame>
          )}
          {calendar && (
            <ChartFrame title={`${label} by ${calendar.name}`} note="From the rows themselves" height={220}>
              <Bars data={calendar.rows.filter((r) => r.n > 0).map((r) => ({ label: r.label, value: r.mean }))} x="label" y="value" />
            </ChartFrame>
          )}
        </div>
      )}
    </section>
  )
}

function calendarStep(freq: string, t: string, i: number) {
  if (freq === 'day') return new Date(t + 'Z').toLocaleDateString(undefined, { weekday: 'short', timeZone: 'UTC' })
  if (freq === 'hour') return t.slice(11, 13)
  if (freq === 'month') return new Date(t + '-01T00:00:00Z').toLocaleDateString(undefined, { month: 'short', timeZone: 'UTC' })
  return String(i + 1)
}

function Key({ i, name }: { i: number; name: string }) {
  return <span className="flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 rounded" style={{ background: seriesColor(i) }} />{name}</span>
}

type TextStats = { rows: number; missing: number; empty: number; distinct: number; vocabulary: number
  chars: { mean: number; median: number; max: number; counts: number[]; edges: number[] }; words: { mean: number; median: number; max: number; counts: number[]; edges: number[] }
  top_words: { value: string; count: number }[]; top_bigrams: { value: string; count: number }[] }

/** Lengths and the most common words of a text column. */
export function TextColumn({ dsId, cols }: { dsId: string; cols: ColumnSummary[] }) {
  const textCols = cols.filter((c) => c.kind !== 'numeric' && !/date|time/i.test(c.type))
  const longest = [...textCols].sort((a, b) => b.unique - a.unique)[0]
  const [col, setCol] = useState(longest?.name ?? '')
  const q = useQuery({ queryKey: ['eda', dsId, 'text', col], queryFn: () => api.eda<TextStats>(dsId, 'text', { column: col }), enabled: !!col, retry: false })
  const d = q.data
  if (!textCols.length) return null
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="mr-2 text-[13px] font-medium">Text</h3>
        <Select aria-label="Text column" value={col} onChange={(e) => setCol(e.target.value)} className="h-7 w-44">{textCols.map((c) => <option key={c.name}>{c.name}</option>)}</Select>
        {d && <span className="text-xs text-faint">{formatCount(d.distinct)} distinct texts, {formatCount(d.vocabulary)} different words, {formatCount(d.missing)} missing, {formatCount(d.empty)} empty</span>}
      </div>
      <ErrorText error={q.error} />
      {d && (
        <div className="grid gap-4 lg:grid-cols-2">
          <ChartFrame title="Words per text" note={`Median ${fmt(d.words.median)}, longest ${formatCount(d.words.max)}`}><Histogram counts={d.words.counts} edges={d.words.edges} /></ChartFrame>
          <ChartFrame title="Characters per text" note={`Median ${fmt(d.chars.median)}, longest ${formatCount(d.chars.max)}`}><Histogram counts={d.chars.counts} edges={d.chars.edges} /></ChartFrame>
          <ChartFrame title="Most common words" note="Without common English words like the, and, of" height={360}><Bars data={d.top_words.slice(0, 15)} x="value" y="count" horizontal /></ChartFrame>
          <ChartFrame title="Most common word pairs" height={360}><Bars data={d.top_bigrams.slice(0, 15)} x="value" y="count" horizontal /></ChartFrame>
        </div>
      )}
    </section>
  )
}

type DriftRow = { column: string; psi: number | null; status: 'stable' | 'moderate' | 'shifted' | 'added' | 'removed'; mean_before?: number; mean_after?: number; new_values?: string[]; missing_before?: number; missing_after?: number }
const DRIFT_CLS: Record<DriftRow['status'], string> = { stable: 'text-ok', moderate: 'text-sun', shifted: 'text-bad', added: 'text-dim', removed: 'text-dim' }

/** How much each column changed between two versions of a dataset. */
export function VersionDrift({ dataset }: { dataset: Dataset }) {
  const versions = dataset.versions.map((v) => v.version)
  const [base, setBase] = useState(versions.at(-2) ?? 1)
  const [cmp, setCmp] = useState(versions.at(-1) ?? 1)
  const q = useQuery({ queryKey: ['eda', dataset.id, 'drift', base, cmp], queryFn: () => api.eda<{ columns: DriftRow[]; rows_before: number; rows_after: number }>(dataset.id, 'drift', { base, version: cmp }), enabled: base !== cmp })
  if (versions.length < 2) return null
  return (
    <Panel title="Changes between versions" action={<span className="flex items-center gap-2 text-xs text-dim">
      <Select aria-label="Earlier version" value={base} onChange={(e) => setBase(Number(e.target.value))} className="h-7 w-20">{versions.map((v) => <option key={v} value={v}>v{v}</option>)}</Select>
      to
      <Select aria-label="Later version" value={cmp} onChange={(e) => setCmp(Number(e.target.value))} className="h-7 w-20">{versions.map((v) => <option key={v} value={v}>v{v}</option>)}</Select>
    </span>}>
      <ErrorText error={q.error} />
      {q.data && (
        <div className="max-h-80 overflow-auto">
          <p className="px-4 pt-3 text-xs text-faint">{formatCount(q.data.rows_before)} rows before, {formatCount(q.data.rows_after)} after. Stability index: under 0.1 stable, 0.1 to 0.25 moderate, above 0.25 shifted.</p>
          <table className="mt-2 w-full text-left text-[12px]">
            <thead className="bg-panel text-[11px] text-dim"><tr><th className="px-4 py-2 font-medium">Column</th><th className="px-4 py-2 text-right font-medium">Index</th><th className="px-4 py-2 font-medium">Change</th><th className="px-4 py-2 font-medium">Detail</th></tr></thead>
            <tbody className="divide-y divide-line">
              {q.data.columns.map((r) => (
                <tr key={r.column}>
                  <td className="px-4 py-1.5 font-medium">{r.column}</td>
                  <td className="tabular px-4 py-1.5 text-right text-dim">{r.psi == null ? '—' : r.psi.toFixed(3)}</td>
                  <td className={cn('px-4 py-1.5', DRIFT_CLS[r.status])}>{r.status}</td>
                  <td className="px-4 py-1.5 text-dim">
                    {r.mean_before != null && `mean ${fmt(r.mean_before)} → ${fmt(r.mean_after)}`}
                    {r.new_values?.length ? `new: ${r.new_values.join(', ')}` : ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}
