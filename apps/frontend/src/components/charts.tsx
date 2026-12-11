// Chart building blocks on BoardUI chart tokens (chart-1..5, chart-track, chart-cursor).
// Kerniq re-steps chart-1..5 in index.css so adjacent series pass a colour-vision check.
import type { ReactNode } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'

export const SERIES = [1, 2, 3, 4, 5].map((i) => `var(--color-chart-${i})`)
export const seriesColor = (i: number) => SERIES[i % SERIES.length]

export const axis = { stroke: 'var(--color-chart-track)', tick: { fill: 'var(--color-text-tertiary)', fontSize: 11 }, tickLine: false }
export const grid = <CartesianGrid stroke="var(--color-chart-track)" strokeDasharray="0" vertical={false} />
export const tip = {
  contentStyle: { background: 'var(--color-background-secondary-default)', border: '1px solid var(--color-chart-cursor)', borderRadius: 10, fontSize: 12, boxShadow: '0 8px 24px rgb(0 0 0 / .35)' },
  labelStyle: { color: 'var(--color-text-tertiary)' },
  itemStyle: { color: 'var(--color-text-primary)' },
  cursor: { stroke: 'var(--color-chart-cursor)', fill: 'color-mix(in srgb, var(--color-chart-cursor) 35%, transparent)' },
}

export const fmt = (v: unknown) => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return String(v ?? '—')
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return v.toLocaleString()
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2)
  return a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : v.toFixed(3)
}

export function ChartFrame({ title, note, children, height = 220, legend }: { title: ReactNode; note?: ReactNode; children: ReactNode; height?: number; legend?: ReactNode }) {
  return (
    <figure className="rounded-2xl border border-line bg-background-secondary-default">
      <figcaption className="flex items-baseline justify-between gap-3 border-b border-line px-4 py-2.5">
        <span className="text-[13px] font-medium">{title}</span>
        {note && <span className="truncate text-[11px] text-faint">{note}</span>}
      </figcaption>
      {legend && <div className="flex flex-wrap gap-3 px-4 pt-3 text-[11px] text-dim">{legend}</div>}
      <div className="px-2 py-3" style={{ height }}>{children}</div>
    </figure>
  )
}

export function Legend({ items, colors }: { items: string[]; colors?: string[] }) {
  return <>{items.map((n, i) => <span key={n} className="flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 rounded" style={{ background: colors?.[i] ?? seriesColor(i) }} />{n}</span>)}</>
}

/** Several named series against step. Identity by legend (2+ series) and by color. */
export function LineSeries({ series, xLabel = 'step' }: { series: Record<string, [number, number][]>; xLabel?: string }) {
  const names = Object.keys(series)
  const steps = new Map<number, Record<string, number>>()
  names.forEach((n) => series[n].forEach(([s, v]) => steps.set(s, { ...(steps.get(s) ?? { step: s }), [n]: v })))
  const data = [...steps.values()].sort((a, b) => a.step - b.step)
  return (
    <ResponsiveContainer>
      <LineChart data={data} margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
        {grid}
        <XAxis dataKey="step" {...axis} type="number" domain={['dataMin', 'dataMax']} name={xLabel} tickFormatter={fmt} />
        <YAxis {...axis} width={52} tickFormatter={fmt} domain={['auto', 'auto']} />
        <Tooltip {...tip} formatter={(v) => fmt(v)} labelFormatter={(l) => `${xLabel} ${l}`} />
        {names.map((n, i) => <Line key={n} dataKey={n} stroke={seriesColor(i)} strokeWidth={2} dot={data.length < 25 ? { r: 3, strokeWidth: 0, fill: seriesColor(i) } : false} isAnimationActive={false} connectNulls />)}
      </LineChart>
    </ResponsiveContainer>
  )
}

export function Bars({ data, x, y, color = SERIES[0], horizontal = false, highlight }: { data: Record<string, unknown>[]; x: string; y: string; color?: string; horizontal?: boolean; highlight?: (d: any) => boolean }) {
  return (
    <ResponsiveContainer>
      <BarChart data={data} layout={horizontal ? 'vertical' : 'horizontal'} margin={{ top: 4, right: 16, bottom: 0, left: horizontal ? 8 : 0 }} barCategoryGap={2}>
        {horizontal ? <CartesianGrid stroke="var(--color-line)" horizontal={false} /> : grid}
        {horizontal ? <XAxis type="number" {...axis} tickFormatter={fmt} /> : <XAxis dataKey={x} {...axis} interval="preserveStartEnd" tickFormatter={(v) => (typeof v === 'number' ? fmt(v) : String(v).slice(0, 14))} />}
        {horizontal ? <YAxis type="category" dataKey={x} {...axis} width={120} tickFormatter={(v) => String(v).slice(0, 18)} /> : <YAxis {...axis} width={44} tickFormatter={fmt} />}
        <Tooltip {...tip} formatter={(v) => fmt(v)} />
        <Bar dataKey={y} fill={color} radius={horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0]} isAnimationActive={false}>
          {highlight && data.map((d, i) => <Cell key={i} fill={highlight(d) ? SERIES[1] : color} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Histogram from numpy-style counts + edges. */
export function Histogram({ counts, edges }: { counts: number[]; edges: number[] }) {
  const data = counts.map((c, i) => ({ bin: (edges[i] + edges[i + 1]) / 2, range: `${fmt(edges[i])} – ${fmt(edges[i + 1])}`, count: c }))
  return (
    <ResponsiveContainer>
      <BarChart data={data} margin={{ top: 4, right: 16, bottom: 0, left: 0 }} barCategoryGap={1}>
        {grid}
        <XAxis dataKey="bin" {...axis} tickFormatter={fmt} interval="preserveStartEnd" />
        <YAxis {...axis} width={44} tickFormatter={fmt} />
        <Tooltip {...tip} labelFormatter={(_, p) => p?.[0]?.payload.range} />
        <Bar dataKey="count" fill={SERIES[0]} radius={[3, 3, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Scatter with optional categorical color groups (capped at the palette size; the rest fold into Other). */
export function Points({ x, y, groups, xName = 'x', yName = 'y', diagonal }: { x: number[]; y: number[]; groups?: (string | number | null)[]; xName?: string; yName?: string; diagonal?: boolean }) {
  const keys: string[] = []
  if (groups) {
    const counts = new Map<string, number>()
    groups.forEach((g) => counts.set(String(g), (counts.get(String(g)) ?? 0) + 1))
    keys.push(...[...counts.entries()].sort((a, b) => b[1] - a[1]).map(([k]) => k))
  }
  const top = keys.slice(0, SERIES.length - 1)
  const bucket = (g: unknown) => (top.includes(String(g)) ? String(g) : 'Other')
  const sets = groups ? [...top, ...(keys.length > top.length ? ['Other'] : [])] : ['all']
  const data = sets.map((k) => x.map((xv, i) => ({ x: xv, y: y[i], g: groups ? bucket(groups[i]) : 'all' })).filter((p) => p.g === k))
  const lo = Math.min(...x, ...y), hi = Math.max(...x, ...y)
  return (
    <div className="flex h-full flex-col">
      {groups && <div className="flex flex-wrap gap-3 px-2 pb-2 text-[11px] text-dim">{sets.map((k, i) => <span key={k} className="flex items-center gap-1.5"><i className="inline-block size-2 rounded-full" style={{ background: k === 'Other' ? 'var(--color-faint)' : seriesColor(i) }} />{k}</span>)}</div>}
      <div className="min-h-0 flex-1">
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" />
            <XAxis type="number" dataKey="x" name={xName} {...axis} tickFormatter={fmt} domain={diagonal ? [lo, hi] : ['auto', 'auto']} />
            <YAxis type="number" dataKey="y" name={yName} {...axis} width={52} tickFormatter={fmt} domain={diagonal ? [lo, hi] : ['auto', 'auto']} />
            <ZAxis range={[18, 18]} />
            <Tooltip {...tip} formatter={(v) => fmt(v)} />
            {data.map((d, i) => <Scatter key={sets[i]} name={sets[i]} data={d} fill={sets[i] === 'Other' ? 'var(--color-faint)' : seriesColor(i)} fillOpacity={0.7} isAnimationActive={false} />)}
            {diagonal && <Line data={[{ x: lo, y: lo }, { x: hi, y: hi }]} dataKey="y" stroke="var(--color-line-strong)" dot={false} strokeDasharray="4 4" />}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

/** Matrix heatmap (confusion matrix, correlation). Values are always printed, so color is never the only channel. */
export function Heatmap({ rows, cols, values, diverging = false, rowLabel, colLabel, cellWidth }: { rows: string[]; cols: string[]; values: (number | null)[][]; diverging?: boolean; rowLabel?: string; colLabel?: string; cellWidth?: number }) {
  const flat = values.flat().filter((v): v is number => v != null)
  const max = Math.max(1e-9, ...flat.map(Math.abs))
  const bg = (v: number | null) => {
    if (v == null) return 'transparent'
    const t = Math.abs(v) / max
    const hue = diverging && v < 0 ? 'var(--color-chart-2)' : 'var(--color-chart-1)'
    return `color-mix(in srgb, ${hue} ${Math.round(8 + t * 72)}%, var(--color-panel))`
  }
  const small = cols.length > 12
  return (
    <div className="overflow-auto">
      {colLabel && <p className="mb-1 pl-28 text-[11px] text-faint">{colLabel}</p>}
      <table className="border-separate" style={{ borderSpacing: 2 }}>
        <thead>
          <tr>
            <th className="w-28 min-w-28 max-w-28 text-left text-[11px] font-normal text-faint">{rowLabel}</th>
            {cols.map((c) => <th key={c} className="max-w-16 truncate px-1 text-[11px] font-normal text-dim" style={cellWidth ? { width: cellWidth, minWidth: cellWidth, maxWidth: cellWidth } : undefined} title={c}>{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r}>
              <th className="max-w-28 truncate pr-2 text-left text-[11px] font-normal text-dim" title={r}>{r}</th>
              {values[i].map((v, j) => (
                <td key={j} title={`${r} × ${cols[j]}: ${fmt(v)}`} className="tabular rounded-sm text-center text-[11px]" style={{ background: bg(v), minWidth: cellWidth ?? (small ? 34 : 52), maxWidth: cellWidth, width: cellWidth, height: small ? 26 : 36 }}>
                  {v == null ? '—' : Number.isInteger(v) ? v : v.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
