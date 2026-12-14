// Seaborn-style plots for EDA: distribution, categorical, relational and matrix views.
// Colour follows the group (fixed palette order, extra groups folded into Other by the API);
// every multi-group plot has a legend, and hover shows exact values.
import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, ErrorBar, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { fmt, seriesColor } from './charts'

const axis = { stroke: 'var(--color-chart-track)', tick: { fill: 'var(--color-text-tertiary)', fontSize: 11 }, tickLine: false }
const tip = {
  contentStyle: { background: 'var(--color-background-secondary-default)', border: '1px solid var(--color-chart-cursor)', borderRadius: 10, fontSize: 12 },
  labelStyle: { color: 'var(--color-text-tertiary)' },
  itemStyle: { color: 'var(--color-text-primary)' },
}
const colorOf = (name: string, i: number) => (name === 'Other' ? 'var(--color-faint)' : seriesColor(i))

export function GroupLegend({ names }: { names: string[] }) {
  if (names.length < 2) return null
  return (
    <div className="flex flex-wrap gap-3 px-2 pb-2 text-[11px] text-dim">
      {names.map((n, i) => <span key={n} className="flex items-center gap-1.5"><i className="inline-block size-2 rounded-full" style={{ background: colorOf(n, i) }} />{n}</span>)}
    </div>
  )
}

function Frame({ names, children }: { names: string[]; children: React.ReactNode }) {
  return <div className="flex h-full flex-col"><GroupLegend names={names} /><div className="min-h-0 flex-1">{children}</div></div>
}

/** Several curves on a shared numeric x (KDE, ECDF). */
export function Curves({ series, xName, yName, step = false }: { series: { group: string; x: number[]; y: number[] }[]; xName: string; yName: string; step?: boolean }) {
  const names = series.map((s) => (s.group === 'all' ? yName : s.group))
  return (
    <Frame names={series.length > 1 ? names : []}>
      <ResponsiveContainer>
        <ComposedChart margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--color-chart-track)" vertical={false} />
          <XAxis type="number" dataKey="x" {...axis} tickFormatter={fmt} domain={['dataMin', 'dataMax']} allowDuplicatedCategory={false} name={xName} />
          <YAxis {...axis} width={52} tickFormatter={fmt} />
          <Tooltip {...tip} formatter={(v) => fmt(v)} labelFormatter={(l) => `${xName} ${fmt(l)}`} />
          {series.map((s, i) => (
            <Line key={s.group} data={s.x.map((x, j) => ({ x, y: s.y[j] }))} dataKey="y" name={names[i]} type={step ? 'stepAfter' : 'monotone'}
              stroke={colorOf(s.group, i)} strokeWidth={2} dot={false} isAnimationActive={false} />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  )
}

/** Mean line with a 95% band per group (lineplot). */
export function BandLines({ series, xName, yName }: { series: { group: string; points: { x: number; y: number | null; low: number | null; high: number | null }[] }[]; xName: string; yName: string }) {
  const names = series.map((s) => (s.group === 'all' ? yName : s.group))
  return (
    <Frame names={series.length > 1 ? names : []}>
      <ResponsiveContainer>
        <ComposedChart margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--color-chart-track)" vertical={false} />
          <XAxis type="number" dataKey="x" {...axis} tickFormatter={fmt} domain={['dataMin', 'dataMax']} allowDuplicatedCategory={false} />
          <YAxis {...axis} width={52} tickFormatter={fmt} domain={['auto', 'auto']} />
          <Tooltip {...tip} formatter={(v) => (Array.isArray(v) ? `${fmt(v[0])} – ${fmt(v[1])}` : fmt(v))} labelFormatter={(l) => `${xName} ${fmt(l)}`} />
          {series.map((s, i) => {
            const data = s.points.map((p) => ({ x: p.x, y: p.y, band: [p.low, p.high] }))
            return [
              <Area key={`${s.group}-band`} data={data} dataKey="band" name={`${names[i]} 95% CI`} stroke="none" fill={colorOf(s.group, i)} fillOpacity={0.15} isAnimationActive={false} />,
              <Line key={s.group} data={data} dataKey="y" name={names[i]} stroke={colorOf(s.group, i)} strokeWidth={2} dot={false} isAnimationActive={false} />,
            ]
          })}
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  )
}

/** Points with a least-squares line and its 95% confidence band (regplot). */
export function Regression({ x, y, fit, xName, yName }: { x: number[]; y: number[]; fit: { x: number[]; y: number[]; low: number[]; high: number[] } | null; xName: string; yName: string }) {
  const line = fit?.x.map((gx, i) => ({ x: gx, fit: fit.y[i], band: [fit.low[i], fit.high[i]] })) ?? []
  return (
    <ResponsiveContainer>
      <ComposedChart margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="var(--color-chart-track)" />
        <XAxis type="number" dataKey="x" {...axis} tickFormatter={fmt} domain={['auto', 'auto']} name={xName} />
        <YAxis type="number" {...axis} width={52} tickFormatter={fmt} domain={['auto', 'auto']} name={yName} />
        <ZAxis range={[16, 16]} />
        <Tooltip {...tip} formatter={(v) => (Array.isArray(v) ? `${fmt(v[0])} – ${fmt(v[1])}` : fmt(v))} />
        <Scatter data={x.map((xv, i) => ({ x: xv, y: y[i] }))} dataKey="y" name={yName} fill={seriesColor(0)} fillOpacity={0.45} isAnimationActive={false} />
        {fit && <Area data={line} dataKey="band" name="95% CI" stroke="none" fill={seriesColor(1)} fillOpacity={0.2} isAnimationActive={false} />}
        {fit && <Line data={line} dataKey="fit" name="fit" stroke={seriesColor(1)} strokeWidth={2} dot={false} isAnimationActive={false} />}
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Count or mean-with-CI bars per category, grouped by hue (countplot / barplot). */
export function GroupedBars({ categories, series, stat, yName }: { categories: string[]; series: { group: string; values: (number | null)[]; ci_low: (number | null)[]; ci_high: (number | null)[] }[]; stat: string; yName: string }) {
  const data = categories.map((c, i) => Object.fromEntries([['category', c], ...series.flatMap((s) => {
    const v = s.values[i]
    const err = v != null && s.ci_low[i] != null ? [v - s.ci_low[i]!, s.ci_high[i]! - v] : [0, 0]
    return [[s.group, v], [`${s.group}__err`, err]]
  })]))
  const names = series.map((s) => s.group)
  return (
    <Frame names={series.length > 1 ? names : []}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }} barGap={2} barCategoryGap="20%">
          <CartesianGrid stroke="var(--color-chart-track)" vertical={false} />
          <XAxis dataKey="category" {...axis} interval={0} tickFormatter={(v) => String(v).slice(0, 18)} />
          <YAxis {...axis} width={52} tickFormatter={fmt} />
          <Tooltip {...tip} formatter={(v, n) => [fmt(v), n === 'all' ? (stat === 'count' ? 'rows' : `mean ${yName}`) : n]} />
          {series.map((s, i) => (
            <Bar key={s.group} dataKey={s.group} fill={colorOf(s.group, i)} radius={[4, 4, 0, 0]} isAnimationActive={false}>
              {stat === 'mean' && <ErrorBar dataKey={`${s.group}__err`} width={4} stroke="var(--color-fg)" strokeWidth={1} />}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </Frame>
  )
}

type Box = { group: string; n: number; q1?: number; median?: number; q3?: number }

/** Mirrored density per group with the quartile box inside (violinplot). */
export function Violins({ grid, groups }: { grid: number[]; groups: (Box & { density: number[] })[] }) {
  const lo = grid[0], hi = grid.at(-1)!
  const w = 1000, rowH = 44
  const maxD = Math.max(1e-12, ...groups.flatMap((g) => g.density))
  const sx = (v: number) => ((v - lo) / (hi - lo || 1)) * w
  return (
    <div className="flex h-full flex-col justify-center gap-1 overflow-auto px-2">
      {groups.map((g) => {
        const top = grid.map((x, i) => `${sx(x)},${rowH / 2 - (g.density[i] / maxD) * (rowH / 2 - 2)}`)
        const bottom = grid.map((x, i) => `${sx(x)},${rowH / 2 + (g.density[i] / maxD) * (rowH / 2 - 2)}`).reverse()
        return (
          <div key={g.group} className="flex items-center gap-3" title={`${g.group}: n ${g.n}, median ${fmt(g.median)}, IQR ${fmt(g.q1)}–${fmt(g.q3)}`}>
            <span className="w-24 shrink-0 truncate text-right text-[11px] text-dim">{g.group === 'all' ? '' : g.group}</span>
            <svg viewBox={`0 0 ${w} ${rowH}`} preserveAspectRatio="none" className="h-10 flex-1" aria-label={`Violin for ${g.group}`}>
              <polygon points={[...top, ...bottom].join(' ')} fill="var(--color-chart-1)" fillOpacity={0.35} stroke="var(--color-chart-1)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
              {g.q1 != null && <rect x={sx(g.q1)} width={Math.max(1, sx(g.q3!) - sx(g.q1))} y={rowH / 2 - 4} height={8} fill="var(--color-fg)" fillOpacity={0.75} />}
              {g.median != null && <rect x={sx(g.median) - 3} width={6} y={rowH / 2 - 4} height={8} fill="var(--color-panel)" />}
            </svg>
          </div>
        )
      })}
      <div className="flex justify-between pl-27 text-[10px] text-faint"><span>{fmt(lo)}</span><span>{fmt(hi)}</span></div>
    </div>
  )
}

/** Every sampled value as a jittered dot, one row per group (stripplot). */
export function Strips({ groups }: { groups: { group: string; n: number; values: number[] }[] }) {
  const all = groups.flatMap((g) => g.values)
  if (!all.length) return null
  const lo = Math.min(...all), hi = Math.max(...all)
  const w = 1000
  const sx = (v: number) => 6 + ((v - lo) / (hi - lo || 1)) * (w - 12)
  return (
    <div className="flex h-full flex-col justify-center gap-1 overflow-auto px-2">
      {groups.map((g) => (
        <div key={g.group} className="flex items-center gap-3">
          <span className="w-24 shrink-0 truncate text-right text-[11px] text-dim">{g.group === 'all' ? '' : g.group}</span>
          <svg className="h-7 flex-1" aria-label={`${g.n} values for ${g.group}`}>
            {g.values.map((v, i) => <circle key={i} cx={`${(sx(v) / w) * 100}%`} cy={`${20 + (((i * 7919) % 97) / 97) * 60}%`} r={2.5} fill="var(--color-chart-1)" fillOpacity={0.55}><title>{fmt(v)}</title></circle>)}
          </svg>
        </div>
      ))}
      <div className="flex justify-between pl-27 text-[10px] text-faint"><span>{fmt(lo)}</span><span>{fmt(hi)}</span></div>
    </div>
  )
}

function MiniHist({ counts, vertical = false, className }: { counts: number[]; vertical?: boolean; className?: string }) {
  const max = Math.max(1, ...counts)
  const n = counts.length
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className={className} aria-hidden>
      {counts.map((c, i) => vertical
        ? <rect key={i} x={0} y={(i / n) * 100} width={(c / max) * 100} height={100 / n - 0.6} fill="var(--color-chart-1)" fillOpacity={0.6} />
        : <rect key={i} x={(i / n) * 100} y={100 - (c / max) * 100} width={100 / n - 0.6} height={(c / max) * 100} fill="var(--color-chart-1)" fillOpacity={0.6} />)}
    </svg>
  )
}

function MiniScatter({ x, y, hue, names }: { x: number[]; y: number[]; hue?: string[]; names: string[] }) {
  const [x0, x1] = [Math.min(...x), Math.max(...x)], [y0, y1] = [Math.min(...y), Math.max(...y)]
  return (
    // Percentage coordinates keep dots round however the cell is stretched.
    <svg className="size-full" aria-hidden>
      {x.map((xv, i) => (
        <circle key={i} cx={`${4 + ((xv - x0) / (x1 - x0 || 1)) * 92}%`} cy={`${96 - ((y[i] - y0) / (y1 - y0 || 1)) * 92}%`} r={2}
          fill={hue ? colorOf(hue[i], names.indexOf(hue[i])) : 'var(--color-chart-1)'} fillOpacity={0.6} />
      ))}
    </svg>
  )
}

/** Scatter with marginal histograms (jointplot). */
export function Joint({ x, y, xHist, yHist, color, xName, yName }: { x: number[]; y: number[]; xHist: number[]; yHist: number[]; color?: string[]; xName: string; yName: string }) {
  const names = color ? [...new Set(color)] : []
  return (
    <Frame names={names}>
      <div className="grid h-full grid-cols-[1fr_56px] grid-rows-[56px_1fr] gap-1 px-2">
        <MiniHist counts={xHist} className="size-full" />
        <span />
        <div className="relative rounded border border-line" title={`${yName} against ${xName}`}><MiniScatter x={x} y={y} hue={color} names={names} /></div>
        <MiniHist counts={[...yHist].reverse()} vertical className="size-full" />
      </div>
    </Frame>
  )
}

/** Every pair of columns as a small scatter, with each column's histogram on the diagonal (pairplot). */
export function PairGrid({ columns, values, histograms, hue }: { columns: string[]; values: Record<string, number[]>; histograms: Record<string, { counts: number[] }>; hue?: string[] }) {
  const names = hue ? [...new Set(hue)] : []
  const k = columns.length
  return (
    <Frame names={names}>
      <div className="grid h-full gap-1 px-2" style={{ gridTemplateColumns: `72px repeat(${k}, 1fr)`, gridTemplateRows: `repeat(${k}, 1fr) 18px` }}>
        {columns.map((row) => [
          <span key={`${row}-label`} className="self-center truncate text-right text-[11px] text-dim" title={row}>{row}</span>,
          ...columns.map((col) => (
            <div key={`${row}-${col}`} className="min-h-0 rounded border border-line" title={row === col ? `Distribution of ${row}` : `${row} against ${col}`}>
              {row === col ? <MiniHist counts={histograms[row].counts} className="size-full" /> : <MiniScatter x={values[col]} y={values[row]} hue={hue} names={names} />}
            </div>
          )),
        ])}
        <span />
        {columns.map((c) => <span key={c} className="truncate text-center text-[11px] text-dim" title={c}>{c}</span>)}
      </div>
    </Frame>
  )
}

/** Dendrogram for the clustered heatmap, from linkage merges [a, b, height, size] over leaves in display order. */
export function Dendrogram({ merges, order, cellWidth, offset }: { merges: [number, number, number, number][]; order: number[]; cellWidth: number; offset: number }) {
  const n = order.length
  const maxH = Math.max(1e-9, ...merges.map((m) => m[2]))
  const height = 60
  const pos = new Map<number, { x: number; h: number }>()
  order.forEach((leaf, i) => pos.set(leaf, { x: offset + i * cellWidth + cellWidth / 2, h: 0 }))
  const lines: string[] = []
  merges.forEach(([a, b, h], i) => {
    const pa = pos.get(a)!, pb = pos.get(b)!
    const y = height - (h / maxH) * (height - 4)
    lines.push(`M${pa.x},${height - (pa.h / maxH) * (height - 4)} V${y} H${pb.x} V${height - (pb.h / maxH) * (height - 4)}`)
    pos.set(n + i, { x: (pa.x + pb.x) / 2, h })
  })
  return (
    <svg width={offset + n * cellWidth} height={height} aria-label="Column clustering tree">
      {lines.map((d, i) => <path key={i} d={d} fill="none" stroke="var(--color-line-strong)" strokeWidth={1.5} />)}
    </svg>
  )
}

/** Horizontal box plots on a shared scale. Hover a row for the exact quartiles. */
export function BoxPlot({ groups, limit = 8 }: { limit?: number; groups: { group: string; n: number; q1: number; median: number; q3: number; whisker_low: number; whisker_high: number; outliers: number }[] }) {
  const valid = groups.filter((g) => g.n > 0)
  if (!valid.length) return null
  const lo = Math.min(...valid.map((g) => g.whisker_low)), hi = Math.max(...valid.map((g) => g.whisker_high))
  const pos = (v: number) => `${((v - lo) / (hi - lo || 1)) * 100}%`
  return (
    <div className="flex h-full flex-col justify-center gap-2 px-3">
      {valid.slice(0, limit).map((g) => (
        <div key={g.group} className="flex items-center gap-3" title={`median ${fmt(g.median)}, IQR ${fmt(g.q1)}–${fmt(g.q3)}, ${g.outliers} outliers`}>
          <span className="w-24 truncate text-right text-[11px] text-dim">{g.group}</span>
          <div className="relative h-5 flex-1">
            <div className="absolute top-1/2 h-px bg-line-strong" style={{ left: pos(g.whisker_low), right: `calc(100% - ${pos(g.whisker_high)})` }} />
            <div className="absolute inset-y-0 rounded-sm bg-chart-1/40 ring-1 ring-chart-1" style={{ left: pos(g.q1), width: `calc(${pos(g.q3)} - ${pos(g.q1)})` }} />
            <div className="absolute inset-y-0 w-0.5 bg-fg" style={{ left: pos(g.median) }} />
          </div>
          <span className="tabular w-14 text-[11px] text-faint">{g.outliers ? `${g.outliers} out` : ''}</span>
        </div>
      ))}
      <div className="flex justify-between pl-27 pr-17 text-[10px] text-faint"><span>{fmt(lo)}</span><span>{fmt(hi)}</span></div>
    </div>
  )
}
