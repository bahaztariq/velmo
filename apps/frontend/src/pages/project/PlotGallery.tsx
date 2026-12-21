import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { fmt, Heatmap, Points } from '@/components/charts'
import { BandLines, BoxPlot, Curves, Dendrogram, GroupedBars, Joint, PairGrid, Regression, Strips, Violins } from '@/components/edaPlots'
import { Select } from '@/components/ui/input'
import { ErrorText } from '@/components/ui/misc'
import { api, type ColumnSummary } from '@/lib/api'
import { cn, formatCount } from '@/lib/utils'

type Kind = 'count' | 'bar' | 'line' | 'kde' | 'ecdf' | 'qq' | 'box' | 'violin' | 'strip' | 'regression' | 'joint' | 'pair' | 'cluster' | 'crosstab' | 'missing'
type Need = { x?: 'numeric' | 'category' | 'any'; y?: 'numeric' | 'category' | 'optional'; hue?: boolean; columns?: boolean }

// What each plot asks for. "x" doubles as the main column for one-variable plots.
const PLOTS: { id: Kind; label: string; group: string; need: Need; about: string }[] = [
  { id: 'kde', label: 'Density (KDE)', group: 'Distribution', need: { x: 'numeric', hue: true }, about: 'Smoothed distribution, Gaussian kernel with Silverman bandwidth' },
  { id: 'ecdf', label: 'ECDF', group: 'Distribution', need: { x: 'numeric', hue: true }, about: 'Share of rows at or below each value' },
  { id: 'qq', label: 'Q-Q (normal)', group: 'Distribution', need: { x: 'numeric' }, about: 'Points on the dashed line mean the column is close to normal; a bow means skew, an S means heavy tails' },
  { id: 'box', label: 'Box', group: 'Categorical', need: { x: 'numeric', hue: true }, about: 'Quartiles per group; whiskers reach 1.5 × IQR, points past them count as outliers' },
  { id: 'violin', label: 'Violin', group: 'Categorical', need: { x: 'numeric', hue: true }, about: 'Density per group, with the quartile box inside' },
  { id: 'strip', label: 'Strip', group: 'Categorical', need: { x: 'numeric', hue: true }, about: 'Each value as a dot; up to 150 per group' },
  { id: 'count', label: 'Count', group: 'Categorical', need: { x: 'category', hue: true }, about: 'Rows per category' },
  { id: 'bar', label: 'Bar (mean)', group: 'Categorical', need: { x: 'category', y: 'numeric', hue: true }, about: 'Mean per category; whiskers are 95% confidence intervals' },
  { id: 'line', label: 'Line', group: 'Relational', need: { x: 'numeric', y: 'numeric', hue: true }, about: 'Mean over x with a 95% band; many x values are binned' },
  { id: 'regression', label: 'Regression', group: 'Relational', need: { x: 'numeric', y: 'numeric' }, about: 'Least-squares line with its 95% confidence band' },
  { id: 'joint', label: 'Joint', group: 'Relational', need: { x: 'numeric', y: 'numeric', hue: true }, about: 'Scatter with each column’s distribution on the edges' },
  { id: 'pair', label: 'Pair grid', group: 'Relational', need: { columns: true, hue: true }, about: 'Every pair of up to 5 columns; histograms on the diagonal' },
  { id: 'crosstab', label: 'Crosstab', group: 'Matrix', need: { x: 'category', y: 'category' }, about: 'Rows for every pair of categories, top 15 of each' },
  { id: 'missing', label: 'Missing values', group: 'Matrix', need: {}, about: 'Share missing per column, across 20 equal bands of rows in file order' },
  { id: 'cluster', label: 'Clustered heatmap', group: 'Matrix', need: {}, about: 'Correlation, with related columns grouped by average linkage on 1 − |r|' },
]

export function PlotGallery({ dsId, cols, rowsNote }: { dsId: string; cols: ColumnSummary[]; rowsNote: React.ReactNode }) {
  const numeric = cols.filter((c) => c.kind === 'numeric').map((c) => c.name)
  const categories = cols.filter((c) => c.unique <= 50).map((c) => c.name)
  const [kind, setKind] = useState<Kind>('kde')
  const [xPick, setX] = useState('')
  const [y, setY] = useState('')
  const [hue, setHue] = useState('')
  const [pairCols, setPairCols] = useState<string[]>([])
  const [method, setMethod] = useState('pearson')
  const [norm, setNorm] = useState('none')
  const plot = PLOTS.find((p) => p.id === kind)!
  const xChoices = plot.need.x === 'category' ? categories : numeric
  // Keep the last pick when it fits this plot; otherwise fall back to the first column that does.
  const x = xChoices.includes(xPick) ? xPick : xChoices[0] ?? ''
  const yChoices = plot.need.y === 'category' ? categories.filter((c) => c !== x) : numeric
  const yCol = yChoices.includes(y) ? y : yChoices[0] ?? ''
  useEffect(() => { if (numeric.length && !numeric.includes(y)) setY(numeric[1] ?? numeric[0]) }, [cols.length]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setPairCols(numeric.slice(0, 4)) }, [cols.length]) // eslint-disable-line react-hooks/exhaustive-deps

  const endpoint: Record<Kind, [string, Record<string, any>]> = {
    kde: ['kde', { column: x, by: hue }], ecdf: ['ecdf', { column: x, by: hue }], violin: ['violin', { column: x, by: hue }],
    strip: ['strip', { column: x, by: hue }], count: ['bar', { x, hue }], bar: ['bar', { x, y, hue }],
    line: ['line', { x, y, hue }], regression: ['regression', { x, y }], joint: ['joint', { x, y, hue }],
    pair: ['pair', { columns: pairCols, hue }], cluster: ['cluster-correlation', { method }],
    qq: ['qq', { column: x }], box: ['boxplot', { column: x, by: hue }],
    crosstab: ['crosstab', { x, y: yCol, normalize: norm }], missing: ['missing', {}],
  }
  const [path, params] = endpoint[kind]
  const ready = plot.need.columns ? pairCols.length >= 2 : (!plot.need.x || !!x) && (plot.need.y !== 'category' || !!yCol)
  const q = useQuery({
    queryKey: ['eda', dsId, path, params], enabled: !!dsId && ready,
    queryFn: () => api.edaMulti<any>(dsId, path, params),
  })
  const d = q.data
  const colSelect = (value: string, set: (v: string) => void, options: string[], label: string) => (
    <label className="flex items-center gap-1.5 text-[11px] text-dim">{label}
      <Select value={value} onChange={(e) => set(e.target.value)} className="h-7 w-36">{options.map((c) => <option key={c}>{c}</option>)}</Select>
    </label>
  )
  const groups = [...new Set(PLOTS.map((p) => p.group))]
  const CELL = 54

  return (
    <figure className="rounded-2xl border border-line bg-background-secondary-default">
      <figcaption className="space-y-2 border-b border-line px-4 py-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-[13px] font-medium">Plot gallery</span>
          <span className="text-[11px] text-faint">{rowsNote}</span>
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-2" role="radiogroup" aria-label="Plot type">
          {groups.map((g) => (
            <div key={g} className="flex flex-wrap items-center gap-1">
              <span className="mr-1 text-[11px] text-faint">{g}</span>
              {PLOTS.filter((p) => p.group === g).map((p) => (
                <button type="button" role="radio" aria-checked={kind === p.id} key={p.id} onClick={() => setKind(p.id)}
                  className={cn('h-7 rounded-md px-2.5 text-xs ring-1 ring-inset', kind === p.id ? 'bg-accent/20 text-fg ring-accent/60' : 'text-dim ring-line hover:text-fg')}>{p.label}</button>
              ))}
            </div>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {plot.need.x && colSelect(x, setX, xChoices, plot.need.y ? 'x' : 'Column')}
          {plot.need.y && colSelect(yCol, setY, yChoices, 'y')}
          {plot.need.hue && (
            <label className="flex items-center gap-1.5 text-[11px] text-dim">{['violin', 'strip', 'box'].includes(kind) ? 'Split by' : 'Colour by'}
              <Select value={hue} onChange={(e) => setHue(e.target.value)} className="h-7 w-36"><option value="">Nothing</option>{categories.map((c) => <option key={c}>{c}</option>)}</Select>
            </label>
          )}
          {plot.need.columns && (
            <div className="flex flex-wrap gap-1">
              {numeric.map((c) => {
                const on = pairCols.includes(c)
                return <button type="button" key={c} disabled={!on && pairCols.length >= 5} onClick={() => setPairCols(on ? pairCols.filter((p) => p !== c) : [...pairCols, c])}
                  className={cn('h-6 rounded px-2 text-[11px] ring-1 ring-inset disabled:opacity-40', on ? 'bg-accent/20 text-fg ring-accent/60' : 'text-dim ring-line hover:text-fg')}>{c}</button>
              })}
            </div>
          )}
          {kind === 'crosstab' && (
            <Select value={norm} onChange={(e) => setNorm(e.target.value)} className="h-7 w-36" aria-label="Show as"><option value="none">Row counts</option><option value="row">Share of each x</option><option value="all">Share of all rows</option></Select>
          )}
          {kind === 'cluster' && (
            <Select value={method} onChange={(e) => setMethod(e.target.value)} className="h-7 w-28"><option value="pearson">Pearson</option><option value="spearman">Spearman</option></Select>
          )}
          <span className="text-[11px] text-faint">{plot.about}</span>
        </div>
      </figcaption>
      <div className="px-2 py-3" style={{ height: kind === 'pair' ? 520 : ['cluster', 'crosstab', 'missing'].includes(kind) ? 'auto' : 340 }}>
        <ErrorText error={q.error} />
        {!ready && <p className="p-4 text-xs text-faint">{plot.need.columns ? 'Pick at least two numeric columns.' : 'This dataset has no column of the right type for this plot.'}</p>}
        {d && kind === 'kde' && <Curves series={d.series.map((s: any) => ({ group: s.group, x: d.grid, y: s.density }))} xName={x} yName="density" />}
        {d && kind === 'ecdf' && <Curves step series={d.series} xName={x} yName="share of rows" />}
        {d && kind === 'violin' && <Violins grid={d.grid} groups={d.groups} />}
        {d && kind === 'strip' && <Strips groups={d.groups} />}
        {d && (kind === 'count' || kind === 'bar') && <GroupedBars categories={d.categories} series={d.series} stat={d.stat} yName={y} />}
        {d && kind === 'line' && <BandLines series={d.series} xName={x} yName={y} />}
        {d && kind === 'regression' && (
          <div className="flex h-full flex-col">
            {d.fit && <p className="px-2 pb-2 text-[11px] text-dim">{y} ≈ {fmt(d.fit.slope)} × {x} {d.fit.intercept < 0 ? '−' : '+'} {fmt(Math.abs(d.fit.intercept))} · r² {fmt(d.fit.r2)} · n {formatCount(d.fit.n)}</p>}
            <div className="min-h-0 flex-1"><Regression x={d.x} y={d.y} fit={d.fit} xName={x} yName={y} /></div>
          </div>
        )}
        {d && kind === 'joint' && <Joint x={d.x} y={d.y} xHist={d.x_hist.counts ?? []} yHist={d.y_hist.counts ?? []} color={d.color} xName={x} yName={y} />}
        {d && kind === 'pair' && <PairGrid columns={d.columns} values={d.values} histograms={d.histograms} hue={d.hue} />}
        {d && kind === 'qq' && <Points x={d.theoretical} y={d.sample} xName="normal quantile" yName={`${x} (standardized)`} diagonal />}
        {d && kind === 'box' && <BoxPlot groups={d.groups} limit={15} />}
        {d && kind === 'crosstab' && (
          <div className="space-y-2 px-2">
            <Heatmap rows={d.rows} cols={d.cols} rowLabel={x} colLabel={yCol} values={norm === 'none' ? d.matrix : d.matrix.map((r: number[]) => r.map((v) => Math.round(v * 100)))} />
            <p className="text-[11px] text-faint">{norm === 'none' ? 'Rows in each pair.' : 'Percent.'}{d.other_rows + d.other_cols > 0 && ` Rarer categories left out: ${formatCount(d.other_rows)} of ${x}, ${formatCount(d.other_cols)} of ${yCol}.`}</p>
          </div>
        )}
        {d && kind === 'missing' && (d.columns.length ? (
          <div className="space-y-2 px-2">
            <Heatmap rows={d.columns.map((c: string, i: number) => `${c} · ${Math.round(d.missing[i] * 100)}%`)} cols={d.bands.map((b: number[]) => formatCount(b[0] + 1))}
              colLabel={`Bands of ${formatCount(d.bands[0][1] - d.bands[0][0])} rows in file order, by first row. Cells show percent missing.`} values={d.matrix.map((r: number[]) => r.map((v) => Math.round(v * 100)))} cellWidth={44} />
            {d.complete_columns > 0 && <p className="text-[11px] text-faint">{formatCount(d.complete_columns)} other columns have no missing values.</p>}
          </div>
        ) : <p className="p-4 text-xs text-faint">No missing values in these rows.</p>)}
        {d && kind === 'cluster' && (d.matrix?.length ? (
          <div className="overflow-auto">
            <Dendrogram merges={d.merges} order={d.order} cellWidth={CELL + 2} offset={116} />
            <Heatmap rows={d.columns} cols={d.columns} values={d.matrix} diverging cellWidth={CELL} />
          </div>
        ) : <p className="p-4 text-xs text-faint">Needs complete rows in at least two numeric columns.</p>)}
      </div>
    </figure>
  )
}
