import { useQuery } from '@tanstack/react-query'
import { BarChart3 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ChartFrame, fmt, Heatmap, Histogram, Bars, Points } from '@/components/charts'
import { DatasetSelect, useTabularDatasets } from '@/components/DatasetSelect'
import { Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type ColumnSummary, type Project } from '@/lib/api'
import { cn, formatCount } from '@/lib/utils'
import { DataQuality, TextColumn, TimeSeries, VersionDrift } from './EdaExtras'
import { PlotGallery } from './PlotGallery'

function SampleNote({ meta }: { meta?: { rows_used: number; sampled: boolean; total_rows: number | null } }) {
  if (!meta) return null
  return meta.sampled
    ? <>Random sample of {formatCount(meta.rows_used)} of {formatCount(meta.total_rows)} rows</>
    : <>All {formatCount(meta.rows_used)} rows</>
}

export function EdaTab({ project }: { project: Project }) {
  const datasets = useTabularDatasets(project.id)
  const [dsId, setDsId] = useState('')
  useEffect(() => { if (!dsId && datasets.data?.length) setDsId(datasets.data[0].id) }, [datasets.data, dsId])
  const current = datasets.data?.find((d) => d.id === dsId)
  const summary = useQuery({ queryKey: ['eda', dsId, 'summary'], queryFn: () => api.eda<{ columns: ColumnSummary[] }>(dsId, 'summary'), enabled: !!dsId })
  const cols = summary.data?.columns ?? []
  const numeric = cols.filter((c) => c.kind === 'numeric')
  const [col, setCol] = useState('')
  const [x, setX] = useState('')
  const [y, setY] = useState('')
  const [color, setColor] = useState('')
  const [method, setMethod] = useState<'pearson' | 'spearman'>('pearson')
  useEffect(() => {
    if (!cols.length) return
    // Start on a column worth charting: skip id-like text columns where nearly every value is unique.
    const rows = summary.data?.rows_used ?? 0
    const idLike = (c: ColumnSummary) => c.kind === 'categorical' && rows > 0 && c.unique >= rows * 0.95
    setCol((cols.find((c) => !idLike(c)) ?? cols[0]).name)
    setX(numeric[0]?.name ?? '')
    setY(numeric[1]?.name ?? numeric[0]?.name ?? '')
    setColor('')
  }, [summary.data]) // eslint-disable-line react-hooks/exhaustive-deps
  const selected = cols.find((c) => c.name === col)
  const hist = useQuery({ queryKey: ['eda', dsId, 'hist', col], queryFn: () => api.eda<{ kind: string; counts?: number[]; edges?: number[]; values?: { value: string; count: number }[]; other?: number }>(dsId, 'histogram', { column: col, bins: 40 }), enabled: !!col })
  const box = useQuery({ queryKey: ['eda', dsId, 'box', col, color], queryFn: () => api.eda<{ groups: any[] }>(dsId, 'boxplot', { column: col, by: color }), enabled: selected?.kind === 'numeric' })
  const corr = useQuery({ queryKey: ['eda', dsId, 'corr', method], queryFn: () => api.eda<{ columns: string[]; matrix: (number | null)[][] }>(dsId, 'correlation', { method }), enabled: !!dsId })
  const sc = useQuery({ queryKey: ['eda', dsId, 'scatter', x, y, color], queryFn: () => api.eda<{ x: number[]; y: number[]; color?: string[]; points: number; available: number }>(dsId, 'scatter', { x, y, color }), enabled: !!x && !!y })
  const outl = useQuery({ queryKey: ['eda', dsId, 'outliers'], queryFn: () => api.eda<{ columns: { column: string; outliers: number; pct: number }[] }>(dsId, 'outliers'), enabled: !!dsId })

  if (datasets.isSuccess && !datasets.data?.length) return <Panel><Empty icon={<BarChart3 />} title="No tabular datasets yet">Add a CSV, Parquet, JSON or Excel file in the Data tab to explore it.</Empty></Panel>
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <DatasetSelect datasets={datasets.data ?? []} value={dsId} onChange={setDsId} />
        <span className="text-xs text-faint"><SampleNote meta={summary.data} /></span>
      </div>
      <ErrorText error={summary.error} />

      {cols.length > 0 && (
        <Panel title="Columns">
          <div className="max-h-80 overflow-auto">
            <table className="w-full text-left text-[12px]">
              <thead className="sticky top-0 bg-panel text-[11px] text-dim">
                <tr>{['Column', 'Type', 'Missing', 'Unique', 'Mean', 'Std', 'Min', 'Median', 'Max', 'Skew'].map((h, i) => <th key={h} className={cn('px-3 py-2 font-medium', i > 1 && 'text-right')}>{h}</th>)}</tr>
              </thead>
              <tbody className="divide-y divide-line">
                {cols.map((c) => (
                  <tr key={c.name} onClick={() => setCol(c.name)} className={cn('cursor-pointer hover:bg-hover/40', c.name === col && 'bg-hover/60')}>
                    <td className="px-3 py-1.5 font-medium">{c.name}</td>
                    <td className="px-3 py-1.5 text-dim">{c.kind === 'numeric' ? c.type : 'category'}</td>
                    <td className={cn('tabular px-3 py-1.5 text-right', c.missing ? 'text-sun' : 'text-faint')}>{c.missing ? `${(c.missing_pct * 100).toFixed(1)}%` : '0'}</td>
                    <td className="tabular px-3 py-1.5 text-right text-dim">{formatCount(c.unique)}</td>
                    {(['mean', 'std', 'min', 'median', 'max', 'skew'] as const).map((k) => <td key={k} className="tabular px-3 py-1.5 text-right text-dim">{c.kind === 'numeric' ? fmt(c[k]) : '—'}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {cols.length > 0 && <DataQuality key={dsId} dsId={dsId} cols={cols} />}

      {selected && (
        <div className="grid gap-4 lg:grid-cols-2">
          <ChartFrame title={selected.kind === 'numeric' ? `Distribution of ${col}` : `Most common values of ${col}`} note={<SampleNote meta={hist.data} />}>
            {hist.data?.kind === 'numeric' && hist.data.counts ? <Histogram counts={hist.data.counts} edges={hist.data.edges!} />
              : hist.data?.values ? <Bars data={hist.data.values.slice(0, 15)} x="value" y="count" horizontal /> : null}
          </ChartFrame>
          {selected.kind === 'numeric' ? (
            <ChartFrame title={`Spread of ${col}${color ? ` by ${color}` : ''}`} note="Box: quartiles. Whiskers: 1.5 × IQR">
              <BoxPlot groups={box.data?.groups ?? []} />
            </ChartFrame>
          ) : (
            <ChartFrame title={`Class balance of ${col}`} note={hist.data?.other ? `${formatCount(hist.data.other)} rows in other values` : undefined}>
              <Bars data={(hist.data?.values ?? []).slice(0, 15).map((v) => ({ ...v, share: v.count / (summary.data?.rows_used || 1) * 100 }))} x="value" y="share" />
            </ChartFrame>
          )}
        </div>
      )}

      {numeric.length >= 2 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <ChartFrame height={340} title={`${y} against ${x}`} note={sc.data ? `${formatCount(sc.data.points)} of ${formatCount(sc.data.available)} points` : undefined}
            legend={<div className="flex flex-wrap gap-2">
              <Select value={x} onChange={(e) => setX(e.target.value)} className="h-7 w-36">{numeric.map((c) => <option key={c.name}>{c.name}</option>)}</Select>
              <Select value={y} onChange={(e) => setY(e.target.value)} className="h-7 w-36">{numeric.map((c) => <option key={c.name}>{c.name}</option>)}</Select>
              <Select value={color} onChange={(e) => setColor(e.target.value)} className="h-7 w-36"><option value="">No grouping</option>{cols.filter((c) => c.unique <= 30).map((c) => <option key={c.name}>{c.name}</option>)}</Select>
            </div>}>
            {sc.data && <Points x={sc.data.x} y={sc.data.y} groups={sc.data.color} xName={x} yName={y} />}
          </ChartFrame>
          <figure className="rounded-lg border border-line bg-panel">
            <figcaption className="flex items-center justify-between border-b border-line px-4 py-2">
              <span className="text-[13px] font-medium">Correlation between numeric columns</span>
              <Select value={method} onChange={(e) => setMethod(e.target.value as 'pearson')} className="h-7 w-28"><option value="pearson">Pearson</option><option value="spearman">Spearman</option></Select>
            </figcaption>
            <div className="p-3">{corr.data?.matrix.length ? <Heatmap rows={corr.data.columns} cols={corr.data.columns} values={corr.data.matrix} diverging /> : <p className="text-xs text-faint">Needs complete rows in at least two numeric columns.</p>}</div>
          </figure>
        </div>
      )}

      {cols.length > 0 && <PlotGallery dsId={dsId} cols={cols} rowsNote={<SampleNote meta={summary.data} />} />}

      {cols.length > 0 && <TimeSeries key={`ts-${dsId}`} dsId={dsId} cols={cols} />}
      {cols.length > 0 && <TextColumn key={`tx-${dsId}`} dsId={dsId} cols={cols} />}
      {current && <VersionDrift key={`dr-${dsId}`} dataset={current} />}

      {outl.data && outl.data.columns.some((c) => c.outliers > 0) && (
        <ChartFrame title="Values outside 1.5 × IQR, per column" note={<SampleNote meta={outl.data} />} height={Math.min(320, 40 + outl.data.columns.length * 26)}>
          <Bars data={outl.data.columns.filter((c) => c.outliers > 0).slice(0, 12)} x="column" y="outliers" horizontal />
        </ChartFrame>
      )}
    </div>
  )
}

function BoxPlot({ groups }: { groups: { group: string; n: number; q1: number; median: number; q3: number; whisker_low: number; whisker_high: number; outliers: number }[] }) {
  const valid = groups.filter((g) => g.n > 0)
  if (!valid.length) return null
  const lo = Math.min(...valid.map((g) => g.whisker_low)), hi = Math.max(...valid.map((g) => g.whisker_high))
  const pos = (v: number) => `${((v - lo) / (hi - lo || 1)) * 100}%`
  return (
    <div className="flex h-full flex-col justify-center gap-2 px-3">
      {valid.slice(0, 8).map((g) => (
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
