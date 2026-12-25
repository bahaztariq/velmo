import { Bars, ChartFrame, fmt, Legend, LineSeries } from '@/components/charts'

type Explanations = {
  method: 'tree' | 'permutation'; rows: number; units: string; output: string | null; multiclass: boolean
  global: { feature: string; mean_abs_shap: number }[]
  beeswarm: { feature: string; shap: number[]; value: number[] }[]
}

const UNITS: Record<string, string> = { target: 'in target units', 'log-odds': 'in log-odds', probability: 'in probability' }

/** Model explanations, calibration and threshold charts from a classic run's results. */
export function InsightCharts({ r }: { r: Record<string, any> }) {
  const e: Explanations | undefined = r.explanations
  const pdp: { feature: string; x: number[]; lines: Record<string, number[]> }[] = r.partial_dependence ?? []
  const cal = r.calibration
  const thr = r.threshold
  if (!e && !pdp.length && !cal && !thr) return null
  const about = e && `${e.rows} evaluation rows, ${e.method === 'tree' ? 'exact tree SHAP' : 'permutation SHAP'}, ${UNITS[e.units] ?? e.units}${e.output ? `, for class ${e.output}` : ''}`
  return (
    <div className="space-y-4">
      <h3 className="pt-2 text-[13px] font-medium">How the model decides</h3>
      <div className="grid gap-4 lg:grid-cols-2">
        {e && (
          <ChartFrame title="Mean impact on the prediction (SHAP)" note={about} height={Math.min(420, 40 + e.global.length * 24)}>
            <Bars data={e.global.map((g) => ({ feature: g.feature, impact: g.mean_abs_shap }))} x="feature" y="impact" horizontal />
          </ChartFrame>
        )}
        {e && e.beeswarm.length > 0 && <Beeswarm e={e} />}
        {pdp.map((p) => (
          <ChartFrame key={p.feature} title={`Partial dependence on ${p.feature}`} note="Average prediction as this feature changes. The axis shows the value after preprocessing."
            legend={Object.keys(p.lines).length > 1 ? <Legend items={Object.keys(p.lines)} /> : undefined}>
            <LineSeries series={Object.fromEntries(Object.entries(p.lines).map(([k, ys]) => [k, p.x.map((x, i) => [x, ys[i]] as [number, number])]))} xLabel={p.feature} />
          </ChartFrame>
        ))}
        {cal?.mean_predicted && (
          <ChartFrame title="Calibration on the evaluation rows" legend={<Legend items={['model', 'perfectly calibrated']} />}
            note={[`Brier ${fmt(cal.brier)}`, cal.method && cal.method !== 'none' ? `${cal.method} calibration` : null,
              cal.brier_validation_before != null ? `validation Brier ${fmt(cal.brier_validation_before)} before, ${fmt(cal.brier_validation_after)} after` : null].filter(Boolean).join('. ')}>
            <LineSeries xLabel="mean predicted probability" series={{
              model: cal.mean_predicted.map((x: number, i: number) => [x, cal.fraction_positive[i]]),
              'perfectly calibrated': [[0, 0], [1, 1]],
            }} />
          </ChartFrame>
        )}
        {thr?.curve && (
          <ChartFrame title="Precision and recall by threshold" legend={<Legend items={['precision', 'recall', 'f1']} />}
            note={`Chosen ${fmt(thr.best)} for best ${thr.metric.replace(/_/g, ' ')} (${fmt(thr.best_score)} against ${fmt(thr.score_at_0_5)} at 0.5), on ${thr.chosen_on}`}>
            <LineSeries xLabel="threshold" series={Object.fromEntries(['precision', 'recall', 'f1'].map((k) => [k, thr.curve.threshold.map((t: number, i: number) => [t, thr.curve[k][i]])]))} />
          </ChartFrame>
        )}
      </div>
    </div>
  )
}

/** One row of dots per feature: position is the SHAP value, shade is the feature's own value. */
function Beeswarm({ e }: { e: Explanations }) {
  const rows = e.beeswarm
  const all = rows.flatMap((r) => r.shap)
  const lim = Math.max(1e-9, ...all.map(Math.abs))
  const W = 560, L = 130, R = 12, H = 26
  const x = (v: number) => L + ((v + lim) / (2 * lim)) * (W - L - R)
  const height = rows.length * H + 28
  return (
    <figure className="rounded-2xl border border-line bg-panel">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-4 py-2.5">
        <span className="text-[13px] font-medium">Impact by row (SHAP)</span>
        <span className="flex items-center gap-1.5 text-[11px] text-faint">feature value low
          <span className="h-2 w-16 rounded-full" style={{ background: 'linear-gradient(90deg, color-mix(in oklab, var(--color-chart-1) 15%, var(--color-chart-track)), var(--color-chart-1))' }} />high
        </span>
      </figcaption>
      <div className="p-4">
        <svg viewBox={`0 0 ${W} ${height}`} className="w-full" role="img" aria-label="SHAP value per row for the top features">
          <line x1={x(0)} x2={x(0)} y1={0} y2={rows.length * H} stroke="var(--color-chart-track)" />
          {rows.map((r, j) => (
            <g key={r.feature} transform={`translate(0 ${j * H})`}>
              <text x={L - 8} y={H / 2 + 4} textAnchor="end" fontSize={11} fill="var(--color-text-secondary)">{r.feature.length > 18 ? `${r.feature.slice(0, 17)}…` : r.feature}</text>
              {r.shap.map((s, i) => (
                <circle key={i} cx={x(s)} cy={H / 2 + (((i * 7919) % 17) - 8) * 0.9} r={2.6}
                  fill={`color-mix(in oklab, var(--color-chart-1) ${Math.round(15 + r.value[i] * 85)}%, var(--color-chart-track))`}>
                  <title>{`${r.feature}: SHAP ${fmt(s)}`}</title>
                </circle>
              ))}
            </g>
          ))}
          {[-lim, 0, lim].map((t) => (
            <text key={t} x={x(t)} y={rows.length * H + 18} textAnchor="middle" fontSize={11} fill="var(--color-text-tertiary)">{fmt(t)}</text>
          ))}
        </svg>
        <p className="mt-1 text-[11px] text-faint">Right of the line pushes the prediction up{e.output ? ` toward ${e.output}` : ''}. Values {UNITS[e.units] ?? e.units}.</p>
      </div>
    </figure>
  )
}
