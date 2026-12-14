import { Bars, ChartFrame, fmt, Heatmap, Histogram, Legend, LineSeries, Points } from '@/components/charts'
import { ForecastCharts } from '@/components/ForecastView'
import { InsightCharts } from '@/components/Insights'
import type { Experiment } from '@/lib/api'

const pretty = (k: string) => k.replace(/_/g, ' ')

export function MetricGrid({ metrics }: { metrics: Record<string, number> }) {
  const groups: Record<string, [string, number][]> = {}
  Object.entries(metrics).forEach(([k, v]) => {
    const m = k.match(/^(train|val|test|cv|baseline)_(.+)$/)
    const g = m ? { train: 'Training', val: 'Validation', test: 'Test', cv: 'Cross-validation', baseline: 'Seasonal naive baseline' }[m[1]]! : 'Run'
    ;(groups[g] ??= []).push([m ? m[2] : k, v])
  })
  const order = ['Test', 'Seasonal naive baseline', 'Validation', 'Training', 'Cross-validation', 'Run']
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {order.filter((g) => groups[g]).map((g) => (
        <section key={g} className="rounded-2xl border border-line bg-panel">
          <h3 className="border-b border-line px-4 py-2 text-[12px] font-medium text-dim">{g}</h3>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 p-4">
            {groups[g].map(([k, v]) => (
              <div key={k}><dt className="text-[11px] text-faint">{pretty(k)}</dt><dd className="tabular text-[15px] font-medium">{fmt(v)}</dd></div>
            ))}
          </dl>
        </section>
      ))}
    </div>
  )
}

export function EvaluationView({ exp, series }: { exp: Experiment; series?: Record<string, [number, number][]> }) {
  const r = exp.results ?? {}
  const pick = (names: string[]) => Object.fromEntries(names.filter((n) => series?.[n]?.length).map((n) => [n.replace(/_/g, ' '), series![n]]))
  const deep = !!series?.train_loss
  const curves = deep ? {} : Object.fromEntries(Object.entries(series ?? {}).filter(([k]) => !k.startsWith('cv_') && k !== 'search_score' && k !== 'automl_score'))
  const loss = pick(['train_loss', 'val_loss'])
  const acc = pick(['train_accuracy', 'val_accuracy'])
  return (
    <div className="space-y-4">
      <MetricGrid metrics={exp.metrics} />
      <ForecastCharts exp={exp} />
      {r.per_target && Object.keys(r.per_target).length > 0 && (
        <section className="rounded-2xl border border-line bg-panel">
          <h3 className="border-b border-line px-4 py-2 text-[12px] font-medium text-dim">Each target, test split ({r.multi_output?.strategy})</h3>
          <table className="w-full text-[12px]">
            <thead className="text-left text-faint"><tr>{['Target', 'R²', 'MAE', 'RMSE'].map((h) => <th key={h} className="px-4 py-2 font-medium">{h}</th>)}</tr></thead>
            <tbody className="divide-y divide-line">
              {Object.entries(r.per_target).map(([t, v]: [string, any]) => (
                <tr key={t}><td className="px-4 py-2">{t}</td><td className="tabular px-4 py-2">{fmt(v.r2)}</td><td className="tabular px-4 py-2">{fmt(v.mae)}</td><td className="tabular px-4 py-2">{fmt(v.rmse)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {r.automl && <AutoMLBoard a={r.automl} />}
      <div className="grid gap-4 lg:grid-cols-2">
        {Object.keys(curves).length > 0 && (
          <ChartFrame title="Training curves" note="Per boosting iteration">
            <LineSeries series={curves} xLabel="iteration" />
          </ChartFrame>
        )}
        {deep && (
          <ChartFrame title="Loss per epoch" legend={<Legend items={Object.keys(loss)} />}>
            <LineSeries series={loss} xLabel="epoch" />
          </ChartFrame>
        )}
        {deep && Object.keys(acc).length > 0 && (
          <ChartFrame title="Accuracy per epoch" legend={<Legend items={Object.keys(acc)} />}>
            <LineSeries series={acc} xLabel="epoch" />
          </ChartFrame>
        )}
        {deep && series?.batch_loss && (
          <ChartFrame title="Loss per batch" note="Sampled about 20 times per epoch">
            <LineSeries series={{ 'batch loss': series.batch_loss }} xLabel="batch" />
          </ChartFrame>
        )}
        {deep && series?.lr && (
          <ChartFrame title="Learning rate per epoch">
            <LineSeries series={{ 'learning rate': series.lr }} xLabel="epoch" />
          </ChartFrame>
        )}
        {series?.search_score && (
          <ChartFrame title="Search score per trial" note={r.search ? `Best ${fmt(r.search.best_score)} (${r.search.metric})` : undefined}>
            <LineSeries series={{ score: series.search_score }} xLabel="trial" />
          </ChartFrame>
        )}
        {r.confusion_matrix && (
          <figure className="rounded-2xl border border-line bg-panel">
            <figcaption className="border-b border-line px-4 py-2.5 text-[13px] font-medium">Confusion matrix, test split</figcaption>
            <div className="p-4"><Heatmap rows={r.confusion_matrix.labels} cols={r.confusion_matrix.labels} values={r.confusion_matrix.matrix} rowLabel="Actual" colLabel="Predicted" /></div>
          </figure>
        )}
        {r.roc_curve && (
          <ChartFrame title="ROC curve, test split" note={exp.metrics.test_roc_auc != null ? `AUC ${fmt(exp.metrics.test_roc_auc)}` : undefined}>
            <LineSeries series={{ 'true positive rate': r.roc_curve.fpr.map((x: number, i: number) => [x, r.roc_curve.tpr[i]]) }} xLabel="false positive rate" />
          </ChartFrame>
        )}
        {r.pr_curve && (
          <ChartFrame title="Precision against recall, test split" note={exp.metrics.test_average_precision != null ? `AP ${fmt(exp.metrics.test_average_precision)}` : undefined}>
            <LineSeries series={{ precision: r.pr_curve.recall.map((x: number, i: number) => [x, r.pr_curve.precision[i]]).sort((a: number[], b: number[]) => a[0] - b[0]) }} xLabel="recall" />
          </ChartFrame>
        )}
        {r.per_class && (
          <ChartFrame title="F1 by class, test split">
            <Bars data={Object.entries(r.per_class).map(([k, v]: [string, any]) => ({ class: k, f1: v.f1 }))} x="class" y="f1" horizontal />
          </ChartFrame>
        )}
        {r.pred_vs_actual && (
          <ChartFrame title="Predicted against actual, test split" height={300} note="Dashed line is a perfect prediction">
            <Points x={r.pred_vs_actual.actual} y={r.pred_vs_actual.predicted} xName="actual" yName="predicted" diagonal />
          </ChartFrame>
        )}
        {r.pred_vs_actual_multi && Object.entries(r.pred_vs_actual_multi).map(([t, v]: [string, any]) => (
          <ChartFrame key={t} title={`${t}: predicted against actual`} height={260} note="Dashed line is a perfect prediction">
            <Points x={v.actual} y={v.predicted} xName="actual" yName="predicted" diagonal />
          </ChartFrame>
        ))}
        {r.residuals && (
          <ChartFrame title="Residuals, test split" note="actual minus predicted">
            <Histogram {...hist(r.residuals)} />
          </ChartFrame>
        )}
        {r.projection && (
          <ChartFrame title={exp.task === 'dimensionality_reduction' ? 'Embedding, first two components' : 'Rows projected to 2D with PCA'} height={320}
            note={r.projection.x.length >= 1000 ? 'Sample of 1,000 rows' : undefined}>
            <Points x={r.projection.x} y={r.projection.y} groups={r.projection.label?.map((l: number) => (exp.task === 'anomaly_detection' ? (l === -1 ? 'anomaly' : 'normal') : l === -1 ? 'noise' : `cluster ${l}`))} />
          </ChartFrame>
        )}
        {r.cluster_sizes && (
          <ChartFrame title="Rows per cluster">
            <Bars data={Object.entries(r.cluster_sizes).map(([k, v]) => ({ cluster: k === '-1' ? 'noise' : k, rows: v }))} x="cluster" y="rows" />
          </ChartFrame>
        )}
        {r.explained_variance && (
          <ChartFrame title="Explained variance by component">
            <Bars data={r.explained_variance.map((v: number, i: number) => ({ component: `PC${i + 1}`, share: v }))} x="component" y="share" />
          </ChartFrame>
        )}
        {r.score_histogram && (
          <ChartFrame title="Anomaly scores" note="Lower is more anomalous">
            <Histogram counts={r.score_histogram.counts} edges={r.score_histogram.edges} />
          </ChartFrame>
        )}
        {r.feature_importance && (
          <ChartFrame title="Feature importance" height={Math.min(420, 40 + Math.min(15, r.feature_importance.length) * 24)} note="From the fitted model, after preprocessing">
            <Bars data={r.feature_importance.slice(0, 15)} x="feature" y="importance" horizontal />
          </ChartFrame>
        )}
      </div>
      <InsightCharts r={r} />
    </div>
  )
}

function hist(values: number[], bins = 30) {
  const lo = Math.min(...values), hi = Math.max(...values)
  const w = (hi - lo) / bins || 1
  const counts = new Array(bins).fill(0)
  values.forEach((v) => counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++)
  return { counts, edges: Array.from({ length: bins + 1 }, (_, i) => lo + i * w) }
}

function AutoMLBoard({ a }: { a: Record<string, any> }) {
  const ok = (a.leaderboard as any[]).filter((b) => b.status === 'ok')
  const top = Math.max(...ok.map((b) => Math.abs(b.mean)))
  return (
    <div className="rounded-2xl border border-line bg-panel">
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-4 py-3">
        <p className="text-[13px] font-medium">AutoML leaderboard <span className="font-normal text-dim">· winner {a.best_label}</span></p>
        <p className="text-[11px] text-faint">{a.metric}, {a.folds}-fold cross-validation on the training split. The test split scored only the winner.</p>
      </div>
      <table className="w-full text-[12px]">
        <thead className="text-left text-faint"><tr className="border-b border-line">{['#', 'Algorithm', 'Mean', 'Std', '', 'Time'].map((h, i) => <th key={i} className="px-4 py-2 font-medium">{h}</th>)}</tr></thead>
        <tbody className="divide-y divide-line">
          {(a.leaderboard as any[]).map((b) => (
            <tr key={b.algorithm} className={b.rank === 1 ? 'font-medium' : ''}>
              <td className="tabular px-4 py-2">{b.rank ?? '—'}</td>
              <td className="px-4 py-2">{b.label}</td>
              <td className="tabular px-4 py-2">{b.status === 'ok' ? fmt(b.mean) : <span className="text-faint">{b.status}</span>}</td>
              <td className="tabular px-4 py-2 text-dim">{b.status === 'ok' ? `± ${fmt(b.std)}` : ''}</td>
              <td className="w-1/3 px-4 py-2">{b.status === 'ok' ? <div className="h-1.5 rounded-full bg-accent" style={{ width: `${(Math.abs(b.mean) / (top || 1)) * 100}%`, opacity: b.rank === 1 ? 1 : 0.45 }} /> : <span className="text-[11px] text-faint">{b.reason}</span>}</td>
              <td className="tabular px-4 py-2 text-dim">{b.seconds != null ? `${b.seconds}s` : ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {a.preprocessing_reasons?.length > 0 && (
        <div className="border-t border-line px-4 py-3 text-[12px]">
          <p className="mb-1 text-dim">Recommended preprocessing</p>
          <ul className="list-disc space-y-0.5 pl-5">{a.preprocessing_reasons.map((w: string) => <li key={w}>{w}</li>)}</ul>
        </div>
      )}
    </div>
  )
}
