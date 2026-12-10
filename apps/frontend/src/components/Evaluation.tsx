import { Bars, ChartFrame, fmt, Heatmap, Histogram, Legend, LineSeries, Points } from '@/components/charts'
import type { Experiment } from '@/lib/api'

const pretty = (k: string) => k.replace(/_/g, ' ')

export function MetricGrid({ metrics }: { metrics: Record<string, number> }) {
  const groups: Record<string, [string, number][]> = {}
  Object.entries(metrics).forEach(([k, v]) => {
    const m = k.match(/^(train|val|test|cv)_(.+)$/)
    const g = m ? { train: 'Training', val: 'Validation', test: 'Test', cv: 'Cross-validation' }[m[1]]! : 'Run'
    ;(groups[g] ??= []).push([m ? m[2] : k, v])
  })
  const order = ['Test', 'Validation', 'Training', 'Cross-validation', 'Run']
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      {order.filter((g) => groups[g]).map((g) => (
        <section key={g} className="rounded-lg border border-line bg-panel">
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
  const curves = deep ? {} : Object.fromEntries(Object.entries(series ?? {}).filter(([k]) => !k.startsWith('cv_') && k !== 'search_score'))
  const loss = pick(['train_loss', 'val_loss'])
  const acc = pick(['train_accuracy', 'val_accuracy'])
  return (
    <div className="space-y-4">
      <MetricGrid metrics={exp.metrics} />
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
          <figure className="rounded-lg border border-line bg-panel">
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
