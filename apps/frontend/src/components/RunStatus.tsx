import { AlertCircle, CheckCircle2, CircleDashed, CircleSlash, Loader2, PauseCircle } from 'lucide-react'
import type { Experiment, RunStatus } from '@/lib/api'
import { cn } from '@/lib/utils'

const META: Record<RunStatus, { label: string; cls: string; icon: React.ReactNode }> = {
  pending: { label: 'Pending', cls: 'text-dim', icon: <CircleDashed /> },
  queued: { label: 'Queued', cls: 'text-dim', icon: <CircleDashed /> },
  preparing: { label: 'Preparing', cls: 'text-sky', icon: <Loader2 className="animate-spin" /> },
  running: { label: 'Running', cls: 'text-sky', icon: <Loader2 className="animate-spin" /> },
  paused: { label: 'Paused', cls: 'text-sun', icon: <PauseCircle /> },
  completed: { label: 'Completed', cls: 'text-ok', icon: <CheckCircle2 /> },
  failed: { label: 'Failed', cls: 'text-bad', icon: <AlertCircle /> },
  cancelled: { label: 'Cancelled', cls: 'text-faint', icon: <CircleSlash /> },
}

export function StatusPill({ status }: { status: RunStatus }) {
  const m = META[status]
  return <span className={cn('inline-flex items-center gap-1 text-[12px] [&_svg]:size-3.5', m.cls)}>{m.icon}{m.label}</span>
}

export function duration(e: Experiment): string {
  if (!e.started_at) return '—'
  const s = ((e.finished_at ? new Date(e.finished_at) : new Date()).getTime() - new Date(e.started_at).getTime()) / 1000
  if (s < 60) return `${s.toFixed(1)}s`
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`
  return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`
}

/** The headline metric for a run, by task. */
export function headline(e: Experiment): [string, number] | null {
  const m = e.metrics ?? {}
  const keys = e.task === 'classification' ? ['test_f1', 'val_f1', 'test_accuracy', 'train_f1']
    : e.task === 'regression' ? ['test_r2', 'val_r2', 'train_r2']
      : e.task === 'clustering' ? ['silhouette', 'n_clusters']
        : e.task === 'anomaly_detection' ? ['anomaly_rate'] : ['explained_variance_total', 'n_components']
  const k = keys.find((x) => m[x] != null)
  return k ? [k.replace(/^(test|val|train)_/, '$1 ').replace(/_/g, ' '), m[k]] : null
}
