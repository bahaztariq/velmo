import { RiCheckLine, RiErrorWarningLine } from '@remixicon/react'
import type { ReactNode } from 'react'
import { Link, useNavigate } from 'react-router'
import { fmt } from '@/components/charts'
import { headline, StatusPill } from '@/components/RunStatus'
import { Button } from '@/components/ui/button'
import type { Project } from '@/lib/api'
import { plural, type Progress, type StepStatus } from './progress'
import { cx } from '@/utils/cx'

function Marker({ state, n, selected }: { state: StepStatus['state']; n: number; selected: boolean }) {
  const base = 'grid size-[22px] shrink-0 place-items-center rounded-full text-caption-2-semibold tabular'
  if (state === 'done') return <span className={cx(base, 'bg-accent text-white')}><RiCheckLine className="size-3.5" aria-hidden /></span>
  if (state === 'warn') return <span className={cx(base, 'bg-bad/10 text-bad')}><RiErrorWarningLine className="size-3.5" aria-hidden /></span>
  if (state === 'active') {
    return (
      <span className={cx(base, 'relative border-2 border-accent text-accent')}>
        <span className="absolute inset-[-4px] rounded-full border-2 border-accent/30 motion-safe:animate-ping" aria-hidden />
        {n}
      </span>
    )
  }
  return <span className={cx(base, selected ? 'border-2 border-accent text-accent' : 'border border-line-strong text-caption-2-medium text-dim')}>{n}</span>
}

/** One pipeline step in the project's tab strip. */
export function StepTab({ n, label, status, selected, last }: { n: number; label: string; status: StepStatus; selected: boolean; last?: boolean }) {
  return (
    <span className="flex items-center gap-2.5 py-1 text-left">
      <Marker state={status.state} n={n} selected={selected} />
      <span className="flex flex-col leading-tight">
        <span className={selected ? 'text-body-2-semibold text-accent' : 'text-body-2-medium text-fg'}>{label}</span>
        <span className={cx('hidden text-caption-1-regular lg:block', status.state === 'warn' ? 'text-bad' : 'text-faint')}>{status.detail}</span>
      </span>
      {!last && <span className={cx('ms-1 hidden h-px w-5 2xl:block', status.state === 'done' ? 'bg-accent/50' : 'bg-line-strong')} aria-hidden />}
    </span>
  )
}

type Next = { title: string; body: ReactNode; go: string; cta: string; alt?: { go: string; label: string } }

/** The single most useful thing to do next in this project. */
function nextStep(project: Project, p: Progress): Next {
  const tune = project.category === 'llm_finetuning'
  const train = tune ? 'finetune' : 'model'
  if (!p.datasets.length) {
    return { title: 'Add your data', body: 'Upload a file or import one from Hugging Face or Kaggle. Every other step works from it.', go: 'data', cta: 'Add a dataset' }
  }
  if (p.active.length) {
    return { title: p.active.length === 1 ? 'A run is training' : `${p.active.length} runs are training`, body: 'Follow progress and live metrics while it runs. You will get a notification when it finishes.', go: 'training', cta: 'Watch progress' }
  }
  if (p.completed.length) {
    const best = p.best[0]
    const h = best ? headline(best) : null
    const bestText = best ? `${best.name}${h ? ` (${h[0]} ${fmt(h[1])})` : ''}` : ''
    if (p.live.length) {
      return {
        title: p.live.length === 1 ? 'Your model is live' : `${p.live.length} endpoints are live`,
        body: `Watch requests and drift on the Deploy step, or start another run to beat ${bestText}.`,
        go: 'deploy', cta: 'See endpoints', alt: { go: train, label: 'Start another run' },
      }
    }
    return {
      title: 'Deploy your best model',
      body: `Best so far: ${bestText}. Compare runs in Evaluate, then turn one into a REST endpoint with its own API key.`,
      go: 'deploy', cta: 'Deploy a model', alt: { go: 'evaluation', label: 'Compare runs' },
    }
  }
  if (p.failed.length) {
    return {
      title: 'The last run failed',
      body: p.latestFailed?.error ? <span className="line-clamp-2 font-mono text-xs">{p.latestFailed.error}</span> : 'Open the run to see its log, then adjust the setup and try again.',
      go: 'training', cta: 'See what went wrong', alt: { go: train, label: 'Change the setup' },
    }
  }
  if (tune) {
    return { title: 'Fine-tune a base model', body: 'Pick a downloaded base model and a method, then start the run.', go: 'finetune', cta: 'Open fine-tuning' }
  }
  if (!p.prepSteps) {
    return {
      title: 'Explore and prepare the data',
      body: project.category === 'computer_vision'
        ? 'Look through classes and image sizes for imbalance before you train. Preparing is optional.'
        : `Check ${plural(p.rows || p.datasets.length, p.rows ? 'row' : 'dataset')} for missing values, id columns and leakage before you train. Preparing is optional.`,
      go: 'eda', cta: 'Explore the data', alt: { go: 'model', label: 'Skip to model' },
    }
  }
  return { title: 'Choose a model and train it', body: `Your ${plural(p.prepSteps, 'preparation step')} will run before the model, fitted on training rows only.`, go: 'model', cta: 'Choose a model' }
}

export function NextStepCard({ project, progress }: { project: Project; progress: Progress }) {
  const nav = useNavigate()
  if (!progress.ready) return <div className="h-[118px] animate-pulse rounded-2xl border border-line bg-panel" aria-hidden />
  const n = nextStep(project, progress)
  const to = (tab: string) => `/projects/${project.id}/${tab}`
  return (
    <section aria-labelledby="next-step" className="flex flex-col gap-4 rounded-2xl border border-line bg-panel px-5 py-5 sm:flex-row sm:items-center sm:gap-6">
      <div className="min-w-0 flex-1">
        <p className="text-caption-1-regular text-dim">Next step</p>
        <h2 id="next-step" className="mt-1 font-display text-title-3-semibold">{n.title}</h2>
        <div className="mt-1.5 max-w-[62ch] text-body-2-regular text-dim">{n.body}</div>
      </div>
      <div className="flex shrink-0 gap-2">
        {n.alt && <Link to={to(n.alt.go)} className="inline-flex h-9 items-center rounded-lg border border-line px-3.5 text-body-2-medium hover:bg-hover outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">{n.alt.label}</Link>}
        <Button type="button" variant="primary" onClick={() => nav(to(n.go))}>{n.cta}</Button>
      </div>
    </section>
  )
}

/** Best score, the latest runs and endpoint status, once the project has runs. */
export function ResultsPanel({ project, progress }: { project: Project; progress: Progress }) {
  if (!progress.ready || !progress.runs.length) return null
  const best = progress.best[0]
  const h = best ? headline(best) : null
  const recent = [...progress.runs].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 3)
  const to = (tab: string) => `/projects/${project.id}/${tab}`
  return (
    <section aria-labelledby="results" className="rounded-2xl border border-line bg-panel">
      <header className="flex h-11 items-center justify-between border-b border-line px-4">
        <h2 id="results" className="text-[14px] font-semibold">Results</h2>
        <Link to={to('experiments')} className="text-[12px] text-accent hover:underline">Compare all runs</Link>
      </header>
      <div className="grid gap-4 p-4 sm:grid-cols-[minmax(0,220px)_1fr]">
        <div className="min-w-0">
          <p className="text-caption-1-regular text-dim">Best run</p>
          {best ? (
            <>
              <p className="tabular mt-1 font-display text-[28px] font-semibold leading-9">{h ? fmt(h[1]) : 'Done'}</p>
              <p className="truncate text-[12px] text-dim">{h ? `${h[0]}, ` : ''}<Link to={`/experiments/${best.id}`} className="hover:text-fg hover:underline">{best.name}</Link></p>
              <p className="mt-3 text-[12px]">
                {progress.live.length
                  ? <Link to={to('deploy')} className="inline-flex items-center gap-1.5 text-ok hover:underline"><span className="size-1.5 rounded-full bg-ok" aria-hidden />{plural(progress.live.length, 'endpoint')} live</Link>
                  : <Link to={to('deploy')} className="font-medium text-accent hover:underline">Deploy this model</Link>}
              </p>
            </>
          ) : <p className="mt-1 text-[13px] text-dim">No finished runs yet.</p>}
        </div>
        <ul className="min-w-0 divide-y divide-line sm:border-s sm:border-line sm:ps-4">
          {recent.map((e) => {
            const m = headline(e)
            return (
              <li key={e.id} className="flex items-center gap-3 py-2 first:pt-0 last:pb-0">
                <Link to={`/experiments/${e.id}`} className="min-w-0 flex-1 truncate text-[13px] hover:underline">{e.name}</Link>
                <span className="tabular w-24 text-right text-[12px] text-dim">{m ? `${m[0].split(' ').at(-1)} ${fmt(m[1])}` : '—'}</span>
                <StatusPill status={e.status} />
              </li>
            )
          })}
        </ul>
      </div>
    </section>
  )
}
