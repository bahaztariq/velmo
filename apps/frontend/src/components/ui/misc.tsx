import type { ReactNode } from 'react'
import { Meter as BoardMeter } from '@/components/base/meter/meter'
import { cn } from '@/lib/utils'

export function Badge({ children, className, color }: { children: ReactNode; className?: string; color?: string }) {
  return (
    <span
      className={cn('inline-flex h-5 items-center gap-1 rounded px-1.5 text-[11px] font-medium text-dim ring-1 ring-inset ring-line', className)}
      style={color ? { color, boxShadow: `inset 0 0 0 1px color-mix(in srgb, ${color} 35%, transparent)` } : undefined}
    >
      {children}
    </span>
  )
}

export function Panel({ title, action, children, className }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn('rounded-2xl border border-line bg-panel', className)}>
      {title && (
        <header className="flex h-11 items-center justify-between gap-3 border-b border-line px-4">
          <h2 className="text-[14px] font-semibold">{title}</h2>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
      {icon && <div className="mb-3 text-faint [&_svg]:size-6">{icon}</div>}
      <p className="font-medium">{title}</p>
      {children && <div className="mt-1 max-w-sm text-xs text-dim">{children}</div>}
    </div>
  )
}

export function ErrorText({ error }: { error: unknown }) {
  if (!error) return null
  return <p className="text-xs text-bad">{error instanceof Error ? error.message : String(error)}</p>
}

const TONE: Record<string, 'accent' | 'success' | 'warning' | 'error'> = {
  'var(--color-ok)': 'success', 'var(--color-sun)': 'warning', 'var(--color-bad)': 'error',
}

/** BoardUI Meter. Our call sites pass a 0-100 value and an optional brand colour. */
export function Meter({ value, color = 'var(--color-accent)', label }: { value: number; color?: string; label?: string }) {
  return <BoardMeter aria-label={label ?? 'Progress'} value={Math.min(100, Math.max(0, value))} size="sm" tone={TONE[color] ?? 'accent'} />
}
