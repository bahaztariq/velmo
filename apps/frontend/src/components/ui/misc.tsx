import type { ReactNode } from 'react'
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
    <section className={cn('rounded-lg border border-line bg-panel', className)}>
      {title && (
        <header className="flex h-10 items-center justify-between border-b border-line px-4">
          <h2 className="text-[13px] font-medium">{title}</h2>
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

export function Meter({ value, color = 'var(--color-accent)' }: { value: number; color?: string }) {
  return (
    <div className="h-1 w-full overflow-hidden rounded-full bg-line" role="meter" aria-valuenow={value} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.min(100, Math.max(0, value))}%`, background: color }} />
    </div>
  )
}
