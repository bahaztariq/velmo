import type { Profile } from '@/lib/api'

// Tableau-style composition bar: how a dataset's columns split by type.
export const TYPE_COLOR: Record<string, string> = {
  integer: 'var(--color-sky)',
  float: 'var(--color-accent)',
  string: 'var(--color-rose)',
  boolean: 'var(--color-sun)',
  datetime: 'var(--color-tangerine)',
}

export const TYPE_GLYPH: Record<string, string> = { integer: '#', float: '#.#', string: 'Abc', boolean: 'T/F', datetime: 'Date' }

export function TypeBar({ profile }: { profile: Profile }) {
  const cols = profile.columns ?? []
  if (!cols.length) return null
  const counts = cols.reduce<Record<string, number>>((acc, c) => ({ ...acc, [c.type]: (acc[c.type] ?? 0) + 1 }), {})
  return (
    <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-line" title={Object.entries(counts).map(([t, n]) => `${n} ${t}`).join(', ')}>
      {Object.entries(counts).map(([t, n]) => (
        <div key={t} style={{ width: `${(100 * n) / cols.length}%`, background: TYPE_COLOR[t] ?? 'var(--color-faint)' }} />
      ))}
    </div>
  )
}
