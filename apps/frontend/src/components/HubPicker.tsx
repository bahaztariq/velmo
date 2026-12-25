import { useQuery } from '@tanstack/react-query'
import { Command } from 'cmdk'
import { ChevronsUpDown, Download, Heart, Link2, Lock } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, type HubItem } from '@/lib/api'
import { cn, formatBytes, formatCount } from '@/lib/utils'

type Source = 'all' | 'huggingface' | 'kaggle'
const SOURCES: { id: Source; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'huggingface', label: 'Hugging Face' },
  { id: 'kaggle', label: 'Kaggle' },
]

const SOURCE_TAGS: Record<string, { label: string; color: string }> = {
  huggingface: { label: 'HF', color: 'var(--color-sun)' },
  kaggle: { label: 'Kaggle', color: 'var(--color-sky)' },
  url: { label: 'Link', color: 'var(--color-chart-3)' },
  sql: { label: 'SQL', color: 'var(--color-chart-4)' },
  pipeline: { label: 'Cleaned', color: 'var(--color-ok)' },
  s3: { label: 'S3', color: 'var(--color-chart-5)' },
}

export function SourceTag({ source }: { source: string }) {
  const t = SOURCE_TAGS[source] ?? { label: source, color: 'var(--color-dim)' }
  return (
    <span
      className="inline-flex h-4 shrink-0 items-center rounded px-1 text-[10px] font-semibold"
      style={{ background: `color-mix(in srgb, ${t.color} 16%, transparent)`, color: t.color }}
    >
      {t.label}
    </span>
  )
}

function useDebounced<T>(value: T, ms = 300) {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

const LINK = /(huggingface\.co\/datasets\/|huggingface\.co\/|kaggle\.com\/datasets\/|kaggle\.com\/models\/)([\w.-]+\/[\w.-]+)/

function fromLink(text: string, kind: 'datasets' | 'models'): HubItem | null {
  const m = text.match(LINK)
  if (!m) return null
  const source = m[1].startsWith('kaggle') ? 'kaggle' : 'huggingface'
  return { source, id: m[2], title: m[2], url: text, downloads: null, likes: null, task: null, size_bytes: null, gated: false, curated: false, ...(kind ? {} : {}) }
}

/** Searchable select over Hugging Face and Kaggle, no keys needed for public content. */
export function HubPicker({ kind, value, onChange, placeholder }: {
  kind: 'datasets' | 'models'; value: HubItem | null; onChange: (item: HubItem) => void; placeholder: string
}) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  // A plain dropdown, not a portaled popover: inside a dialog, a popover that takes focus fights the
  // dialog's focus trap and closes the moment it opens.
  useEffect(() => {
    if (!open) return
    const away = (e: PointerEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    document.addEventListener('pointerdown', away, true)
    return () => document.removeEventListener('pointerdown', away, true)
  }, [open])
  const [q, setQ] = useState('')
  const [source, setSource] = useState<Source>('all')
  const dq = useDebounced(q)
  const search = useQuery({
    queryKey: ['hub', kind, dq, source],
    queryFn: () => (kind === 'datasets' ? api.hubDatasets(dq, source) : api.hubModels(dq, source)),
    enabled: open,
    staleTime: 60_000,
  })
  const linked = fromLink(q, kind)
  const results = search.data?.results ?? []

  const pick = (item: HubItem) => {
    onChange(item)
    setOpen(false)
  }

  return (
    <div ref={box} className="relative" onKeyDown={(e) => { if (e.key === 'Escape' && open) { e.stopPropagation(); setOpen(false) } }}>
      <button type="button" aria-haspopup="listbox" aria-expanded={open} data-state={open ? 'open' : 'closed'} onClick={() => setOpen((o) => !o)} className="flex h-9 w-full items-center gap-2 rounded-md border border-line bg-canvas px-2.5 text-left text-[13px] hover:border-line-strong data-[state=open]:border-accent">
        {value ? (
          <>
            <SourceTag source={value.source} />
            <span className="min-w-0 flex-1 truncate">{value.id}</span>
          </>
        ) : (
          <span className="flex-1 text-faint">{placeholder}</span>
        )}
        <ChevronsUpDown className="size-3.5 text-faint" />
      </button>
        {open && (
        // preventDefault: the picker usually sits in a <label>, which would re-click the trigger, and its
        // tab buttons sit in a <form>, which they would submit.
        <div onClick={(e) => e.preventDefault()} className="mt-1 w-full overflow-hidden rounded-lg border border-line bg-raised shadow-2xl shadow-black/50">
          <Command shouldFilter={false} loop>
            <div className="flex items-center gap-1 border-b border-line px-2 pt-2" role="tablist">
              {SOURCES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  role="tab"
                  aria-selected={source === s.id}
                  onClick={() => setSource(s.id)}
                  className={cn('-mb-px border-b-2 px-2 pb-2 text-xs', source === s.id ? 'border-accent text-fg' : 'border-transparent text-dim hover:text-fg')}
                >
                  {s.label}
                </button>
              ))}
            </div>
            <Command.Input
              autoFocus
              value={q}
              onValueChange={setQ}
              placeholder={kind === 'datasets' ? 'Search datasets or paste a link' : 'Search models or paste a link'}
              className="h-10 w-full border-b border-line bg-transparent px-3 text-[13px] placeholder:text-faint focus:outline-none"
            />
            <Command.List className="max-h-[340px] overflow-y-auto p-1">
              {search.isFetching && !results.length && <Command.Loading><p className="px-3 py-6 text-center text-xs text-dim">Searching…</p></Command.Loading>}
              {linked && (
                <Command.Item value={`link:${linked.id}`} onSelect={() => pick(linked)} className="flex cursor-default items-center gap-2 rounded-md px-2 py-2 text-[13px] data-[selected=true]:bg-hover">
                  <Link2 className="size-3.5 text-dim" />
                  <span className="flex-1 truncate">Use <span className="font-medium">{linked.id}</span></span>
                  <SourceTag source={linked.source} />
                </Command.Item>
              )}
              {search.isError && (
                <p className="px-3 py-6 text-center text-xs text-bad">Search failed: {(search.error as Error).message}</p>
              )}
              {!search.isFetching && !search.isError && !results.length && !linked && (
                <p className="px-3 py-6 text-center text-xs text-dim">No matches. Try another word, or paste a Hugging Face or Kaggle link.</p>
              )}
              {results.map((r) => (
                <Command.Item
                  key={`${r.source}:${r.id}`}
                  value={`${r.source}:${r.id}`}
                  onSelect={() => pick(r)}
                  className="flex cursor-default items-center gap-2.5 rounded-md px-2 py-1.5 data-[selected=true]:bg-hover"
                >
                  <SourceTag source={r.source} />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-[13px]">{r.id}</span>
                    {(r.task || r.title !== r.id) && <span className="block truncate text-[11px] text-faint">{r.title !== r.id ? r.title : r.task}</span>}
                  </span>
                  {r.gated && <Lock className="size-3 text-sun" aria-label="Gated: needs a token or accepted terms" />}
                  <span className="tabular flex shrink-0 items-center gap-2 text-[11px] text-faint">
                    {r.downloads != null && <span className="flex items-center gap-0.5"><Download className="size-3" />{formatCount(r.downloads)}</span>}
                    {r.likes != null && <span className="flex items-center gap-0.5"><Heart className="size-3" />{formatCount(r.likes)}</span>}
                    {r.size_bytes != null && <span>{formatBytes(r.size_bytes)}</span>}
                  </span>
                </Command.Item>
              ))}
            </Command.List>
            {(search.data?.kaggle_note || search.data?.huggingface === 'error') && (
              <div className="border-t border-line px-3 py-2 text-[11px] leading-snug text-faint">
                {search.data?.huggingface === 'error' && <p className="text-bad">Hugging Face didn't respond. Check the server's internet access.</p>}
                {search.data?.kaggle_note && source !== 'huggingface' && <p>{search.data.kaggle_note}</p>}
              </div>
            )}
          </Command>
        </div>
        )}
    </div>
  )
}
