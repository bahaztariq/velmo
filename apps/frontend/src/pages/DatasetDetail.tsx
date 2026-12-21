import { flowOf } from '@/lib/workflows'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight, Download, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { SourceTag } from '@/components/HubPicker'
import { TYPE_COLOR, TYPE_GLYPH } from '@/components/TypeBar'
import { Button } from '@/components/ui/button'
import { Dialog } from '@/components/ui/dialog'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { ImageOverview } from '@/components/ImageOverview'
import { api, type Dataset, type DatasetVersion } from '@/lib/api'
import { cn, formatBytes, formatCount } from '@/lib/utils'

const PAGE = 50

// Tableau-style field shelf: one row per column with type glyph and missing-value bar.
function Fields({ version }: { version: DatasetVersion }) {
  const p = version.profile
  if (p.columns) {
    return (
      <ul className="divide-y divide-line">
        {p.columns.map((c) => (
          <li key={c.name} className="px-3 py-2">
            <div className="flex items-center gap-2">
              <span className="w-8 shrink-0 text-center text-[10px] font-semibold" style={{ color: TYPE_COLOR[c.type] ?? 'var(--color-dim)' }}>{TYPE_GLYPH[c.type] ?? '?'}</span>
              <span className="min-w-0 flex-1 truncate text-[13px]" title={c.name}>{c.name}</span>
              <span className={cn('tabular text-[11px]', c.missing ? 'text-sun' : 'text-faint')}>{c.missing ? `${c.missing_pct}% empty` : 'complete'}</span>
            </div>
            <div className="ml-10 mt-1 h-1 overflow-hidden rounded-full bg-line">
              <div className="h-full" style={{ width: `${100 - c.missing_pct}%`, background: TYPE_COLOR[c.type] ?? 'var(--color-dim)', opacity: 0.7 }} />
            </div>
          </li>
        ))}
      </ul>
    )
  }
  if (p.classes) {
    const max = Math.max(...Object.values(p.classes))
    return (
      <ul className="space-y-2 p-3">
        {Object.entries(p.classes).map(([cls, n]) => (
          <li key={cls}>
            <div className="flex justify-between text-[13px]"><span className="truncate">{cls}</span><span className="tabular text-dim">{formatCount(n)}</span></div>
            <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-line"><div className="h-full rounded-full bg-sky" style={{ width: `${(100 * n) / max}%` }} /></div>
          </li>
        ))}
      </ul>
    )
  }
  return (
    <dl className="divide-y divide-line text-[13px]">
      {[['Lines', p.lines], ['Words', p.whitespace_tokens], ['Shortest line', p.min_chars], ['Median line', p.median_chars], ['Average line', p.mean_chars], ['Longest line', p.max_chars]].map(([k, v]) => (
        <div key={String(k)} className="flex justify-between px-3 py-2"><dt className="text-dim">{k}</dt><dd className="tabular">{v == null ? '—' : `${formatCount(Number(v))}${String(k).includes('line') && k !== 'Lines' ? ' chars' : ''}`}</dd></div>
      ))}
    </dl>
  )
}

function Grid({ dataset, version }: { dataset: Dataset; version: DatasetVersion }) {
  const [offset, setOffset] = useState(0)
  const q = useQuery({
    queryKey: ['preview', dataset.id, version.version, offset],
    queryFn: () => api.preview(dataset.id, version.version, offset, PAGE),
    placeholderData: keepPreviousData,
  })
  const data = q.data
  const total = data?.total ?? null
  const isImages = dataset.format === 'images'
  return (
    <Panel
      title="Preview"
      className="min-w-0"
      action={
        <div className="flex items-center gap-2 text-xs text-dim">
          <span className="tabular">{data?.rows.length ? `${formatCount(offset + 1)}–${formatCount(offset + data.rows.length)}` : '0'}{total != null && ` of ${formatCount(total)}`}</span>
          <Button size="icon" variant="ghost" aria-label="Previous rows" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}><ChevronLeft /></Button>
          <Button size="icon" variant="ghost" aria-label="Next rows" disabled={!data || data.rows.length < PAGE || (total != null && offset + PAGE >= total)} onClick={() => setOffset(offset + PAGE)}><ChevronRight /></Button>
        </div>
      }
    >
      <ErrorText error={q.error} />
      {isImages && data ? (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(112px,1fr))] gap-2 p-3">
          {data.rows.map((r) => (
            <figure key={String(r[0])} className="overflow-hidden rounded-md border border-line bg-canvas">
              <img src={api.imageUrl(dataset.id, String(r[0]))} alt={String(r[0])} loading="lazy" className="aspect-square w-full object-cover" />
              <figcaption className="truncate px-1.5 py-1 text-[11px] text-dim">{String(r[1])}</figcaption>
            </figure>
          ))}
        </div>
      ) : (
        <div className="max-h-[calc(100vh-260px)] overflow-auto">
          <table className="tabular w-full text-left text-[12px]">
            <thead className="sticky top-0 bg-raised">
              <tr>
                <th className="w-12 border-b border-line px-3 py-1.5 text-right font-normal text-faint">#</th>
                {data?.columns.map((c) => <th key={c} className="whitespace-nowrap border-b border-l border-line px-3 py-1.5 font-medium">{c}</th>)}
              </tr>
            </thead>
            <tbody>
              {data?.rows.map((row, i) => (
                <tr key={offset + i} className="hover:bg-hover/40">
                  <td className="border-b border-line px-3 py-1 text-right text-faint">{offset + i + 1}</td>
                  {row.map((cell, j) => (
                    <td key={j} className={cn('max-w-[320px] truncate whitespace-nowrap border-b border-l border-line px-3 py-1', cell == null && 'text-faint italic')} title={cell == null ? undefined : String(cell)}>
                      {cell == null ? 'empty' : String(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}

export function DatasetDetailPage() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const qc = useQueryClient()
  const ds = useQuery({ queryKey: ['dataset', id], queryFn: () => api.dataset(id) })
  const project = useQuery({ queryKey: ['project', ds.data?.project_id], queryFn: () => api.project(ds.data!.project_id), enabled: !!ds.data })
  const [vNum, setVNum] = useState<number | null>(null)
  const [confirm, setConfirm] = useState(false)
  const remove = useMutation({
    mutationFn: () => api.deleteDataset(id),
    onSuccess: () => { qc.invalidateQueries(); nav(`/projects/${ds.data?.project_id}/data`) },
  })
  if (ds.isError) return <div className="p-8"><Empty title="Dataset not found">It may have been deleted, or you don't have access.</Empty></div>
  const d = ds.data
  if (!d) return null
  const flow = d.format === 'images' ? 'neural' : d.format === 'text' ? 'finetune'
    : project.data ? flowOf(project.data, localStorage.getItem('flow:' + d.project_id)) : 'classic'
  const v = d.versions.find((x) => x.version === vNum) ?? d.versions.at(-1)!
  return (
    <>
      <PageHeader
        crumbs={<Link to={`/projects/${d.project_id}/data`} className="hover:text-fg">Back to project</Link>}
        title={<span className="flex items-center gap-3">{d.name}{v.profile.source && <SourceTag source={v.profile.source.type as 'huggingface' | 'kaggle'} />}</span>}
        actions={
          <>
            {d.versions.length > 1 && (
              <select aria-label="Version" value={v.version} onChange={(e) => setVNum(Number(e.target.value))} className="h-8 rounded-md border border-line bg-raised px-2 text-[13px]">
                {d.versions.map((x) => <option key={x.version} value={x.version}>Version {x.version}</option>)}
              </select>
            )}
            {project.data && v === d.versions.at(-1) && <>
              {v.profile.columns && <Button onClick={() => nav(`/projects/${d.project_id}/eda?flow=classic&dataset=${id}`)}>Explore</Button>}
              <Button variant="primary" onClick={() => nav(`/projects/${d.project_id}/${flow === 'finetune' ? 'base' : 'model'}?flow=${flow}&dataset=${id}`)}>{flow === 'finetune' ? 'Fine-tune' : 'Build model'}</Button>
            </>}
            <a href={api.downloadUrl(d.id, v.version)}><Button><Download />Download</Button></a>
            <Button variant="danger" size="icon" aria-label="Delete dataset" onClick={() => setConfirm(true)}><Trash2 /></Button>
          </>
        }
      >
        <div className="tabular flex flex-wrap gap-x-6 gap-y-1 pb-4 text-xs text-dim">
          <span>{d.format.toUpperCase()}</span>
          <span>{formatCount(v.row_count)} {d.format === 'images' ? 'images' : d.format === 'text' ? 'lines' : 'rows'}</span>
          {v.profile.columns && <span>{v.profile.columns.length} columns</span>}
          {v.profile.missing_cells != null && <span>{formatCount(v.profile.missing_cells)} empty cells</span>}
          <span>{formatBytes(v.size_bytes)}</span>
          <span title={v.sha256}>v{v.version} · {v.original_filename}</span>
          {v.profile.source && (['kaggle', 'huggingface', 'url'].includes(v.profile.source.type)
            ? <a className="hover:text-fg" href={v.profile.source.type === 'kaggle' ? `https://www.kaggle.com/datasets/${v.profile.source.ref}` : v.profile.source.type === 'url' ? v.profile.source.ref : `https://huggingface.co/datasets/${v.profile.source.ref}`} target="_blank" rel="noreferrer">{v.profile.source.ref}</a>
            : <span>{v.profile.source.ref}</span>)}
        </div>
      </PageHeader>
      <div className="grid gap-6 px-8 py-6 lg:grid-cols-[280px_1fr]">
        <Panel title={v.profile.columns ? 'Fields' : v.profile.classes ? 'Classes' : 'Text stats'} className="self-start">
          <Fields version={v} />
        </Panel>
        {d.format === 'images' ? <ImageOverview key={v.version} datasetId={d.id} version={v.version} /> : <Grid key={v.version} dataset={d} version={v} />}
      </div>
      <Dialog open={confirm} onOpenChange={setConfirm} title={`Delete ${d.name}?`} description="All versions and their files are removed from this server. This can't be undone.">
        <ErrorText error={remove.error} />
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
          <Button variant="danger" onClick={() => remove.mutate()} disabled={remove.isPending}>Delete dataset</Button>
        </div>
      </Dialog>
    </>
  )
}
