import { useQuery } from '@tanstack/react-query'
import { ErrorText, Panel } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { formatBytes, formatCount } from '@/lib/utils'

type Stat = { min: number; median: number; max: number; mean: number } | null
type Overview = { classes: Record<string, number>; samples: Record<string, string[]>; measured: number; unreadable: number; total: number
  width: Stat; height: Stat; aspect: Stat; common_sizes: { size: string; count: number }[]; modes: Record<string, number>
  file_bytes: { median: number; max: number } | null; same_size: boolean }

const src = (id: string, version: number, name: string) => `/api/datasets/${id}/images/file?version=${version}&name=${encodeURIComponent(name)}`

/** Sample images per class and image size statistics for a .zip image dataset. */
export function ImageOverview({ datasetId, version }: { datasetId: string; version: number }) {
  const q = useQuery({ queryKey: ['images', datasetId, version], queryFn: () => api.imageOverview<Overview>(datasetId, version) })
  const d = q.data
  return (
    <div className="min-w-0 space-y-6">
      <ErrorText error={q.error} />
      {d && (
        <Panel title="Image sizes">
          <div className="grid gap-4 p-4 text-[13px] sm:grid-cols-4">
            <Stat label="Width (px)" s={d.width} />
            <Stat label="Height (px)" s={d.height} />
            <div><p className="text-xs text-faint">Colour modes</p><p>{Object.entries(d.modes).map(([m, n]) => `${m} ${formatCount(n)}`).join(', ') || '—'}</p></div>
            <div><p className="text-xs text-faint">File size</p><p>{d.file_bytes ? `median ${formatBytes(d.file_bytes.median)}, largest ${formatBytes(d.file_bytes.max)}` : '—'}</p></div>
          </div>
          <p className="border-t border-line px-4 py-2.5 text-xs text-dim">
            {d.same_size ? `Every measured image is ${d.common_sizes[0]?.size}.` : `Sizes vary; most common: ${d.common_sizes.slice(0, 4).map((s) => `${s.size} (${s.count})`).join(', ')}. Images are resized for training.`}
            {' '}Measured {formatCount(d.measured)} of {formatCount(d.total)} images{d.unreadable ? `; ${d.unreadable} could not be read` : ''}.
          </p>
        </Panel>
      )}
      {d && Object.entries(d.samples).map(([cls, names]) => (
        <Panel key={cls} title={<span>{cls} <span className="text-xs font-normal text-faint">{formatCount(d.classes[cls])} images</span></span>}>
          <ul className="grid grid-cols-4 gap-2 p-3 sm:grid-cols-8">
            {names.map((n) => (
              <li key={n} className="aspect-square overflow-hidden rounded-md border border-line bg-canvas">
                <img src={src(datasetId, version, n)} alt={`${cls}: ${n.split('/').pop()}`} title={n} loading="lazy" className="size-full object-cover" />
              </li>
            ))}
          </ul>
        </Panel>
      ))}
    </div>
  )
}

function Stat({ label, s }: { label: string; s: Stat }) {
  return (
    <div>
      <p className="text-xs text-faint">{label}</p>
      <p className="tabular">{s ? `${s.min} to ${s.max}, median ${Math.round(s.median)}` : '—'}</p>
    </div>
  )
}
