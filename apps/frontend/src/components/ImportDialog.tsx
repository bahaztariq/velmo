import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { UploadCloud } from 'lucide-react'
import { useRef, useState } from 'react'
import { api, type HubItem, type Project } from '@/lib/api'
import { cn, formatBytes } from '@/lib/utils'
import { HubPicker } from './HubPicker'
import { RemoteSourceForm } from './RemoteSourceForm'
import { Button } from './ui/button'
import { Dialog } from './ui/dialog'
import { Field, Input } from './ui/input'
import { ErrorText } from './ui/misc'

type Tab = 'hub' | 'upload' | 'url' | 'sql' | 's3'
const TABS: { id: Tab; label: string }[] = [
  { id: 'hub', label: 'Hugging Face & Kaggle' }, { id: 'upload', label: 'Upload file' }, { id: 'url', label: 'Link' },
  { id: 'sql', label: 'Database' }, { id: 's3', label: 'S3' },
]

const ACCEPT = '.csv,.tsv,.json,.jsonl,.ndjson,.parquet,.xlsx,.xlsm,.txt,.zip'

/** Inside a project, pass projectId. From the Datasets page, pass projects instead and the dialog asks which one. */
export function ImportDialog({ projectId: fixedProject, projects, open, onOpenChange, onDone }: {
  projectId?: string; projects?: Project[]; open: boolean; onOpenChange: (o: boolean) => void
  /** Called with the project once the import has started or the upload finished. */
  onDone?: (projectId: string) => void
}) {
  const [chosen, setChosen] = useState('')
  const projectId = fixedProject ?? (chosen || projects?.[0]?.id || '')
  const [tab, setTab] = useState<Tab>('hub')
  const [item, setItem] = useState<HubItem | null>(null)
  const [split, setSplit] = useState('')
  const [file, setFile] = useState('')
  const [upload, setUpload] = useState<File | null>(null)
  const [drag, setDrag] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const qc = useQueryClient()

  const splits = useQuery({
    queryKey: ['splits', item?.id],
    queryFn: () => api.hfSplits(item!.id),
    enabled: item?.source === 'huggingface',
    retry: false,
  })

  const done = () => {
    qc.invalidateQueries({ queryKey: ['datasets', projectId] })
    qc.invalidateQueries({ queryKey: ['imports', projectId] })
    qc.invalidateQueries({ queryKey: ['workspace-datasets'] })
    onOpenChange(false)
    onDone?.(projectId)
    setItem(null)
    setUpload(null)
    setSplit('')
    setFile('')
  }

  const startImport = useMutation({
    mutationFn: () => {
      const [config, sp] = split ? split.split('\u0000') : [undefined, undefined]
      return api.startImport(projectId, { source: item!.source, ref: item!.id, config, split: sp, file: file || undefined })
    },
    onSuccess: done,
  })
  const doUpload = useMutation({ mutationFn: () => api.uploadDataset(projectId, upload!), onSuccess: done })

  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Add dataset" description="Upload a file, pick one from Hugging Face or Kaggle, or read from a link, a database or S3." className="w-[min(640px,calc(100vw-32px))]">
      {!fixedProject && (
        <div className="mb-4">
        <Field label="Project" hint={projects?.length ? 'Datasets belong to a project; the new dataset is saved there.' : 'Create a project first.'}>
          <select
            value={projectId}
            onChange={(e) => setChosen(e.target.value)}
            disabled={!projects?.length}
            className="h-8 w-full rounded-md border border-line bg-canvas px-2 text-[13px] focus:border-accent focus:outline-none"
          >
            {(projects ?? []).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </Field>
        </div>
      )}
      <div className="mb-4 inline-flex rounded-md border border-line p-0.5" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)} className={cn('h-7 rounded px-3 text-xs', tab === t.id ? 'bg-hover text-fg' : 'text-dim hover:text-fg')}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'url' || tab === 'sql' || tab === 's3' ? (
        <RemoteSourceForm key={tab} kind={tab} projectId={projectId} onDone={done} />
      ) : tab === 'hub' ? (
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); startImport.mutate() }}>
          <Field label="Dataset">
            <HubPicker kind="datasets" value={item} onChange={(i) => { setItem(i); setSplit(''); setFile('') }} placeholder="Choose a dataset" />
          </Field>
          {item?.source === 'huggingface' && (
            <Field label="Subset and split" hint={splits.isError ? (splits.error as Error).message : 'Imported as one Parquet file.'}>
              <select
                value={split}
                onChange={(e) => setSplit(e.target.value)}
                className="h-8 w-full rounded-md border border-line bg-canvas px-2 text-[13px] focus:border-accent focus:outline-none"
                disabled={!splits.data?.length}
              >
                <option value="">{splits.isLoading ? 'Loading…' : 'Default (train split)'}</option>
                {splits.data?.map((s) => (
                  <option key={`${s.config}/${s.split}`} value={`${s.config}\u0000${s.split}`}>
                    {s.config === 'default' ? s.split : `${s.config} / ${s.split}`}
                  </option>
                ))}
              </select>
            </Field>
          )}
          {item?.source === 'kaggle' && (
            <Field label="File (optional)" hint="Leave empty to import the largest table, or the images if there are no tables.">
              <Input value={file} onChange={(e) => setFile(e.target.value)} placeholder="train.csv" />
            </Field>
          )}
          <ErrorText error={startImport.error} />
          <div className="flex items-center justify-between gap-3">
            <p className="text-[11px] text-faint">Downloads run on your server and land in ~/.kerniq.</p>
            <Button variant="primary" disabled={!item || startImport.isPending}>Import dataset</Button>
          </div>
        </form>
      ) : (
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); doUpload.mutate() }}>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files[0]) setUpload(e.dataTransfer.files[0]) }}
            className={cn('flex w-full flex-col items-center gap-2 rounded-lg border border-dashed px-6 py-10 text-center transition-colors', drag ? 'border-accent bg-accent/5' : 'border-line-strong hover:border-dim')}
          >
            <UploadCloud className="size-6 text-dim" />
            {upload ? (
              <span className="text-[13px]">{upload.name} <span className="text-faint">· {formatBytes(upload.size)}</span></span>
            ) : (
              <span className="text-[13px] text-dim">Drop a file here or click to choose</span>
            )}
            <span className="text-[11px] text-faint">CSV, TSV, JSON, JSONL, Parquet, Excel, text, or a .zip of images in class folders</span>
          </button>
          <input ref={inputRef} type="file" accept={ACCEPT} hidden onChange={(e) => setUpload(e.target.files?.[0] ?? null)} />
          <ErrorText error={doUpload.error} />
          <div className="flex justify-end">
            <Button variant="primary" disabled={!upload || doUpload.isPending}>{doUpload.isPending ? 'Uploading…' : 'Upload dataset'}</Button>
          </div>
        </form>
      )}
    </Dialog>
  )
}
