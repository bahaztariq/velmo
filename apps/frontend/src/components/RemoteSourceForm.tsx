import { useMutation } from '@tanstack/react-query'
import { useState } from 'react'
import { api, type ImportIn } from '@/lib/api'
import { Button } from './ui/button'
import { Field, Input, Select, Textarea } from './ui/input'
import { ErrorText } from './ui/misc'

export const REFRESH_CHOICES: { label: string; hours: number | null }[] = [
  { label: 'Import once', hours: null },
  { label: 'Every hour', hours: 1 },
  { label: 'Every 6 hours', hours: 6 },
  { label: 'Every day', hours: 24 },
  { label: 'Every week', hours: 24 * 7 },
]

export function refreshLabel(hours: number | null | undefined) {
  if (!hours) return 'Once'
  return REFRESH_CHOICES.find((c) => c.hours === hours)?.label ?? `Every ${hours} h`
}

function Refresh({ value, onChange }: { value: number | null; onChange: (h: number | null) => void }) {
  return (
    <Field label="Refresh" hint="Each refresh adds a new version of the same dataset, so earlier runs keep their data.">
      <Select value={String(value ?? '')} onChange={(e) => onChange(e.target.value ? Number(e.target.value) : null)}>
        {REFRESH_CHOICES.map((c) => <option key={c.label} value={c.hours ?? ''}>{c.label}</option>)}
      </Select>
    </Field>
  )
}

/** Import from a file link, a SQL database or S3-compatible storage. */
export function RemoteSourceForm({ kind, projectId, onDone }: { kind: 'url' | 'sql' | 's3'; projectId: string; onDone: () => void }) {
  const [f, setF] = useState<ImportIn>({ source: kind, refresh_hours: null })
  const set = (k: keyof ImportIn, v: unknown) => setF((p) => ({ ...p, [k]: v }))
  const start = useMutation({ mutationFn: () => api.startImport(projectId, { ...f, source: kind }), onSuccess: onDone })
  const ready = kind === 'url' ? !!f.ref : kind === 's3' ? !!f.ref : !!f.connection && !!f.query

  return (
    <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); start.mutate() }}>
      {kind === 'url' && (
        <Field label="Link to a file" hint="CSV, TSV, JSON, JSONL, Parquet, Excel, text or a .zip of images. The server downloads it.">
          <Input value={f.ref ?? ''} onChange={(e) => set('ref', e.target.value)} placeholder="https://example.com/data/sales.csv" />
        </Field>
      )}
      {kind === 'sql' && (
        <>
          <Field label="Connection" hint="PostgreSQL, MySQL, MariaDB or SQL Server. The password is encrypted on the server and never shown again.">
            <Input value={f.connection ?? ''} onChange={(e) => set('connection', e.target.value)} placeholder="postgresql://user:password@db.internal:5432/shop" autoComplete="off" />
          </Field>
          <Field label="Query" hint="Read-only: it must start with SELECT or WITH. It runs on a worker, not on the web server.">
            <Textarea className="min-h-24 font-mono text-xs" value={f.query ?? ''} onChange={(e) => set('query', e.target.value)} placeholder="SELECT * FROM orders WHERE created_at > now() - interval '90 days'" />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Dataset name"><Input value={f.name ?? ''} onChange={(e) => set('name', e.target.value)} placeholder="orders" /></Field>
            <Field label="Row limit"><Input type="number" min={1} value={f.max_rows ?? ''} onChange={(e) => set('max_rows', e.target.value ? Number(e.target.value) : undefined)} placeholder="5,000,000" /></Field>
          </div>
        </>
      )}
      {kind === 's3' && (
        <>
          <Field label="File" hint="Amazon S3, or any S3-compatible store such as MinIO or Cloudflare R2.">
            <Input value={f.ref ?? ''} onChange={(e) => set('ref', e.target.value)} placeholder="s3://bucket/path/to/file.parquet" />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Access key (optional)"><Input value={f.access_key ?? ''} onChange={(e) => set('access_key', e.target.value)} autoComplete="off" /></Field>
            <Field label="Secret key"><Input type="password" value={f.secret_key ?? ''} onChange={(e) => set('secret_key', e.target.value)} autoComplete="new-password" /></Field>
            <Field label="Endpoint (not AWS)"><Input value={f.endpoint ?? ''} onChange={(e) => set('endpoint', e.target.value)} placeholder="https://minio.example.com" /></Field>
            <Field label="Region"><Input value={f.region ?? ''} onChange={(e) => set('region', e.target.value)} placeholder="eu-west-1" /></Field>
          </div>
        </>
      )}
      <Refresh value={f.refresh_hours ?? null} onChange={(h) => set('refresh_hours', h)} />
      <ErrorText error={start.error} />
      <div className="flex justify-end">
        <Button variant="primary" disabled={!ready || start.isPending}>{start.isPending ? 'Starting…' : 'Import dataset'}</Button>
      </div>
    </form>
  )
}
