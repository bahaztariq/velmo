import { useQuery } from '@tanstack/react-query'
import { useParams } from 'react-router'
import { api, type ParamSpec } from '@/lib/api'
import { Input, Select, Textarea } from './ui/input'

const label = (s: string) => { const t = s.replace(/_/g, ' '); return t.charAt(0).toUpperCase() + t.slice(1) }

/** Other tables in this project, for join steps. */
function DatasetSelect({ id, value, onChange }: { id: string; value: string; onChange: (v: string) => void }) {
  const { id: projectId = '' } = useParams()
  const ds = useQuery({ queryKey: ['datasets', projectId], queryFn: () => api.datasets(projectId), enabled: !!projectId })
  const tables = (ds.data ?? []).filter((d) => !['images', 'text'].includes(d.format))
  return (
    <Select id={id} value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
      <option value="">Choose a dataset…</option>
      {tables.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
    </Select>
  )
}

/** One form control for a catalog parameter spec. */
export function ParamInput({ spec, value, onChange, columns = [] }: { spec: ParamSpec; value: any; onChange: (v: any) => void; columns?: string[] }) {
  const v = value === undefined ? spec.default : value
  const id = `p-${spec.name}`
  let control
  if (spec.type === 'bool') {
    control = <input id={id} type="checkbox" className="size-4 accent-[var(--color-accent)]" checked={!!v} onChange={(e) => onChange(e.target.checked)} />
  } else if (spec.type === 'choice') {
    control = <Select id={id} value={String(v ?? '')} onChange={(e) => onChange(e.target.value)}>{spec.choices?.map((c) => <option key={c} value={c}>{spec.choice_labels?.[c] ?? c}</option>)}</Select>
  } else if (spec.type === 'columns') {
    const chosen: string[] = Array.isArray(v) ? v : []
    control = (
      <div className="flex max-h-32 flex-wrap gap-1 overflow-auto rounded-md border border-line bg-canvas p-1.5">
        {columns.length === 0 && <span className="text-xs text-faint">Pick a dataset to list columns</span>}
        {columns.map((c) => {
          const on = chosen.includes(c)
          return (
            <button type="button" key={c} onClick={() => onChange(on ? chosen.filter((x) => x !== c) : [...chosen, c])}
              className={`h-6 rounded px-2 text-[11px] ring-1 ring-inset ${on ? 'bg-accent/20 text-fg ring-accent/60' : 'text-dim ring-line hover:text-fg'}`}>{c}</button>
          )
        })}
      </div>
    )
  } else if (spec.type === 'multi') {
    const chosen: string[] = Array.isArray(v) ? v : []
    control = (
      <div className="flex flex-wrap gap-1 rounded-md border border-line bg-canvas p-1.5">
        {spec.choices?.map((c) => {
          const on = chosen.includes(c)
          return (
            <button type="button" key={c} aria-pressed={on} onClick={() => onChange(on ? chosen.filter((x) => x !== c) : [...chosen, c])}
              className={`h-6 rounded px-2 text-[11px] ring-1 ring-inset ${on ? 'bg-accent/20 text-fg ring-accent/60' : 'text-dim ring-line hover:text-fg'}`}>{label(c)}</button>
          )
        })}
      </div>
    )
  } else if (spec.type === 'dataset') {
    control = <DatasetSelect id={id} value={v} onChange={onChange} />
  } else if (spec.type === 'code') {
    control = <Textarea id={id} spellCheck={false} className="min-h-32 font-mono text-xs" value={v ?? ''} onChange={(e) => onChange(e.target.value)} />
  } else if (spec.type === 'text') {
    control = <Input id={id} value={v ?? ''} placeholder={spec.placeholder} onChange={(e) => onChange(e.target.value)} />
  } else {
    control = (
      <Input id={id} type="number" step={spec.type === 'int' ? 1 : 'any'} min={spec.min} max={spec.max} value={v ?? ''} placeholder="auto"
        onChange={(e) => onChange(e.target.value === '' ? null : spec.type === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value))} />
    )
  }
  return (
    <div className={spec.type === 'bool' ? 'flex items-center justify-between gap-3' : 'space-y-1'}>
      <label htmlFor={id} className="text-xs text-dim">
        {label(spec.name)}
        {spec.type === 'columns' && <span className="ml-1 text-faint">({spec.required ? 'pick at least one' : 'none selected means all that apply'})</span>}
        {spec.type === 'multi' && spec.name === 'estimators' && <span className="ml-1 text-faint">(pick at least two)</span>}
      </label>
      {control}
    </div>
  )
}
