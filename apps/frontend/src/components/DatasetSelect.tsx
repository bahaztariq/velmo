import { useQuery } from '@tanstack/react-query'
import { api, type Dataset } from '@/lib/api'
import { Select } from './ui/input'

const TABULAR = ['csv', 'tsv', 'json', 'jsonl', 'parquet', 'excel']

export function useTabularDatasets(projectId: string) {
  const q = useQuery({ queryKey: ['datasets', projectId], queryFn: () => api.datasets(projectId) })
  return { ...q, data: q.data?.filter((d) => TABULAR.includes(d.format)) }
}

export function columnsOf(d: Dataset | undefined, version?: number): string[] {
  const v = version ? d?.versions.find((x) => x.version === version) : d?.versions.at(-1)
  return v?.profile.columns?.map((c) => c.name) ?? []
}

export function DatasetSelect({ datasets, value, onChange }: { datasets: Dataset[]; value: string; onChange: (id: string) => void }) {
  return (
    <Select value={value} onChange={(e) => onChange(e.target.value)} className="w-64">
      {!value && <option value="">Choose a dataset</option>}
      {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} (v{d.versions.at(-1)?.version})</option>)}
    </Select>
  )
}
