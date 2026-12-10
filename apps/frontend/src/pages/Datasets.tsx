import { useQuery } from '@tanstack/react-query'
import { Database } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { SourceTag } from '@/components/HubPicker'
import { TypeBar } from '@/components/TypeBar'
import { Input } from '@/components/ui/input'
import { Empty } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { useSession } from '@/lib/session'
import { formatBytes, formatCount, timeAgo } from '@/lib/utils'

export function DatasetsPage() {
  const { workspace } = useSession()
  const [q, setQ] = useState('')
  const datasets = useQuery({ queryKey: ['workspace-datasets', workspace.id], queryFn: () => api.workspaceDatasets(workspace.id) })
  const projects = useQuery({ queryKey: ['projects', workspace.id, true], queryFn: () => api.projects(workspace.id, true) })
  const projectName = Object.fromEntries((projects.data ?? []).map((p) => [p.id, p.name]))
  const rows = (datasets.data ?? []).filter((d) => !q || d.name.toLowerCase().includes(q.toLowerCase()))
  return (
    <>
      <PageHeader title="Datasets" crumbs={workspace.name} actions={<Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter by name" className="w-56" aria-label="Filter datasets" />} />
      <div className="px-8 py-6">
        {rows.length ? (
          <div className="overflow-hidden rounded-lg border border-line">
            <table className="w-full text-left">
              <thead className="bg-panel text-xs text-dim">
                <tr><th className="px-4 py-2 font-medium">Dataset</th><th className="px-4 py-2 font-medium">Project</th><th className="w-40 px-4 py-2 font-medium">Columns</th><th className="px-4 py-2 text-right font-medium">Rows</th><th className="px-4 py-2 text-right font-medium">Size</th><th className="px-4 py-2 text-right font-medium">Updated</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {rows.map((d) => {
                  const v = d.versions.at(-1)!
                  return (
                    <tr key={d.id} className="hover:bg-hover/40">
                      <td className="px-4 py-2.5">
                        <Link to={`/datasets/${d.id}`} className="font-medium hover:underline">{d.name}</Link>
                        <span className="ml-2 text-[11px] text-faint">{d.format.toUpperCase()}</span>
                        {v.profile.source && <span className="ml-2"><SourceTag source={v.profile.source.type as 'huggingface' | 'kaggle'} /></span>}
                      </td>
                      <td className="px-4 py-2.5"><Link to={`/projects/${d.project_id}/data`} className="text-dim hover:text-fg">{projectName[d.project_id] ?? '—'}</Link></td>
                      <td className="px-4 py-2.5">{v.profile.columns ? <TypeBar profile={v.profile} /> : <span className="text-xs text-faint">{v.profile.kind === 'images' ? 'Images' : 'Text'}</span>}</td>
                      <td className="tabular px-4 py-2.5 text-right text-dim">{formatCount(v.row_count)}</td>
                      <td className="tabular px-4 py-2.5 text-right text-dim">{formatBytes(v.size_bytes)}</td>
                      <td className="px-4 py-2.5 text-right text-xs text-faint">{timeAgo(d.updated_at)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        ) : datasets.isSuccess ? (
          <Empty icon={<Database />} title={q ? 'No datasets match' : 'No datasets yet'}>Datasets live inside projects. Open a project and choose Add dataset.</Empty>
        ) : null}
      </div>
    </>
  )
}
