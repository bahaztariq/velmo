import { useQuery } from '@tanstack/react-query'
import { FolderKanban, Plus } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { ProjectDialog } from '@/components/ProjectDialog'
import { Button } from '@/components/ui/button'
import { Badge, Empty } from '@/components/ui/misc'
import { api, CATEGORY_COLOR, CATEGORY_LABEL } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn, timeAgo } from '@/lib/utils'

export function ProjectsPage() {
  const { workspace } = useSession()
  const [archived, setArchived] = useState(false)
  const [open, setOpen] = useState(false)
  const q = useQuery({ queryKey: ['projects', workspace.id, archived], queryFn: () => api.projects(workspace.id, archived) })
  return (
    <>
      <PageHeader title="Projects" crumbs={workspace.name} actions={<Button variant="primary" onClick={() => setOpen(true)}><Plus />New project</Button>}>
        <div className="-mb-px flex gap-4 text-[13px]">
          {[false, true].map((a) => (
            <button key={String(a)} onClick={() => setArchived(a)} className={cn('border-b-2 pb-2', archived === a ? 'border-accent text-fg' : 'border-transparent text-dim hover:text-fg')}>
              {a ? 'All, including archived' : 'Active'}
            </button>
          ))}
        </div>
      </PageHeader>
      <div className="px-8 py-6">
        {q.data?.length ? (
          <div className="overflow-hidden rounded-lg border border-line">
            <table className="w-full text-left">
              <thead className="bg-panel text-xs text-dim">
                <tr><th className="px-4 py-2 font-medium">Name</th><th className="px-4 py-2 font-medium">Kind</th><th className="px-4 py-2 text-right font-medium">Datasets</th><th className="px-4 py-2 text-right font-medium">Updated</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {q.data.map((p) => (
                  <tr key={p.id} className="hover:bg-hover/40">
                    <td className="px-4 py-2.5">
                      <Link to={`/projects/${p.id}`} className="font-medium hover:underline">{p.name}</Link>
                      {p.status === 'archived' && <Badge className="ml-2">Archived</Badge>}
                      {p.description && <p className="max-w-xl truncate text-xs text-faint">{p.description}</p>}
                    </td>
                    <td className="px-4 py-2.5"><span className="inline-flex items-center gap-2 text-dim"><span className="size-2 rounded-full" style={{ background: CATEGORY_COLOR[p.category] }} />{CATEGORY_LABEL[p.category]}</span></td>
                    <td className="tabular px-4 py-2.5 text-right text-dim">{p.dataset_count}</td>
                    <td className="px-4 py-2.5 text-right text-xs text-faint">{timeAgo(p.updated_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : q.isSuccess ? (
          <Empty icon={<FolderKanban />} title="No projects here">
            Create one to start adding data.
            <div className="mt-3"><Button size="sm" variant="primary" onClick={() => setOpen(true)}>Create a project</Button></div>
          </Empty>
        ) : null}
      </div>
      <ProjectDialog open={open} onOpenChange={setOpen} />
    </>
  )
}
