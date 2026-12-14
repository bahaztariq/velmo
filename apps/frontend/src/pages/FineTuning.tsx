import { useQuery } from '@tanstack/react-query'
import { Plus, Sparkles } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { BaseModelsPanel } from '@/components/BaseModels'
import { ProjectDialog } from '@/components/ProjectDialog'
import { Button } from '@/components/ui/button'
import { Empty, Panel } from '@/components/ui/misc'
import { api, CATEGORY_LABEL } from '@/lib/api'
import { useSession } from '@/lib/session'
import { timeAgo } from '@/lib/utils'

/** One place to start fine-tuning: the projects that do it, and the base models they start from. */
export function FineTuningPage() {
  const { workspace } = useSession()
  const [open, setOpen] = useState(false)
  const projects = useQuery({ queryKey: ['projects', workspace.id], queryFn: () => api.projects(workspace.id) })
  const tuning = (projects.data ?? []).filter((p) => p.category === 'llm_finetuning' || p.category === 'custom')
  return (
    <>
      <PageHeader title="Fine-tuning" crumbs="Train a language model on your own data with LoRA or QLoRA"
        actions={<Button variant="primary" onClick={() => setOpen(true)}><Plus />New fine-tuning project</Button>} />
      <div className="space-y-6 px-4 py-6 sm:px-8">
        <Panel title="Fine-tuning projects">
          {projects.isSuccess && !tuning.length ? (
            <Empty icon={<Sparkles />} title="No fine-tuning projects yet">
              Create one, add a dataset of prompts and answers, then pick a base model below.
              <div className="mt-3"><Button size="sm" variant="primary" onClick={() => setOpen(true)}>New fine-tuning project</Button></div>
            </Empty>
          ) : (
            <ul className="divide-y divide-line">
              {tuning.map((p) => (
                <li key={p.id}>
                  <Link to={`/projects/${p.id}/finetune`} className="flex items-center gap-4 px-4 py-3 hover:bg-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[13px] font-medium">{p.name}</span>
                      <span className="block truncate text-[12px] text-faint">{p.description || CATEGORY_LABEL[p.category]}</span>
                    </span>
                    <span className="text-[12px] text-faint">{p.dataset_count} {p.dataset_count === 1 ? 'dataset' : 'datasets'}</span>
                    <span className="w-20 text-right text-[12px] text-faint">{timeAgo(p.updated_at)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Panel>
        <section className="space-y-3" aria-labelledby="base-models">
          <h2 id="base-models" className="text-[13px] font-semibold">Base models</h2>
          <BaseModelsPanel />
        </section>
      </div>
      <ProjectDialog open={open} onOpenChange={setOpen} initialCategory="llm_finetuning" />
    </>
  )
}
