import * as Popover from '@radix-ui/react-popover'
import { useQuery } from '@tanstack/react-query'
import { Command } from 'cmdk'
import { Database, FlaskConical, FolderKanban, Search } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { api } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn } from '@/lib/utils'

/** Jump to any project, dataset or run in the workspace. Opens with Ctrl+K or ⌘K. */
/** wide: fills its container (sidebar); otherwise shrinks to an icon on narrow screens (top bar). */
export function QuickSearch({ wide = false }: { wide?: boolean }) {
  const { workspace } = useSession()
  const nav = useNavigate()
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setOpen((o) => !o) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  const projects = useQuery({ queryKey: ['projects', workspace.id], queryFn: () => api.projects(workspace.id), enabled: open })
  const datasets = useQuery({ queryKey: ['workspace-datasets', workspace.id], queryFn: () => api.workspaceDatasets(workspace.id), enabled: open })
  const runs = useQuery({ queryKey: ['experiments', 'ws', workspace.id], queryFn: () => api.workspaceExperiments(workspace.id), enabled: open })
  const go = (to: string) => { setOpen(false); nav(to) }
  const item = 'flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 text-[13px] data-[selected=true]:bg-hover [&_svg]:size-3.5 [&_svg]:text-faint'
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger className={cn('flex h-8 items-center gap-2 rounded-lg border border-line bg-canvas px-2.5 text-[13px] text-faint hover:border-line-strong', wide ? 'w-full' : 'w-8 justify-center px-0')} aria-label="Search">
        <Search className="size-3.5 shrink-0" />
        <span className={cn('flex-1 text-left', !wide && 'hidden')}>Search…</span>
        <kbd className={cn('rounded border border-line px-1 font-sans text-[10px]', !wide && 'hidden')}>Ctrl K</kbd>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={6} className="z-50 w-[420px] overflow-hidden rounded-xl border border-line bg-raised shadow-xl shadow-black/20">
          <Command label="Search the workspace">
            <div className="flex items-center gap-2 border-b border-line px-3">
              <Search className="size-4 text-faint" />
              <Command.Input autoFocus placeholder="Projects, datasets, runs…" className="h-11 flex-1 bg-transparent text-[13px] outline-none placeholder:text-faint" />
            </div>
            <Command.List className="max-h-80 overflow-auto p-1.5">
              <Command.Empty className="px-2 py-6 text-center text-[13px] text-faint">Nothing matches</Command.Empty>
              <Command.Group heading="Projects" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[11px] [&_[cmdk-group-heading]]:text-faint">
                {projects.data?.map((p) => <Command.Item key={p.id} value={`project ${p.name}`} onSelect={() => go(`/projects/${p.id}`)} className={item}><FolderKanban />{p.name}</Command.Item>)}
              </Command.Group>
              <Command.Group heading="Datasets" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[11px] [&_[cmdk-group-heading]]:text-faint">
                {datasets.data?.map((d) => <Command.Item key={d.id} value={`dataset ${d.name} ${d.id}`} onSelect={() => go(`/datasets/${d.id}`)} className={item}><Database />{d.name}<span className="ml-auto text-[11px] text-faint">{d.format}</span></Command.Item>)}
              </Command.Group>
              <Command.Group heading="Runs" className="[&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[11px] [&_[cmdk-group-heading]]:text-faint">
                {runs.data?.slice(0, 100).map((e) => <Command.Item key={e.id} value={`run ${e.name} ${e.algorithm} ${e.id}`} onSelect={() => go(`/experiments/${e.id}`)} className={item}><FlaskConical />{e.name}<span className="ml-auto text-[11px] text-faint">{e.status}</span></Command.Item>)}
              </Command.Group>
            </Command.List>
          </Command>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
