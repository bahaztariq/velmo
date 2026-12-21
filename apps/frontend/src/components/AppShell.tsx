import { RiRocketLine, RiHardDrive2Line } from '@remixicon/react'
import { flows, workflows } from '@/lib/workflows'
import { ScrollFade, useScrollFade } from '@/components/foundations/scroll-fade/scroll-fade'
import * as DM from '@radix-ui/react-dropdown-menu'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Boxes, Check, ChevronsUpDown, Code2, Cpu, Database, FlaskConical, FolderKanban, LayoutGrid, LogOut, Menu, Moon, Plus, Settings, Sun, Timer,
} from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router'
import { api } from '@/lib/api'
import { useSession, useSignOut } from '@/lib/session'
import { useTheme } from '@/lib/theme'
import { cn } from '@/lib/utils'
import { LogoMark } from './Logo'
import { NotificationBell } from './Notifications'
import { QuickSearch } from './QuickSearch'
import { Button } from './ui/button'
import { Dialog } from './ui/dialog'
import { Field, Input } from './ui/input'
import { ErrorText } from './ui/misc'

const NAV: { to: string; label: string; icon: ReactNode; group?: string }[] = [
  { to: '/', group: 'Workspace', label: 'Home', icon: <LayoutGrid /> },
  { to: '/projects', label: 'Projects', icon: <FolderKanban /> },
  { to: '/datasets', label: 'Datasets', icon: <Database /> },
  ...flows.map((key, i) => {
    const { icon: Icon, label } = workflows[key]
    return { to: '/build/' + key, label, icon: <Icon />, group: i === 0 ? 'Build' : undefined }
  }),
  { to: '/code', label: 'Code Studio', icon: <Code2 /> },
  { to: '/experiments', group: 'Manage', label: 'Experiments', icon: <FlaskConical /> },
  { to: '/models', label: 'Model Registry', icon: <Boxes /> },
  { to: '/deployments', label: 'Deployments', icon: <RiRocketLine /> },
  { to: '/jobs', label: 'Training Jobs', icon: <Timer /> },
  { to: '/compute', group: 'Infrastructure', label: 'Compute', icon: <Cpu /> },
  { to: '/storage', label: 'Storage', icon: <RiHardDrive2Line /> },
]

function NavItem({ to, label, icon }: (typeof NAV)[number]) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      className={({ isActive }) =>
        cn('flex h-11 lg:h-8 items-center gap-2.5 rounded-lg px-2.5 text-[13px] transition-colors [&_svg]:size-4 [&_svg]:shrink-0',
          isActive ? 'bg-accent/10 font-semibold text-accent [&_svg]:text-accent' : 'text-dim hover:bg-hover/60 hover:text-fg')
      }
    >
      {icon}
      <span className="truncate">{label}</span>
    </NavLink>
  )
}

function WorkspaceSwitcher() {
  const { workspaces, workspace, setWorkspaceId } = useSession()
  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const qc = useQueryClient()
  const create = useMutation({
    mutationFn: () => api.createWorkspace({ name }),
    onSuccess: async (ws) => {
      await qc.invalidateQueries({ queryKey: ['workspaces'] })
      setWorkspaceId(ws.id)
      setOpen(false)
      setName('')
    },
  })
  return (
    <>
      <DM.Root>
        <DM.Trigger className="flex w-full items-center gap-2.5 rounded-lg px-1.5 py-1.5 text-left hover:bg-hover" aria-label="Switch workspace">
          <LogoMark size={26} />
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13px] font-semibold leading-4">{workspace.name}</span>
            <span className="block text-[11px] capitalize leading-4 text-faint">{workspace.role}</span>
          </span>
          <ChevronsUpDown className="size-3.5 text-faint" />
        </DM.Trigger>
        <DM.Portal>
          <DM.Content align="start" sideOffset={4} className="z-50 w-60 rounded-lg border border-line bg-raised p-1 shadow-xl shadow-black/40">
            <DM.Label className="px-2 py-1.5 text-[11px] text-faint">Workspaces</DM.Label>
            {workspaces.map((w) => (
              <DM.Item key={w.id} onSelect={() => setWorkspaceId(w.id)} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-[13px] outline-none data-highlighted:bg-hover">
                <span className="flex-1 truncate">{w.name}</span>
                {w.id === workspace.id && <Check className="size-3.5 text-accent" />}
              </DM.Item>
            ))}
            <DM.Separator className="my-1 h-px bg-line" />
            <DM.Item onSelect={() => setOpen(true)} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-[13px] text-dim outline-none data-highlighted:bg-hover data-highlighted:text-fg">
              <Plus className="size-3.5" /> New workspace
            </DM.Item>
          </DM.Content>
        </DM.Portal>
      </DM.Root>
      <Dialog open={open} onOpenChange={setOpen} title="New workspace" description="Workspaces keep projects, datasets and members separate.">
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
          <Field label="Name">
            <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Research lab" required maxLength={120} />
          </Field>
          <ErrorText error={create.error} />
          <div className="flex justify-end gap-2">
            <Button type="button" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
            <Button variant="primary" disabled={!name.trim() || create.isPending}>Create workspace</Button>
          </div>
        </form>
      </Dialog>
    </>
  )
}

function UserMenu() {
  const { user } = useSession()
  const signOut = useSignOut()
  return (
    <DM.Root>
      <DM.Trigger className="flex min-w-0 flex-1 items-center gap-2 rounded-lg py-1 pl-1 pr-1.5 text-left hover:bg-hover" aria-label="Account">
        <span className="grid size-8 shrink-0 place-items-center rounded-full bg-accent/15 text-[12px] font-semibold text-accent">{user.name.split(' ').map((w) => w[0]).slice(0, 2).join('').toUpperCase()}</span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-[13px] font-medium leading-4">{user.name}</span>
          <span className="block truncate text-[11px] leading-4 text-faint">{user.email}</span>
        </span>
        <ChevronsUpDown className="size-3.5 shrink-0 text-faint" />
      </DM.Trigger>
      <DM.Portal>
        <DM.Content side="top" align="start" sideOffset={6} className="z-50 w-52 rounded-lg border border-line bg-raised p-1 shadow-xl shadow-black/20">
          <DM.Item asChild><NavLink to="/settings" className="flex items-center gap-2 rounded px-2 py-1.5 text-[13px] outline-none data-highlighted:bg-hover"><Settings className="size-3.5" />Settings</NavLink></DM.Item>
          <DM.Separator className="my-1 h-px bg-line" />
          <DM.Item onSelect={signOut} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-[13px] text-dim outline-none data-highlighted:bg-hover data-highlighted:text-fg"><LogOut className="size-3.5" />Sign out</DM.Item>
        </DM.Content>
      </DM.Portal>
    </DM.Root>
  )
}

function ThemeToggle() {
  const [theme, toggleTheme] = useTheme()
  return (
    <button onClick={toggleTheme} className="grid size-8 place-items-center rounded-lg text-dim hover:bg-hover hover:text-fg" aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title={theme === 'dark' ? 'Light mode' : 'Dark mode'}>
      {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </button>
  )
}

function Sidebar() {
  const fade = useScrollFade()
  return (
    <div className="flex h-full flex-col gap-3 p-3">
      <WorkspaceSwitcher />
      <QuickSearch wide />
      <div className="relative min-h-0 flex-1">
        <ScrollFade progress={fade.progress} surfaceClassName="from-panel" />
        <nav onScroll={fade.onScroll} className="h-full overflow-y-auto" aria-label="Main">
          {NAV.map(n => <div key={n.to}>
            {n.group && <h2 className="mb-1 mt-3 px-2.5 text-caption-1-semibold text-faint">{n.group}</h2>}
            <NavItem {...n} />
          </div>)}
        </nav>
      </div>
      <NavItem to="/settings" label="Settings" icon={<Settings />} />
      <div className="-mt-1 flex items-center gap-1 border-t border-line pt-3">
        <UserMenu />
        <NotificationBell side="right" />
        <ThemeToggle />
      </div>
    </div>
  )
}

export function AppShell() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  useEffect(() => setOpen(false), [pathname])
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  return (
    <div className="min-h-screen">
      {/* Desktop: a fixed sidebar. Phones and small tablets: a top bar whose menu slides the same sidebar in. */}
      <aside className="fixed inset-y-0 left-0 z-40 w-60 border-r border-line bg-panel max-lg:hidden">
        <Sidebar />
      </aside>
      <header className="sticky top-0 z-40 flex h-14 items-center gap-2 border-b border-line bg-panel/95 px-3 backdrop-blur lg:hidden">
        <button onClick={() => setOpen(true)} className="grid size-9 place-items-center rounded-lg text-dim hover:bg-hover hover:text-fg" aria-label="Open menu"><Menu className="size-5" /></button>
        <LogoMark size={22} />
        <span className="flex-1 font-display text-[15px] font-bold tracking-[-0.02em]">kerniq</span>
        <QuickSearch />
        <NotificationBell />
      </header>
      {open && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true" aria-label="Menu">
          <button className="absolute inset-0 bg-black/40" aria-label="Close menu" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 max-w-[85vw] border-r border-line bg-panel shadow-2xl">
            <Sidebar />
          </aside>
        </div>
      )}
      <main className="min-w-0 lg:pl-60">
        <div className="mx-auto max-w-[1600px]"><Outlet /></div>
      </main>
    </div>
  )
}

export function PageHeader({ title, crumbs, actions, children }: { title: ReactNode; crumbs?: ReactNode; actions?: ReactNode; children?: ReactNode }) {
  return (
    <header className="border-b border-line px-4 pb-0 pt-6 sm:px-8">
      {crumbs && <div className="mb-1 text-xs text-faint">{crumbs}</div>}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4">
        <h1 className="font-display text-xl font-semibold tracking-[-0.01em]">{title}</h1>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {children}
    </header>
  )
}
