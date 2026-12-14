import * as DM from '@radix-ui/react-dropdown-menu'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Boxes, Check, ChevronsUpDown, Code2, Cpu, Database, FlaskConical, FolderKanban, LayoutGrid, LogOut, Menu, Moon, Plus, Settings, Sparkles, Sun, Timer,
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

type NavEntry = { to: string; label: string; icon: ReactNode }

// Grouped by what you are doing, in the order you usually do it.
const NAV: { group?: string; items: NavEntry[] }[] = [
  { items: [{ to: '/', label: 'Overview', icon: <LayoutGrid /> }] },
  {
    group: 'Build',
    items: [
      { to: '/projects', label: 'Projects', icon: <FolderKanban /> },
      { to: '/datasets', label: 'Datasets', icon: <Database /> },
      { to: '/code', label: 'Code Studio', icon: <Code2 /> },
    ],
  },
  {
    group: 'Train',
    items: [
      { to: '/finetune', label: 'Fine-tuning', icon: <Sparkles /> },
      { to: '/jobs', label: 'Running jobs', icon: <Timer /> },
      { to: '/experiments', label: 'Experiments', icon: <FlaskConical /> },
      { to: '/models', label: 'Trained models', icon: <Boxes /> },
    ],
  },
  { group: 'Server', items: [{ to: '/compute', label: 'Compute', icon: <Cpu /> }] },
]

function NavItem({ to, label, icon }: NavEntry) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      className={({ isActive }) =>
        cn('flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-[13px] transition-colors [&_svg]:size-4 [&_svg]:shrink-0',
          isActive ? 'bg-hover font-semibold text-fg [&_svg]:text-accent' : 'text-dim hover:bg-hover/60 hover:text-fg')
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
  return (
    <div className="flex h-full flex-col gap-3 p-3">
      <WorkspaceSwitcher />
      <QuickSearch wide />
      <nav className="-mx-1 flex-1 space-y-4 overflow-y-auto px-1" aria-label="Main">
        {NAV.map((sec, i) => (
          <div key={sec.group ?? i} role={sec.group ? 'group' : undefined} aria-labelledby={sec.group ? `nav-${sec.group}` : undefined} className="space-y-0.5">
            {sec.group && <p id={`nav-${sec.group}`} className="px-2.5 pb-1 text-[11px] font-medium text-faint">{sec.group}</p>}
            {sec.items.map((n) => <NavItem key={n.to} {...n} />)}
          </div>
        ))}
      </nav>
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
      <div className="flex items-center justify-between gap-4 pb-5">
        <h1 className="font-display text-xl font-semibold tracking-[-0.01em]">{title}</h1>
        {actions && <div className="flex items-center gap-2">{actions}</div>}
      </div>
      {children}
    </header>
  )
}
