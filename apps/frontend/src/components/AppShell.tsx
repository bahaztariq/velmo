import * as DM from '@radix-ui/react-dropdown-menu'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Boxes, Check, ChevronDown, ChevronsUpDown, Code2, Cpu, Database, FlaskConical, FolderKanban, LayoutGrid, LogOut, Moon, Plus, Settings, Sun, Timer,
} from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { NavLink, Outlet } from 'react-router'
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

const NAV: { to: string; label: string; icon: ReactNode }[] = [
  { to: '/', label: 'Overview', icon: <LayoutGrid /> },
  { to: '/projects', label: 'Projects', icon: <FolderKanban /> },
  { to: '/datasets', label: 'Datasets', icon: <Database /> },
  { to: '/models', label: 'Models', icon: <Boxes /> },
  { to: '/experiments', label: 'Experiments', icon: <FlaskConical /> },
  { to: '/jobs', label: 'Jobs', icon: <Timer /> },
  { to: '/compute', label: 'Compute', icon: <Cpu /> },
  { to: '/code', label: 'Code Studio', icon: <Code2 /> },
]

function NavItem({ to, label, icon }: (typeof NAV)[number]) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      title={label}
      className={({ isActive }) =>
        cn('relative flex h-14 shrink-0 items-center gap-1.5 px-2.5 text-[13px] transition-colors [&_svg]:size-4',
          isActive ? 'font-semibold text-fg after:absolute after:inset-x-2.5 after:bottom-0 after:h-0.5 after:rounded-full after:bg-accent' : 'text-dim hover:text-fg')
      }
    >
      {({ isActive }) => (
        <>
          <span className={isActive ? 'text-accent' : ''}>{icon}</span>
          <span className="max-xl:sr-only">{label}</span>
        </>
      )}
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
        <DM.Trigger className="flex items-center gap-2 rounded-lg px-1.5 py-1 text-left hover:bg-hover" aria-label="Switch workspace">
          <LogoMark size={26} />
          <span className="min-w-0 max-w-40 max-lg:hidden">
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
      <DM.Trigger className="flex items-center gap-2 rounded-lg py-1 pl-1 pr-1.5 hover:bg-hover" aria-label="Account">
        <span className="grid size-8 place-items-center rounded-full bg-accent/15 text-[12px] font-semibold text-accent">{user.name.split(' ').map((w) => w[0]).slice(0, 2).join('').toUpperCase()}</span>
        <span className="min-w-0 text-left max-2xl:hidden">
          <span className="block max-w-36 truncate text-[13px] font-medium leading-4">{user.name}</span>
          <span className="block max-w-36 truncate text-[11px] leading-4 text-faint">{user.email}</span>
        </span>
        <ChevronDown className="size-3.5 text-faint" />
      </DM.Trigger>
      <DM.Portal>
        <DM.Content align="end" sideOffset={6} className="z-50 w-52 rounded-lg border border-line bg-raised p-1 shadow-xl shadow-black/20">
          <DM.Item asChild><NavLink to="/settings" className="flex items-center gap-2 rounded px-2 py-1.5 text-[13px] outline-none data-highlighted:bg-hover"><Settings className="size-3.5" />Settings</NavLink></DM.Item>
          <DM.Separator className="my-1 h-px bg-line" />
          <DM.Item onSelect={signOut} className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-[13px] text-dim outline-none data-highlighted:bg-hover data-highlighted:text-fg"><LogOut className="size-3.5" />Sign out</DM.Item>
        </DM.Content>
      </DM.Portal>
    </DM.Root>
  )
}

export function AppShell() {
  const [theme, toggleTheme] = useTheme()
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-40 border-b border-line bg-panel/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[1600px] items-center gap-3 px-4 lg:px-8">
          <WorkspaceSwitcher />
          <nav className="flex min-w-0 flex-1 items-center overflow-x-auto [scrollbar-width:none]" aria-label="Main">
            {NAV.map((n) => <NavItem key={n.to} {...n} />)}
          </nav>
          <QuickSearch />
          <div className="flex items-center gap-1">
            <button onClick={toggleTheme} className="grid size-8 place-items-center rounded-lg text-dim hover:bg-hover hover:text-fg" aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'} title={theme === 'dark' ? 'Light mode' : 'Dark mode'}>
              {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
            <NotificationBell />
          </div>
          <UserMenu />
        </div>
      </header>
      <main className="mx-auto min-w-0 max-w-[1600px]">
        <Outlet />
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
