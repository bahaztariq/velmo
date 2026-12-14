import { useQuery } from '@tanstack/react-query'
import { ArrowDown, ArrowUp, Boxes, Database, FlaskConical, FolderKanban, Layers, PieChart as PieIcon, Plus, Trophy } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import { Area, AreaChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmt } from '@/components/charts'
import { HardwareDetails } from '@/components/HardwareDetails'
import { HardwareCards } from '@/components/HardwareStrip'
import { PageHeader } from '@/components/AppShell'
import { ProjectDialog } from '@/components/ProjectDialog'
import { headline, StatusPill } from '@/components/RunStatus'
import { Button } from '@/components/ui/button'
import { Empty } from '@/components/ui/misc'
import { api, CATEGORY_COLOR, CATEGORY_LABEL, type Experiment } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn, formatBytes, timeAgo } from '@/lib/utils'

const DAY = 86_400_000
const PERIODS = { 7: 'Last 7 days', 30: 'Last 30 days', 90: 'Last 90 days' } as const
type Period = keyof typeof PERIODS
const ENGINE: Record<string, string> = { sklearn: 'Classic ML', pytorch: 'PyTorch', keras: 'Keras', finetune: 'Fine-tuning', python: 'Scripts' }
const OUTCOMES = [
  { key: 'completed', label: 'Completed', color: 'var(--color-ok)' },
  { key: 'failed', label: 'Failed', color: 'var(--color-bad)' },
  { key: 'cancelled', label: 'Cancelled', color: 'var(--color-line-strong)' },
  { key: 'active', label: 'Queued or running', color: 'var(--color-accent)' },
] as const

function Card({ icon, title, action, children, className }: { icon: ReactNode; title: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn('rounded-2xl border border-line bg-panel p-5', className)}>
      <header className="mb-4 flex items-center gap-3">
        <span className="grid size-8 place-items-center rounded-lg bg-accent/10 text-accent [&_svg]:size-4">{icon}</span>
        <h2 className="flex-1 text-[14px] font-semibold">{title}</h2>
        {action}
      </header>
      {children}
    </section>
  )
}

function PeriodSelect({ value, onChange }: { value: Period; onChange: (p: Period) => void }) {
  return (
    <select aria-label="Period" value={value} onChange={(e) => onChange(Number(e.target.value) as Period)}
      className="h-8 rounded-full border border-line bg-panel px-3 text-[12px] text-dim hover:border-line-strong">
      {Object.entries(PERIODS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
    </select>
  )
}

function Delta({ now, before, unit = '%' }: { now: number; before: number; unit?: string }) {
  if (!before && !now) return null
  const up = now >= before
  const text = before ? `${Math.abs(((now - before) / before) * 100).toFixed(0)}${unit}` : 'new'
  return (
    <span className={cn('inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 text-[12px] font-medium', up ? 'bg-ok/10 text-ok' : 'bg-bad/10 text-bad')}>
      {before ? (up ? <ArrowUp className="size-3" /> : <ArrowDown className="size-3" />) : null}{text}
    </span>
  )
}

function StatRow({ items }: { items: [string, string][] }) {
  return (
    <div className="mt-4 grid grid-cols-3 gap-3 border-t border-line pt-4">
      {items.map(([v, l]) => <div key={l}><p className="tabular text-lg font-semibold leading-6">{v}</p><p className="text-[12px] text-faint">{l}</p></div>)}
    </div>
  )
}

function seconds(e: Experiment) {
  return e.started_at && e.finished_at ? (new Date(e.finished_at).getTime() - new Date(e.started_at).getTime()) / 1000 : null
}

function human(s: number | null) {
  if (s == null) return '—'
  return s < 60 ? `${s.toFixed(0)}s` : s < 3600 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`
}

function RunsCard({ runs }: { runs: Experiment[] }) {
  const [period, setPeriod] = useState<Period>(30)
  const [now] = useState(() => Date.now())
  const inRange = (e: Experiment, from: number, to: number) => { const t = new Date(e.created_at).getTime(); return t >= from && t < to }
  const cur = runs.filter((e) => inRange(e, now - period * DAY, now + DAY))
  const prev = runs.filter((e) => inRange(e, now - 2 * period * DAY, now - period * DAY))
  const daily = useMemo(() => {
    const start = new Date(now - (period - 1) * DAY); start.setHours(0, 0, 0, 0)
    const days = Array.from({ length: period }, (_, i) => ({ t: start.getTime() + i * DAY, runs: 0, completed: 0 }))
    cur.forEach((e) => {
      const i = Math.floor((new Date(e.created_at).getTime() - start.getTime()) / DAY)
      if (days[i]) { days[i].runs++; if (e.status === 'completed') days[i].completed++ }
    })
    return days
  }, [cur, period, now])
  const done = cur.filter((e) => e.status === 'completed').length
  const failed = cur.filter((e) => e.status === 'failed').length
  const durations = cur.map(seconds).filter((s): s is number => s != null).sort((a, b) => a - b)
  const median = durations.length ? durations[Math.floor(durations.length / 2)] : null
  return (
    <Card icon={<FlaskConical />} title="Training runs" action={<PeriodSelect value={period} onChange={setPeriod} />} className="xl:col-span-2">
      <div className="flex items-baseline gap-3">
        <span className="tabular text-4xl font-semibold tracking-[-0.02em]">{cur.length}</span>
        <span className="text-[13px] text-dim">runs</span>
        <Delta now={cur.length} before={prev.length} />
        <span className="text-[12px] text-faint">vs the {period} days before</span>
      </div>
      <div className="mt-3 h-44">
        <ResponsiveContainer>
          <AreaChart data={daily} margin={{ top: 8, right: 8, bottom: 0, left: -20 }}>
            <defs>
              <linearGradient id="runsFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--color-chart-1)" stopOpacity={0.25} />
                <stop offset="100%" stopColor="var(--color-chart-1)" stopOpacity={0} />
              </linearGradient>
            </defs>
            <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(t) => new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
              stroke="var(--color-chart-track)" tick={{ fill: 'var(--color-text-tertiary)', fontSize: 11 }} tickLine={false} minTickGap={40} />
            <YAxis allowDecimals={false} stroke="transparent" tick={{ fill: 'var(--color-text-tertiary)', fontSize: 11 }} width={40} />
            <Tooltip cursor={{ stroke: 'var(--color-chart-cursor)', strokeDasharray: '3 3' }}
              contentStyle={{ background: 'var(--color-raised)', border: '1px solid var(--color-line)', borderRadius: 12, fontSize: 12, boxShadow: '0 8px 24px rgb(0 0 0 / .12)' }}
              labelFormatter={(t) => new Date(Number(t)).toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' })}
              formatter={(v, n) => [v, n === 'runs' ? 'Runs started' : 'Completed']} />
            <Area type="monotone" dataKey="runs" stroke="var(--color-chart-1)" strokeWidth={2} fill="url(#runsFill)" activeDot={{ r: 5, strokeWidth: 2, stroke: 'var(--color-panel)' }} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <StatRow items={[
        [done + failed ? `${Math.round((done / (done + failed)) * 100)}%` : '—', 'Success rate'],
        [human(median), 'Median run time'],
        [String(cur.filter((e) => ['pending', 'queued', 'preparing', 'running'].includes(e.status)).length), 'Active now'],
      ]} />
    </Card>
  )
}

function OutcomesCard({ runs }: { runs: Experiment[] }) {
  const counts = OUTCOMES.map((o) => ({ ...o, n: runs.filter((e) => (o.key === 'active' ? ['pending', 'queued', 'preparing', 'running', 'paused'].includes(e.status) : e.status === o.key)).length }))
  const total = counts.reduce((a, c) => a + c.n, 0)
  const ok = counts[0].n, bad = counts[1].n
  return (
    <Card icon={<PieIcon />} title="Run outcomes">
      {total === 0 ? <p className="py-10 text-center text-[13px] text-faint">No runs yet</p> : (
        <div className="flex items-center gap-5">
          <div className="relative size-40 shrink-0">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={counts.filter((c) => c.n)} dataKey="n" nameKey="label" innerRadius="70%" outerRadius="100%" paddingAngle={2} stroke="var(--color-panel)" strokeWidth={2} isAnimationActive={false}>
                  {counts.filter((c) => c.n).map((c) => <Cell key={c.key} fill={c.color} />)}
                </Pie>
                <Tooltip contentStyle={{ background: 'var(--color-raised)', border: '1px solid var(--color-line)', borderRadius: 12, fontSize: 12 }} formatter={(v) => [`${v} runs`]} />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
              <div><p className="tabular text-2xl font-semibold">{ok + bad ? `${Math.round((ok / (ok + bad)) * 100)}%` : '—'}</p><p className="text-[11px] text-faint">succeeded</p></div>
            </div>
          </div>
          <ul className="flex-1 space-y-2 text-[13px]">
            {counts.map((c) => (
              <li key={c.key} className="flex items-center gap-2">
                <i className="size-2.5 rounded-full" style={{ background: c.color }} />
                <span className="flex-1 text-dim">{c.label}</span>
                <span className="tabular font-medium">{c.n}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <StatRow items={[[String(total), 'All runs'], [String(ok), 'Completed'], [String(bad), 'Failed']]} />
    </Card>
  )
}

function EnginesCard({ runs }: { runs: Experiment[] }) {
  const rows = Object.entries(ENGINE).map(([k, label]) => ({ label, n: runs.filter((e) => e.framework === k).length }))
  const max = Math.max(1, ...rows.map((r) => r.n))
  return (
    <Card icon={<Layers />} title="Runs by engine">
      <ul className="space-y-4">
        {rows.map((r) => (
          <li key={r.label}>
            <div className="mb-1.5 flex justify-between text-[13px]"><span className="text-dim">{r.label}</span><span className="tabular font-medium">{r.n}</span></div>
            <div className="h-2 rounded-full bg-accent/10"><div className="h-2 rounded-full bg-accent" style={{ width: `${(r.n / max) * 100}%` }} /></div>
          </li>
        ))}
      </ul>
    </Card>
  )
}

function DataCard() {
  const { workspace } = useSession()
  const ov = useQuery({ queryKey: ['overview', workspace.id], queryFn: () => api.overview(workspace.id) }).data
  const ds = useQuery({ queryKey: ['workspace-datasets', workspace.id], queryFn: () => api.workspaceDatasets(workspace.id) }).data ?? []
  const byFormat = Object.entries(ds.reduce<Record<string, number>>((a, d) => { a[d.format] = (a[d.format] ?? 0) + (d.versions.at(-1)?.size_bytes ?? 0); return a }, {}))
    .sort((a, b) => b[1] - a[1]).slice(0, 4)
  const total = byFormat.reduce((a, [, b]) => a + b, 0) || 1
  return (
    <Card icon={<Database />} title="Data" action={<Link to="/datasets" className="text-[12px] font-medium text-accent hover:underline">View all</Link>}>
      <div className="flex items-baseline gap-2"><span className="tabular text-4xl font-semibold tracking-[-0.02em]">{ov ? formatBytes(ov.dataset_bytes) : '—'}</span><span className="text-[13px] text-dim">stored</span></div>
      <ul className="mt-4 space-y-3">
        {byFormat.map(([f, b]) => (
          <li key={f}>
            <div className="mb-1 flex justify-between text-[13px]"><span className="uppercase text-dim">{f}</span><span className="tabular">{formatBytes(b)}</span></div>
            <div className="h-2 rounded-full bg-chart-3/15"><div className="h-2 rounded-full bg-chart-3" style={{ width: `${(b / total) * 100}%` }} /></div>
          </li>
        ))}
      </ul>
      <StatRow items={[[String(ov?.datasets ?? '—'), 'Datasets'], [String(ov?.active_projects ?? '—'), 'Projects'], [String(ov?.members ?? '—'), 'Members']]} />
    </Card>
  )
}

function BestRunsCard({ runs, names }: { runs: Experiment[]; names: Record<string, string> }) {
  const recent = runs.filter((e) => e.framework !== 'python').slice(0, 6)
  return (
    <Card icon={<Trophy />} title="Recent runs" action={<Link to="/experiments" className="text-[12px] font-medium text-accent hover:underline">View all</Link>}>
      {!recent.length ? <p className="py-8 text-center text-[13px] text-faint">Runs you start show up here</p> : (
        <ul className="space-y-3">
          {recent.map((e) => {
            const h = headline(e)
            return (
              <li key={e.id}>
                <Link to={`/experiments/${e.id}`} className="flex items-center gap-3 rounded-xl p-1 hover:bg-hover/60">
                  <span className="grid size-9 shrink-0 place-items-center rounded-full bg-hover text-dim"><Boxes className="size-4" /></span>
                  <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{e.name}</span><span className="block truncate text-[12px] text-faint">{names[e.project_id] ?? 'Project'}, {timeAgo(e.created_at)}</span></span>
                  <span className="text-right">
                    <span className="tabular block text-[13px] font-semibold">{h ? fmt(h[1]) : '—'}</span>
                    <StatusPill status={e.status} />
                  </span>
                </Link>
              </li>
            )
          })}
        </ul>
      )}
    </Card>
  )
}

export function OverviewPage() {
  const { workspace, user } = useSession()
  const [newProject, setNewProject] = useState(false)
  const projects = useQuery({ queryKey: ['projects', workspace.id], queryFn: () => api.projects(workspace.id) })
  const runs = useQuery({ queryKey: ['experiments', 'ws', workspace.id], queryFn: () => api.workspaceExperiments(workspace.id), refetchInterval: 15000 })
  const names = Object.fromEntries((projects.data ?? []).map((p) => [p.id, p.name]))
  const all = runs.data ?? []
  return (
    <>
      <PageHeader title={`Good to see you, ${user.name.split(' ')[0]}`} crumbs={workspace.name}
        actions={<Button variant="primary" onClick={() => setNewProject(true)}><Plus />New project</Button>} />
      <div className="space-y-5 bg-canvas px-4 py-6 sm:px-8">
        <HardwareCards />
        <HardwareDetails />
        <div className="grid gap-5 xl:grid-cols-3 [&>*]:min-w-0">
          <RunsCard runs={all} />
          <OutcomesCard runs={all} />
          <EnginesCard runs={all} />
          <DataCard />
          <BestRunsCard runs={all} names={names} />
        </div>
        <Card icon={<FolderKanban />} title="Projects" action={<Link to="/projects" className="text-[12px] font-medium text-accent hover:underline">View all</Link>}>
          {projects.data?.length ? (
            <ul className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">
              {projects.data.slice(0, 6).map((p) => (
                <li key={p.id}>
                  <Link to={`/projects/${p.id}`} className="flex items-center gap-3 rounded-2xl border border-line p-3 hover:border-line-strong">
                    <span className="size-2.5 shrink-0 rounded-full" style={{ background: CATEGORY_COLOR[p.category] }} />
                    <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{p.name}</span><span className="block text-[12px] text-faint">{CATEGORY_LABEL[p.category]}</span></span>
                    <span className="text-[11px] text-faint">{timeAgo(p.updated_at)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <Empty icon={<FolderKanban />} title="No projects yet">
              A project holds the datasets, models and experiments for one problem.
              <div className="mt-3"><Button size="sm" variant="primary" onClick={() => setNewProject(true)}>Create a project</Button></div>
            </Empty>
          )}
        </Card>
      </div>
      <ProjectDialog open={newProject} onOpenChange={setNewProject} />
    </>
  )
}
