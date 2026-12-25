import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, Database, Loader2, Plus, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { Navigate, useSearchParams } from 'react-router'
import { Tab, TabList, Tabs } from '@/components/base/tabs/tabs'
import { Selection } from '@/lib/selection'
import { accepts, flows, flowOf, projectSections, runFlow, stageName, workflows, type Flow } from '@/lib/workflows'
import { Release } from '@/pages/project/Release'
import { HubPicker, SourceTag } from '@/components/HubPicker'
import { ImportDialog } from '@/components/ImportDialog'
import { REFRESH_CHOICES } from '@/components/RemoteSourceForm'
import { TypeBar } from '@/components/TypeBar'
import { Button } from '@/components/ui/button'
import { Dialog } from '@/components/ui/dialog'
import { Field, Input, Select, Textarea } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, CATEGORY_LABEL, type HubItem, type ImportJob, type Project } from '@/lib/api'
import { cn, formatBytes, formatCount, timeAgo } from '@/lib/utils'
import { EdaTab } from './project/EdaTab'
import { FineTuneTab } from './project/FineTuneTab'
import { ModelTab } from './project/ModelTab'
import { PreprocessTab } from './project/PreprocessTab'
import { DeployTab } from './project/DeployTab'
import { ResultsPanel } from './project/Pipeline'
import { useProjectProgress } from './project/progress'
import { EvaluationTab, ExperimentsTab, TrainingTab } from './project/RunsTabs'

/** Links, databases and S3 files: refresh now, or change how often they refresh. */
function SourcesPanel({ jobs, projectId }: { jobs: ImportJob[]; projectId: string }) {
  const qc = useQueryClient()
  const refresh = () => qc.invalidateQueries({ queryKey: ['imports', projectId] })
  const run = useMutation({ mutationFn: api.runImport, onSuccess: refresh })
  const schedule = useMutation({ mutationFn: ({ id, h }: { id: string; h: number | null }) => api.scheduleImport(id, h), onSuccess: refresh })
  return (
    <Panel title="Connected sources">
      <ul className="divide-y divide-line">
        {jobs.map((j) => (
          <li key={j.id} className="flex flex-wrap items-center gap-3 px-4 py-2.5">
            <SourceTag source={j.source} />
            <span className="min-w-0 flex-1 truncate" title={j.ref}>{j.source === 'sql' ? `${j.options.name ?? 'query'} · ${j.ref}` : j.ref}</span>
            <span className="text-xs text-faint">
              {j.last_refresh_at ? `Last ${timeAgo(j.last_refresh_at)}` : ''}
              {j.next_refresh_at ? ` · next ${new Date(j.next_refresh_at).toLocaleString()}` : ''}
            </span>
            <select aria-label="Refresh schedule" value={String(j.refresh_hours ?? '')}
              onChange={(e) => schedule.mutate({ id: j.id, h: e.target.value ? Number(e.target.value) : null })}
              className="h-7 rounded-md border border-line bg-canvas px-2 text-xs">
              {REFRESH_CHOICES.map((c) => <option key={c.label} value={c.hours ?? ''}>{c.hours ? c.label : 'No schedule'}</option>)}
            </select>
            <Button size="sm" onClick={() => run.mutate(j.id)} disabled={j.status === 'queued' || j.status === 'running' || run.isPending}>
              <RefreshCw />Refresh now
            </Button>
          </li>
        ))}
      </ul>
    </Panel>
  )
}

function DataTab({ project }: { project: Project }) {
  const [open, setOpen] = useState(false)
  const qc = useQueryClient()
  const datasets = useQuery({ queryKey: ['datasets', project.id], queryFn: () => api.datasets(project.id) })
  const imports = useQuery({
    queryKey: ['imports', project.id],
    queryFn: () => api.imports(project.id),
    refetchInterval: (q) => (q.state.data?.some((j) => j.status === 'queued' || j.status === 'running') ? 1500 : false),
  })
  const active = imports.data?.filter((j) => j.status === 'queued' || j.status === 'running') ?? []
  const recentFailed = imports.data?.filter((j) => j.status === 'failed').slice(0, 3) ?? []
  const scheduled = imports.data?.filter((j) => j.refresh_hours || ((j.source === 'url' || j.source === 'sql' || j.source === 's3') && j.status === 'completed')) ?? []
  const activeCount = active.length
  useEffect(() => {
    // When an import finishes, refresh the dataset list.
    qc.invalidateQueries({ queryKey: ['datasets', project.id] })
  }, [activeCount, project.id, qc])

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-dim">Upload a file, pick one from Hugging Face or Kaggle, or connect a link, a database or S3.</p>
        <Button variant="primary" onClick={() => setOpen(true)}><Plus />Add dataset</Button>
      </div>

      {(active.length > 0 || recentFailed.length > 0) && (
        <Panel title="Imports">
          <ul className="divide-y divide-line">
            {[...active, ...recentFailed].map((j) => (
              <li key={j.id} className="flex items-center gap-3 px-4 py-2.5">
                {j.status === 'failed' ? <AlertCircle className="size-4 text-bad" /> : <Loader2 className="size-4 animate-spin text-accent" />}
                <SourceTag source={j.source} />
                <span className="min-w-0 flex-1 truncate">{j.ref}</span>
                <span className={cn('max-w-[50%] truncate text-xs', j.status === 'failed' ? 'text-bad' : 'text-dim')} title={j.message}>
                  {j.message}{j.status === 'running' && j.bytes_done > 0 && ` · ${formatBytes(j.bytes_done)}`}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      )}

      {scheduled.length > 0 && <SourcesPanel jobs={scheduled} projectId={project.id} />}

      {datasets.data?.length ? (
        <div className="overflow-x-auto rounded-lg border border-line">
          <table className="w-full text-left">
            <thead className="bg-panel text-xs text-dim">
              <tr>
                <th className="px-4 py-2 font-medium">Dataset</th>
                <th className="w-40 px-4 py-2 font-medium">Columns</th>
                <th className="px-4 py-2 text-right font-medium">Rows</th>
                <th className="px-4 py-2 text-right font-medium">Size</th>
                <th className="px-4 py-2 text-right font-medium">Version</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {datasets.data.map((d) => {
                const v = d.versions.at(-1)!
                return (
                  <tr key={d.id} className="hover:bg-hover/40">
                    <td className="px-4 py-2.5">
                      <Link to={`/datasets/${d.id}`} className="font-medium hover:underline">{d.name}</Link>
                      <span className="ml-2 text-[11px] text-faint">{d.format.toUpperCase()}</span>
                      {v.profile.source && <span className="ml-2"><SourceTag source={v.profile.source.type} /></span>}
                    </td>
                    <td className="px-4 py-2.5">
                      {v.profile.columns ? (
                        <div className="flex items-center gap-2"><TypeBar profile={v.profile} /><span className="tabular text-xs text-dim">{v.profile.columns.length}</span></div>
                      ) : v.profile.classes ? (
                        <span className="text-xs text-dim">{Object.keys(v.profile.classes).length} classes</span>
                      ) : <span className="text-xs text-faint">Text</span>}
                    </td>
                    <td className="tabular px-4 py-2.5 text-right text-dim">{formatCount(v.row_count)}</td>
                    <td className="tabular px-4 py-2.5 text-right text-dim">{formatBytes(v.size_bytes)}</td>
                    <td className="px-4 py-2.5 text-right text-xs text-faint">v{v.version} · {timeAgo(v.created_at)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      ) : datasets.isSuccess && !active.length ? (
        <Panel><Empty icon={<Database />} title="No datasets in this project">Add one to explore and train on it.</Empty></Panel>
      ) : null}
      <ImportDialog projectId={project.id} open={open} onOpenChange={setOpen} />
    </div>
  )
}

function OverviewTab({ project }: { project: Project }) {
  const progress = useProjectProgress(project)
  const qc = useQueryClient()
  const saved = (project.settings.base_model as HubItem | undefined) ?? null
  const save = useMutation({
    mutationFn: (m: HubItem) => api.updateProject(project.id, { settings: { ...project.settings, base_model: m } }),
    onSuccess: (p) => qc.setQueryData(['project', project.id], p),
  })
  const datasets = useQuery({ queryKey: ['datasets', project.id], queryFn: () => api.datasets(project.id) })
  const totalRows = datasets.data?.reduce((n, d) => n + (d.versions.at(-1)?.row_count ?? 0), 0) ?? 0
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
      <div className="space-y-6">
        <ResultsPanel project={project} progress={progress} />
        <Panel title="About">
          <p className={cn('px-4 py-3', project.description ? '' : 'text-faint')}>{project.description || 'No description yet. Add one in Settings.'}</p>
        </Panel>
        {['llm_finetuning', 'custom'].includes(project.category) && <Panel title="Base model"  action={<span className="text-[11px] text-faint">Downloads arrive with fine-tuning</span>}>
          <div className="space-y-2 px-4 py-4">
            <HubPicker kind="models" value={saved} onChange={(m) => save.mutate(m)} placeholder="Choose a model from Hugging Face or Kaggle" />
            {saved?.gated && <p className="text-xs text-sun">This model is gated. Downloading it will need a Hugging Face token or accepted terms on Kaggle.</p>}
            <ErrorText error={save.error} />
          </div>
        </Panel>}
      </div>
      <Panel title="At a glance">
        <dl className="divide-y divide-line text-[13px]">
          {[
            ['Kind', CATEGORY_LABEL[project.category]],
            ['Datasets', String(datasets.data?.length ?? '—')],
            ['Rows across datasets', formatCount(totalRows)],
            ['Created', new Date(project.created_at).toLocaleDateString()],
            ['Last updated', timeAgo(project.updated_at)],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between px-4 py-2.5"><dt className="text-dim">{k}</dt><dd className="tabular">{v}</dd></div>
          ))}
        </dl>
      </Panel>
    </div>
  )
}

function SettingsTab({ project }: { project: Project }) {
  const qc = useQueryClient()
  const nav = useNavigate()
  const [name, setName] = useState(project.name)
  const [description, setDescription] = useState(project.description)
  const [confirm, setConfirm] = useState(false)
  const [typed, setTyped] = useState('')
  const refresh = (p?: Project) => {
    if (p) qc.setQueryData(['project', project.id], p)
    qc.invalidateQueries({ queryKey: ['projects'] })
    qc.invalidateQueries({ queryKey: ['overview'] })
  }
  const save = useMutation({ mutationFn: () => api.updateProject(project.id, { name, description }), onSuccess: refresh })
  const archive = useMutation({ mutationFn: () => (project.status === 'active' ? api.archiveProject(project.id) : api.unarchiveProject(project.id)), onSuccess: refresh })
  const duplicate = useMutation({ mutationFn: () => api.duplicateProject(project.id), onSuccess: (p) => { refresh(); nav(`/projects/${p.id}`) } })
  const remove = useMutation({ mutationFn: () => api.deleteProject(project.id), onSuccess: () => { refresh(); nav('/projects') } })

  return (
    <div className="max-w-2xl space-y-6">
      <Panel title="General">
        <form className="space-y-4 p-4" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
          <Field label="Name"><Input value={name} onChange={(e) => setName(e.target.value)} required maxLength={120} /></Field>
          <Field label="Description"><Textarea value={description} onChange={(e) => setDescription(e.target.value)} /></Field>
          <ErrorText error={save.error} />
          <Button variant="primary" disabled={save.isPending}>{save.isSuccess && !save.isPending ? 'Saved' : 'Save changes'}</Button>
        </form>
      </Panel>
      <Panel title="Manage">
        <div className="divide-y divide-line">
          <div className="flex items-center justify-between gap-4 px-4 py-3">
            <div><p className="font-medium">Duplicate project</p><p className="text-xs text-dim">Copies settings and the latest version of each dataset.</p></div>
            <Button onClick={() => duplicate.mutate()} disabled={duplicate.isPending}>Duplicate</Button>
          </div>
          <div className="flex items-center justify-between gap-4 px-4 py-3">
            <div><p className="font-medium">{project.status === 'active' ? 'Archive project' : 'Restore project'}</p><p className="text-xs text-dim">{project.status === 'active' ? 'Hides it from lists. Nothing is deleted.' : 'Shows it in project lists again.'}</p></div>
            <Button onClick={() => archive.mutate()} disabled={archive.isPending}>{project.status === 'active' ? 'Archive' : 'Restore'}</Button>
          </div>
          <div className="flex items-center justify-between gap-4 px-4 py-3">
            <div><p className="font-medium text-bad">Delete project</p><p className="text-xs text-dim">Permanently deletes the project and its dataset files from this server.</p></div>
            <Button variant="danger" onClick={() => setConfirm(true)}>Delete</Button>
          </div>
        </div>
      </Panel>
      <Dialog open={confirm} onOpenChange={setConfirm} title={`Delete ${project.name}?`} description="This can't be undone. Dataset files are removed from disk.">
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); remove.mutate() }}>
          <Field label={`Type ${project.name} to confirm`}><Input value={typed} onChange={(e) => setTyped(e.target.value)} autoFocus /></Field>
          <ErrorText error={remove.error} />
          <div className="flex justify-end gap-2">
            <Button type="button" variant="ghost" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button variant="danger" disabled={typed !== project.name || remove.isPending}>Delete project</Button>
          </div>
        </form>
      </Dialog>
    </div>
  )
}

export function ProjectDetailPage() {
  const { id = '', tab = 'overview' } = useParams()
  const [params] = useSearchParams()
  const q = useQuery({ queryKey: ['project', id], queryFn: () => api.project(id) })
  if (q.isError) return <div className="p-8"><Empty title="Project not found">It may have been deleted, or you don't have access.</Empty></div>
  const p = q.data
  if (!p) return null
  const choice = tab === 'finetune' ? 'finetune' : params.get('flow') || localStorage.getItem('flow:' + id)
  const flow = flowOf(p, choice)
  return <Workspace key={id + flow} p={p} flow={flow} tab={tab} />
}

function Workspace({ p, flow, tab }: { p: Project; flow: Flow; tab: string }) {
  const [params, setParams] = useSearchParams()
  const nav = useNavigate()
  const { label, start } = workflows[flow]
  const sections = projectSections(flow)
  const active = sections.find(section => section.views.includes(tab))
  const stages = sections.flatMap(section => section.views)
  const id = p.id
  const key = 'stage:' + id + ':' + flow
  const saved = localStorage.getItem(key) || ''
  const requested = params.get('dataset')
  const datasets = useQuery({ queryKey: ['datasets', id], queryFn: () => api.datasets(id) })
  const runs = useQuery({ queryKey: ['experiments', id], queryFn: () => api.experiments(id) })
  const dataset = requested || localStorage.getItem('dataset:' + id) || ''
  const compatible = datasets.data?.filter(d => accepts(flow, d.format)) ?? []
  const selected = compatible.find(d => d.id === dataset) ?? compatible[0]
  const index = stages.indexOf(tab)
  const resume = stages.includes(saved) && saved !== 'overview' ? saved : start
  const target = (stage: string) => `/projects/${id}/${stage}?flow=${flow}${dataset ? '&dataset=' + encodeURIComponent(dataset) : ''}`
  useEffect(() => {
    localStorage.setItem('flow:' + id, flow)
    if (index >= 0 && tab !== 'overview') localStorage.setItem(key, tab)
    if (requested) localStorage.setItem('dataset:' + id, requested)
  }, [id, flow, key, tab, index, requested])
  useEffect(() => { window.scrollTo(0, 0) }, [id, flow, tab])
  const select = (value: string) => {
    const next = new URLSearchParams(params)
    next.set('dataset', value)
    setParams(next, { replace: true })
  }
  if (params.has('resume')) return <Navigate replace to={target(resume)} />
  if (!active && tab !== 'settings')
    return <Navigate replace to={target('overview')} />
  const finished = runs.data?.filter(r => r.status === 'completed' && runFlow(r) === flow) ?? []
  const setup = ['base','format','finetune'].includes(tab)
  return <Selection.Provider value={{ id: selected?.id || dataset, select }}>
    <PageHeader crumbs={<span><Link to="/projects">Projects</Link> / <Link to={'/build/' + flow}>{label}</Link></span>}
      title={<span className="flex flex-wrap items-center gap-3">{p.name}{p.status === 'archived' && <Badge>Archived</Badge>}</span>}
      actions={<>
        <Link className="text-accent" to={'/code?project=' + id}>Code Studio</Link>
        <Link className={cn('rounded-lg px-3 py-2 hover:bg-hover', tab === 'settings' ? 'bg-hover text-fg' : 'text-dim')} to={target('settings')}>Settings</Link>
      </>}>
      <Tabs selectedKey={active?.label ?? 'Settings'} onSelectionChange={key => {
        const section = sections.find(s => s.label === key)
        if (section && section !== active) nav(target(section.views[0]))
      }} className="-mb-px max-sm:[&_[role=tablist]+span]:hidden">
        <TabList aria-label="Project" className="max-sm:grid max-sm:grid-cols-3 max-sm:pb-2">
          {sections.map(section => <Tab key={section.label} id={section.label} className="max-sm:justify-center max-sm:rounded-lg max-sm:px-1 max-sm:py-3 max-sm:data-[selected]:bg-accent/10">{section.label}</Tab>)}
        </TabList>
      </Tabs>
    </PageHeader>
    <div className="space-y-5 px-4 py-6 sm:px-8">
      {active && active.views.length > 1 && <nav aria-label={active.label + ' views'} className="flex flex-wrap items-center gap-1">
        {active.views.map(view => {
          const run = active.label === 'Models' && params.get('run')
          return <Link key={view} aria-current={tab === view ? 'page' : undefined}
            className={cn('rounded-lg px-3 py-2 text-body-2-medium', tab === view ? 'bg-accent/10 text-accent' : 'text-dim hover:bg-hover')}
            to={target(view) + (run ? '&run=' + encodeURIComponent(run) : '')}>{stageName(flow, view)}</Link>
        })}
      </nav>}
      {tab === 'overview' && <>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-body-medium">{workflows[flow].description}</p>
          <Link className="text-accent" to={target(resume)}>{saved ? 'Resume' : 'Start'} · {stageName(flow,resume)} →</Link>
        </div>
        <Panel title="How do you want to work?">
          <div className="grid gap-4 p-4 md:grid-cols-3">
            <Link className="text-accent" to={`/projects/${id}/data?flow=automl`}>Guided · AutoML<span className="block text-dim">Choose a target and compare algorithms.</span></Link>
            <div>
              <label htmlFor="choose-flow">Visual workflow</label>
              <Select id="choose-flow" value={flow} onChange={e => nav(`/projects/${id}?flow=${e.target.value}&resume=1`)}>
                {flows.map(f => <option key={f} value={f}>{workflows[f].label}</option>)}
              </Select>
            </div>
            <Link className="text-accent" to={'/code?project=' + id}>Code Studio<span className="block text-dim">Write and run Python with project data.</span></Link>
          </div>
        </Panel>
        <OverviewTab project={p} />
      </>}
      {tab === 'data' && <>
        {compatible.length > 0 && <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="active-data">Working dataset</label>
          <Select id="active-data" className="max-w-64" value={selected?.id} onChange={e => select(e.target.value)}>
            {compatible.map(d => <option key={d.id} value={d.id}>{d.name} · v{d.versions.at(-1)?.version}</option>)}
          </Select>
        </div>}
        {datasets.data?.length && !compatible.length ? <p className="text-sun">Add a compatible dataset for {label} or switch workflows in Overview.</p> : null}
        <DataTab project={p} />
      </>}
      {tab === 'eda' && <EdaTab project={p} />}
      {tab === 'preprocessing' && <PreprocessTab key={params.get('edit') || 'new'} project={p} flow={flow} edit={params.get('edit')} />}
      {['model', 'transform', 'preprocessing'].includes(tab) && <div hidden={tab === 'preprocessing'}>
        <ModelTab project={p} flow={flow} transform={tab === 'transform'} />
      </div>}
      {flow === 'finetune' && <div hidden={!setup}><FineTuneTab project={p} stage={tab} /></div>}
      {tab === 'training' && <TrainingTab project={p} setup={target(flow === 'finetune' ? 'finetune' : 'model')} />}
      {tab === 'evaluation' && <EvaluationTab project={p} completed={finished} />}
      {['test','playground','export'].includes(tab) && <Release stage={tab} runs={params.has('run') ? runs.data?.filter(r => r.status === 'completed' && (runFlow(r) === flow || r.id === params.get('run'))) ?? [] : finished} />}
      {tab === 'deploy' && <DeployTab project={p} run={params.get('run')} />}
      {tab === 'experiments' && <ExperimentsTab project={p} />}
      {tab === 'settings' && <SettingsTab project={p} />}
    </div>
  </Selection.Provider>
}
