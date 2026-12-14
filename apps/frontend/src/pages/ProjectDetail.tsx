import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, Database, Loader2, Plus, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { Tab, TabList, Tabs } from '@/components/base/tabs/tabs'
import { HubPicker, SourceTag } from '@/components/HubPicker'
import { ImportDialog } from '@/components/ImportDialog'
import { REFRESH_CHOICES } from '@/components/RemoteSourceForm'
import { TypeBar } from '@/components/TypeBar'
import { Button } from '@/components/ui/button'
import { Dialog } from '@/components/ui/dialog'
import { Field, Input, Textarea } from '@/components/ui/input'
import { Badge, Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, CATEGORY_COLOR, CATEGORY_LABEL, type HubItem, type ImportJob, type Project } from '@/lib/api'
import { cn, formatBytes, formatCount, timeAgo } from '@/lib/utils'
import { EdaTab } from './project/EdaTab'
import { FineTuneTab } from './project/FineTuneTab'
import { ModelTab } from './project/ModelTab'
import { PreprocessTab } from './project/PreprocessTab'
import { DeployTab } from './project/DeployTab'
import { NextStepCard, ResultsPanel, StepTab } from './project/Pipeline'
import { STEP_IDS, STEP_LABEL, type Progress, useProjectProgress } from './project/progress'
import { EvaluationTab, ExperimentsTab, TrainingTab } from './project/RunsTabs'

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'data', label: 'Data' },
  { id: 'eda', label: 'EDA' },
  { id: 'preprocessing', label: 'Preprocessing' },
  { id: 'model', label: 'Model selection' },
  { id: 'finetune', label: 'Fine-tuning' },
  { id: 'training', label: 'Training' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'deploy', label: 'Deploy' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'settings', label: 'Settings' },
] as const
type Tab = (typeof TABS)[number]['id']

/** Fine-tuning is for language models: it shows in LLM fine-tuning and custom projects only. */
const tabsFor = (category: Project['category']) =>
  TABS.filter((t) => t.id !== 'finetune' || category === 'llm_finetuning' || category === 'custom')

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
      <div className="flex items-center justify-between">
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
        <div className="overflow-hidden rounded-lg border border-line">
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

function OverviewTab({ project, progress }: { project: Project; progress: Progress }) {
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
        <NextStepCard project={project} progress={progress} />
        <ResultsPanel project={project} progress={progress} />
        <Panel title="About">
          <p className={cn('px-4 py-3', project.description ? '' : 'text-faint')}>{project.description || 'No description yet. Add one in Settings.'}</p>
        </Panel>
        {project.category !== 'classic_ml' && (
          <Panel title="Base model" action={<span className="text-[11px] text-faint">Downloads arrive with fine-tuning</span>}>
            <div className="space-y-2 px-4 py-4">
              <HubPicker kind="models" value={saved} onChange={(m) => save.mutate(m)} placeholder="Choose a model from Hugging Face or Kaggle" />
              {saved?.gated && <p className="text-xs text-sun">This model is gated. Downloading it will need a Hugging Face token or accepted terms on Kaggle.</p>}
              <ErrorText error={save.error} />
            </div>
          </Panel>
        )}
      </div>
      <Panel title="At a glance">
        <dl className="divide-y divide-line text-[13px]">
          {[
            ['Kind', CATEGORY_LABEL[project.category]],
            ['Datasets', String(datasets.data?.length ?? '—')],
            ['Rows across datasets', formatCount(totalRows)],
            ['Runs', progress.ready ? formatCount(progress.runs.length) : '—'],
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
  const q = useQuery({ queryKey: ['project', id], queryFn: () => api.project(id) })
  if (q.isError) return <div className="p-8"><Empty title="Project not found">It may have been deleted, or you don't have access.</Empty></div>
  if (!q.data) return null
  return <ProjectView p={q.data} tab={tab} />
}

function ProjectView({ p, tab }: { p: Project; tab: string }) {
  const nav = useNavigate()
  const progress = useProjectProgress(p)
  const tabs = tabsFor(p.category)
  const current = (tabs.find((t) => t.id === tab)?.id ?? 'overview') as Tab
  return (
    <>
      <PageHeader
        crumbs={<Link to="/projects" className="hover:text-fg">Projects</Link>}
        title={
          <span className="flex items-center gap-3">
            {p.name}
            <Badge color={CATEGORY_COLOR[p.category]}>{CATEGORY_LABEL[p.category]}</Badge>
            {p.status === 'archived' && <Badge>Archived</Badge>}
          </span>
        }
      >
        <Tabs selectedKey={current} onSelectionChange={(k) => nav(`/projects/${p.id}/${String(k)}`)} className="-mb-px">
          <TabList aria-label="Project" className="gap-0 overflow-x-auto">
            {tabs.map((t, i) => {
              const step = STEP_IDS.indexOf(t.id)
              if (step >= 0) {
                const n = tabs.slice(0, i + 1).filter((x) => STEP_IDS.includes(x.id)).length
                return (
                  <Tab key={t.id} id={t.id} aria-label={`Step ${n}: ${STEP_LABEL[t.id]}, ${progress.status[t.id].detail}`} className="pe-3">
                    <StepTab n={n} label={STEP_LABEL[t.id]} status={progress.status[t.id]} selected={current === t.id} last={!tabs.slice(i + 1).some((x) => STEP_IDS.includes(x.id))} />
                  </Tab>
                )
              }
              return (
                <Tab key={t.id} id={t.id} className={t.id === 'overview' ? 'me-2' : t.id === 'experiments' ? 'ms-auto' : undefined}>{t.label}</Tab>
              )
            })}
          </TabList>
        </Tabs>
      </PageHeader>
      <div className="px-4 py-6 sm:px-8">
        {current === 'overview' && <OverviewTab project={p} progress={progress} />}
        {current === 'data' && <DataTab project={p} />}
        {current === 'eda' && <EdaTab project={p} />}
        {current === 'preprocessing' && <PreprocessTab project={p} />}
        {current === 'model' && <ModelTab project={p} />}
        {current === 'finetune' && <FineTuneTab project={p} />}
        {current === 'training' && <TrainingTab project={p} />}
        {current === 'evaluation' && <EvaluationTab project={p} />}
        {current === 'deploy' && <DeployTab project={p} />}
        {current === 'experiments' && <ExperimentsTab project={p} />}
        {current === 'settings' && <SettingsTab project={p} />}
      </div>
    </>
  )
}

