import { python } from '@codemirror/lang-python'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import CodeMirror from '@uiw/react-codemirror'
import { ChevronDown, FileCode2, Play, Plus, Save, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { PageHeader } from '@/components/AppShell'
import { StatusPill } from '@/components/RunStatus'
import { ScriptOutput } from '@/components/ScriptOutput'
import { Button } from '@/components/ui/button'
import { Field, Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Script } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn, timeAgo } from '@/lib/utils'

function useDark() {
  return typeof document !== 'undefined' && document.documentElement.classList.contains('dark')
}

function Editor({ script, projectId }: { script: Script; projectId: string }) {
  const qc = useQueryClient()
  const [draft, setDraft] = useState(script)
  const [runId, setRunId] = useState<string | null>(null)
  const [showSettings, setShowSettings] = useState(false)
  const cat = useQuery({ queryKey: ['code-catalog'], queryFn: api.codeCatalog })
  const datasets = useQuery({ queryKey: ['datasets', projectId], queryFn: () => api.datasets(projectId) })
  const workers = useQuery({ queryKey: ['workers'], queryFn: api.workers, refetchInterval: 15000 })
  const runs = useQuery({ queryKey: ['script-runs', script.id], queryFn: () => api.scriptRuns(script.id), refetchInterval: 4000 })
  const dirty = JSON.stringify(draft) !== JSON.stringify(script)
  const save = useMutation({
    mutationFn: () => api.updateScript(script.id, draft),
    onSuccess: (s) => { qc.setQueryData(['scripts', projectId], (old: Script[] | undefined) => old?.map((x) => (x.id === s.id ? s : x))); setDraft(s) },
  })
  const run = useMutation({
    mutationFn: async () => { if (dirty) await save.mutateAsync(); return api.runScript(script.id) },
    onSuccess: (e) => { setRunId(e.id); qc.invalidateQueries({ queryKey: ['script-runs', script.id] }) },
  })
  const remove = useMutation({ mutationFn: () => api.deleteScript(script.id), onSuccess: () => qc.invalidateQueries({ queryKey: ['scripts', projectId] }) })
  const env = cat.data?.environments[draft.environment]
  const online = workers.data?.reachable && Object.values(workers.data.workers).some((qs) => env && qs.includes(env.queue))
  const shown = runId ?? runs.data?.[0]?.id ?? null
  const set = <K extends keyof Script>(k: K, v: Script[K]) => setDraft((d) => ({ ...d, [k]: v }))
  return (
    <div className="min-w-0 space-y-4">
      <Panel>
        <div className="flex flex-wrap items-center gap-2 border-b border-line px-3 py-2.5">
          <Input value={draft.name} onChange={(e) => set('name', e.target.value)} className="h-8 w-56 font-medium" aria-label="Script name" />
          <Select value={draft.environment} onChange={(e) => set('environment', e.target.value)} className="h-8 w-36" aria-label="Environment">
            {Object.keys(cat.data?.environments ?? {}).map((k) => <option key={k} value={k}>{k}</option>)}
          </Select>
          <button type="button" aria-expanded={showSettings} onClick={() => setShowSettings(!showSettings)} className="flex h-8 items-center gap-1 rounded-md px-2 text-[12px] text-dim outline-none hover:bg-hover hover:text-fg focus-visible:ring-2 focus-visible:ring-border-focus-ring">
            <ChevronDown className={cn('size-3.5 transition-transform motion-reduce:transition-none', !showSettings && '-rotate-90')} aria-hidden />
            Run settings
            <span className="text-faint">{draft.dataset_ids.length ? `${draft.dataset_ids.length} dataset${draft.dataset_ids.length > 1 ? 's' : ''}, ` : ''}{draft.timeout_s}s, {draft.memory_gb} GB{draft.packages?.length ? `, ${draft.packages.length} package${draft.packages.length > 1 ? 's' : ''}` : ''}</span>
          </button>
          <div className="ml-auto flex gap-2">
            <Button variant="ghost" size="icon" aria-label="Delete script" onClick={() => { if (confirm(`Delete ${script.name}? Its past runs stay.`)) remove.mutate() }}><Trash2 /></Button>
            <Button onClick={() => save.mutate()} disabled={!dirty || save.isPending}><Save />{dirty ? 'Save' : 'Saved'}</Button>
            <Button variant="primary" onClick={() => run.mutate()} disabled={run.isPending}><Play />Run</Button>
          </div>
        </div>
        {showSettings && (
          <div className="space-y-3 border-b border-line bg-canvas/60 px-3 py-3 text-[12px]">
            <div className="flex flex-wrap gap-3">
              <Field label="Time limit (s)"><Input type="number" value={draft.timeout_s} onChange={(e) => set('timeout_s', Number(e.target.value))} className="w-28" /></Field>
              <Field label="Memory limit (GB)"><Input type="number" step={0.5} value={draft.memory_gb} onChange={(e) => set('memory_gb', Number(e.target.value))} className="w-28" /></Field>
            </div>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="text-dim">Datasets</span>
              {datasets.data?.length ? datasets.data.map((d) => (
                <label key={d.id} className="flex items-center gap-1.5">
                  <input type="checkbox" checked={draft.dataset_ids.includes(d.id)}
                    onChange={(e) => set('dataset_ids', e.target.checked ? [...draft.dataset_ids, d.id] : draft.dataset_ids.filter((x) => x !== d.id))} />
                  {d.name}
                </label>
              )) : <span className="text-faint">None in this project</span>}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor={`pk-${script.id}`} className="text-dim">Extra packages</label>
              <PackagesInput id={`pk-${script.id}`} value={draft.packages ?? []} onChange={(v) => set('packages', v)} />
              <span className="text-faint">Separate with spaces. Prebuilt wheels from PyPI, installed before the run and cached for the next one.</span>
            </div>
          </div>
        )}
        <CodeMirror value={draft.code} onChange={(v) => set('code', v)} extensions={[python()]} theme={useDark() ? 'dark' : 'light'}
          minHeight="520px" maxHeight="72vh" basicSetup={{ tabSize: 4 }} className="text-[13px]" />
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-3 py-2 text-[11px] text-faint">
          <span>{env?.label}</span>
          <span className={online ? 'text-ok' : 'text-sun'}>{workers.data ? (online ? `${draft.environment} worker online` : `No ${draft.environment} worker online; runs wait in the queue`) : ''}</span>
        </div>
        <div className="px-3 pb-3"><ErrorText error={save.error ?? run.error ?? remove.error} /></div>
      </Panel>
      {shown && <ScriptOutput runId={shown} />}
      {!!runs.data?.length && (
        <Panel title="Runs">
          <ul className="divide-y divide-line">
            {runs.data.map((r) => (
              <li key={r.id} className={cn('flex items-center gap-3 px-4 py-2 text-[12px]', r.id === shown && 'bg-hover')}>
                <button className="flex-1 text-left hover:underline" onClick={() => setRunId(r.id)}>{timeAgo(r.created_at)}</button>
                <span className="text-dim">{r.algorithm}</span>
                {r.metrics?.duration_s != null && <span className="tabular text-dim">{r.metrics.duration_s}s</span>}
                <StatusPill status={r.status} />
                <Link to={`/experiments/${r.id}`} className="text-dim hover:text-fg">Details</Link>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  )
}

export function CodeStudioPage() {
  const { workspace } = useSession()
  const qc = useQueryClient()
  const [params, setParams] = useSearchParams()
  const projects = useQuery({ queryKey: ['projects', workspace.id, false], queryFn: () => api.projects(workspace.id) })
  const projectId = params.get('project') ?? projects.data?.[0]?.id ?? ''
  const scripts = useQuery({ queryKey: ['scripts', projectId], queryFn: () => api.scripts(projectId), enabled: !!projectId })
  const cat = useQuery({ queryKey: ['code-catalog'], queryFn: api.codeCatalog })
  const [showNew, setShowNew] = useState(false)
  const selected = scripts.data?.find((s) => s.id === params.get('script')) ?? scripts.data?.[0]
  const create = useMutation({
    mutationFn: (template: string) => {
      const t = cat.data!.templates[template]
      return api.createScript(projectId, { name: t.label, code: t.code, environment: t.environment, dataset_ids: [] })
    },
    onSuccess: (s) => { qc.invalidateQueries({ queryKey: ['scripts', projectId] }); setShowNew(false); setParams({ project: projectId, script: s.id }) },
  })
  const templates = Object.entries(cat.data?.templates ?? {})
  const picking = showNew || !selected
  return (
    <>
      <PageHeader title="Code Studio" crumbs="Python scripts that run on an engine worker, next to your data" />
      <div className="grid gap-5 px-4 py-6 sm:px-8 lg:grid-cols-[240px_minmax(0,1fr)]">
        <div className="space-y-4">
          <Field label="Project">
            <Select value={projectId} onChange={(e) => { setShowNew(false); setParams({ project: e.target.value }) }} className="w-full">
              {projects.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </Select>
          </Field>
          <Panel title="Scripts" action={<Button size="sm" variant="ghost" onClick={() => setShowNew(true)} disabled={!projectId}><Plus />New</Button>}>
            {scripts.data?.length ? (
              <ul className="py-1">
                {scripts.data.map((s) => {
                  const on = !picking && s.id === selected?.id
                  return (
                    <li key={s.id}>
                      <button onClick={() => { setShowNew(false); setParams({ project: projectId, script: s.id }) }} aria-current={on ? 'true' : undefined}
                        className={cn('flex w-full items-center gap-2 border-s-2 px-4 py-2 text-left text-[13px] hover:bg-hover', on ? 'border-accent bg-hover font-medium' : 'border-transparent')}>
                        <FileCode2 className="size-3.5 shrink-0 text-faint" /><span className="flex-1 truncate">{s.name}</span><span className="text-[11px] text-faint">{s.environment}</span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            ) : <p className="px-4 py-3 text-[12px] text-faint">No scripts yet.</p>}
          </Panel>
          <p className="text-[11px] leading-4 text-faint">
            Scripts run on an engine worker, never on the web server, with their own time and memory limits and without the server's passwords.
            In a script, <code className="font-mono">import kerniq</code> gives you <code className="font-mono">load_dataset()</code>, <code className="font-mono">log_metric()</code> and <code className="font-mono">output_path()</code>.
          </p>
        </div>
        {picking ? (
          <Panel title={projectId ? 'Start a script from a template' : 'Create a project first'} action={selected && <Button size="sm" variant="ghost" onClick={() => setShowNew(false)}>Cancel</Button>}>
            {projectId ? (
              <div className="grid gap-3 p-4 sm:grid-cols-2 xl:grid-cols-3">
                {templates.map(([k, t]) => (
                  <button key={k} type="button" disabled={create.isPending} onClick={() => create.mutate(k)}
                    className="group flex min-h-32 flex-col rounded-xl border border-line p-4 text-left outline-none transition-colors hover:border-accent/60 hover:bg-accent/5 focus-visible:ring-2 focus-visible:ring-border-focus-ring disabled:opacity-60">
                    <span className="flex items-center gap-2 text-[14px] font-semibold"><FileCode2 className="size-4 text-accent" aria-hidden />{t.label}</span>
                    <pre className="mt-2 line-clamp-3 flex-1 overflow-hidden font-mono text-[11px] leading-4 text-faint">{t.code.split('\n').filter((l) => l.trim() && !l.startsWith('import') && !l.startsWith('from')).slice(0, 3).join('\n')}</pre>
                    <span className="mt-2 text-[11px] text-dim">{t.environment}</span>
                  </button>
                ))}
              </div>
            ) : <Empty icon={<FileCode2 />} title="No project yet">Scripts live in a project, next to its datasets. <Link to="/projects" className="text-accent hover:underline">Create a project</Link> first.</Empty>}
            <div className="px-4 pb-3"><ErrorText error={create.error} /></div>
          </Panel>
        ) : <Editor key={selected.id} script={selected} projectId={projectId} />}
      </div>
    </>
  )
}

/** Requirements separated by spaces or new lines; keeps what is typed while it is being typed. */
function PackagesInput({ id, value, onChange }: { id: string; value: string[]; onChange: (v: string[]) => void }) {
  const [text, setText] = useState(value.join(' '))
  useEffect(() => { if (text.split(/\s+/).filter(Boolean).join(' ') !== value.join(' ')) setText(value.join(' ')) }, [value.join(' ')]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Input id={id} className="h-7 min-w-64 flex-1 font-mono text-[12px]" placeholder="tabulate==0.9.0 scikit-image>=0.24,<0.26" value={text}
      onChange={(e) => { setText(e.target.value); onChange(e.target.value.split(/\s+/).filter(Boolean)) }} />
  )
}
