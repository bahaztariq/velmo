import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Rocket } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'
import { DeploymentCard } from '@/components/Deploy'
import { headline } from '@/components/RunStatus'
import { fmt } from '@/components/charts'
import { Button } from '@/components/ui/button'
import { Input, Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type DeploymentT, type Project } from '@/lib/api'
import { bestRuns, useProjectRuns } from './progress'

/** Every endpoint in the project, and a way to deploy any finished run. */
export function DeployTab({ project, run: initial }: { project: Project; run?: string | null }) {
  const qc = useQueryClient()
  const runs = useProjectRuns(project.id)
  const deps = useQuery({ queryKey: ['deployments', project.id], queryFn: () => api.deployments(project.id) })
  const finished = bestRuns(runs.data ?? [])
  const [pick, setPick] = useState(initial ?? '')
  const [name, setName] = useState('')
  const [fresh, setFresh] = useState<DeploymentT | null>(null)
  const runId = finished.find((r) => r.id === pick)?.id ?? finished[0]?.id ?? ''
  const run = finished.find((r) => r.id === runId)
  const create = useMutation({
    mutationFn: () => api.deploy(runId, name || run?.name || 'Endpoint'),
    onSuccess: (d) => { setFresh(d); setName(''); qc.invalidateQueries({ queryKey: ['deployments', project.id] }) },
  })
  const byId = Object.fromEntries((runs.data ?? []).map((r) => [r.id, r]))
  const list = deps.data ?? []
  return (
    <div className="space-y-6">
      <Panel title="Deploy a model">
        {runs.isSuccess && !finished.length ? (
          <Empty icon={<Rocket />} title="Nothing to deploy yet">
            Finish a training run first. Every completed run can become a REST endpoint with its own API key.
            <div className="mt-3"><Link to={`/projects/${project.id}/model`} className="text-[13px] font-medium text-accent hover:underline">Choose a model</Link></div>
          </Empty>
        ) : (
          <form className="flex flex-wrap items-end gap-3 p-4" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
            <label className="min-w-64 flex-1 text-[12px] text-dim">Run
              <Select value={runId} onChange={(e) => setPick(e.target.value)} className="mt-1">
                {finished.map((r, i) => {
                  const h = headline(r)
                  return <option key={r.id} value={r.id}>{r.name}{h ? `, ${h[0]} ${fmt(h[1])}` : ''}{i === 0 && h ? ' (best)' : ''}</option>
                })}
              </Select>
            </label>
            <label className="w-64 text-[12px] text-dim">Endpoint name
              <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={run?.name} className="mt-1" />
            </label>
            <Button variant="primary" disabled={!runId || create.isPending}><Rocket />{create.isPending ? 'Deploying…' : 'Deploy'}</Button>
            <p className="basis-full text-[11px] text-faint">You get the API key once, right after deploying. Requests are answered by the engine worker that trained the model.</p>
            <ErrorText error={create.error} />
          </form>
        )}
      </Panel>
      <section className="space-y-3" aria-labelledby="endpoints">
        <h2 id="endpoints" className="text-[13px] font-semibold">Endpoints {list.length > 0 && <span className="font-normal text-faint">{list.filter((d) => d.status === 'active').length} live of {list.length}</span>}</h2>
        {deps.isSuccess && !list.length && <p className="text-[13px] text-dim">No endpoints yet. Deploy a run above and its URL, key and client code show up here.</p>}
        {list.map((d) => <DeploymentCard key={d.id} dep={d} run={byId[d.experiment_id]} fresh={fresh} onFresh={setFresh} defaultOpen={fresh?.id === d.id} />)}
      </section>
    </div>
  )
}
