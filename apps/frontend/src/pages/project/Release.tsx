import { useState } from 'react'
import { CodeDialog } from '@/components/CodeDialog'
import { Button } from '@/components/ui/button'
import { ModelFiles, ModelTest } from '@/pages/ExperimentDetail'
import { useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router'
import { DeployPanel } from '@/components/Deploy'
import { ChatTest, Samples } from '@/components/FineTuneRun'
import { Select } from '@/components/ui/input'
import { Empty, ErrorText, Panel } from '@/components/ui/misc'
import { api, type Experiment } from '@/lib/api'

export function Release({ stage, runs }: { stage: string; runs: Experiment[] }) {
  const [params, setParams] = useSearchParams()
  const selected = runs.find(r => r.id === params.get('run')) ?? runs[0]
  const id = selected?.id
  const exp = useQuery({ queryKey: ['experiment', id], queryFn: () => api.experiment(id), enabled: !!id })
  const files = useQuery({ queryKey: ['artifacts', id], queryFn: () => api.artifacts(id), enabled: !!id })
  if (!selected) return <Panel><Empty title="No completed models">Finish a training run to use this view.</Empty></Panel>
  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-4">
      <Select aria-label="Completed run" value={id} onChange={e => setParams(prev => { prev.set('run', e.target.value); return prev })}>
        {runs.map(r => <option key={r.id} value={r.id}>{r.name} · {new Date(r.created_at).toLocaleString()}</option>)}
      </Select>
      <Link to={'/experiments/' + id} className="text-accent">Open run →</Link>
    </div>
    <ErrorText error={exp.error ?? files.error} />
    {stage === 'test' && exp.data && files.isSuccess && (files.data.some(a => a.kind === 'model')
      ? <ModelTest key={id} exp={exp.data} classic={files.data.some(a => a.format === 'joblib')} />
      : <Empty title="No saved model for this run" />)}
    {stage === 'deploy' && files.isSuccess && (files.data.some(a => a.kind === 'model')
      ? <DeployPanel key={id} exp={selected} /> : <Empty title="No model file available" />)}
    {stage === 'playground' && exp.data && <div key={id}><ChatTest exp={exp.data} /><Samples exp={exp.data} /></div>}
    {stage === 'export' && exp.data && <ExportModel key={id} exp={exp.data} />}
  </div>
}

function ExportModel({ exp }: { exp: Experiment }) {
  const [open, setOpen] = useState(false)
  return <>
    <ModelFiles exp={exp} />
    <Panel title="Training setup">
      <div className="flex flex-wrap items-center gap-4 p-4">
        {['sklearn', 'pytorch', 'keras'].includes(exp.framework) &&
          <Button onClick={() => setOpen(true)}>View Python code</Button>}
        <a className="text-accent" download={`kerniq-${exp.id}.json`}
          href={'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(exp.config, null, 2))}>Download configuration</a>
      </div>
    </Panel>
    <CodeDialog open={open} onOpenChange={setOpen} title={`${exp.name} as code`} load={() => api.experimentCode(exp.id)} />
  </>
}
