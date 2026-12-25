import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { Select } from '@/components/ui/input'
import { ErrorText, Panel } from '@/components/ui/misc'
import type { usePipeline } from '@/hooks/usePipeline'

/** `summary` replaces the plain list of steps, for forms that know more about the run (such as the split). */
export function PipelinePicker({ pipeline, flow, summary }: { pipeline: ReturnType<typeof usePipeline>; flow: 'classic' | 'automl'; summary?: ReactNode }) {
  const { project, dataset, choice, choose, saved, steps, options, missing, list } = pipeline
  const editor = `/projects/${project}/preprocessing?flow=${flow}&dataset=${dataset}`
  return <Panel title="Preprocessing pipeline">
    <div className="space-y-3 p-4">
      <div className="flex flex-wrap items-center gap-4">
        <Select aria-label="Preprocessing pipeline" className="min-w-40 flex-1" value={choice.id} onChange={e => choose({ id: e.target.value })}>
          <option value="recommended">Recommended preprocessing</option>
          <option value="none">No preprocessing</option>
          {choice.custom && <option value="custom">Custom steps from code</option>}
          {missing && <option disabled value={choice.id}>{list.isLoading ? 'Loading pipeline…' : 'Choose a different pipeline'}</option>}
          {options.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
        </Select>
        {saved && <Link className="text-accent" to={editor + '&edit=' + saved.id}>Edit pipeline</Link>}
        <Link className="text-accent" to={editor}>+ New pipeline</Link>
      </div>
      <ErrorText error={list.error} />
      {summary && !missing ? summary : <p className="text-body-2-regular text-dim">{missing ? 'Select an available pipeline before training.'
        : flow === 'automl' && choice.id === 'recommended' ? 'AutoML selects transformations from your training data.'
        : steps.length ? steps.map(s => s.type.replaceAll('_', ' ')).join(' → ') : 'Use the original values without transformations.'}</p>}
    </div>
  </Panel>
}
