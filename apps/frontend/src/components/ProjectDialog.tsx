import { workflows, type Flow } from '@/lib/workflows'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useNavigate } from 'react-router'
import { api, CATEGORY_COLOR, CATEGORY_LABEL, type Category } from '@/lib/api'
import { useSession } from '@/lib/session'
import { cn } from '@/lib/utils'
import { Button } from './ui/button'
import { Dialog } from './ui/dialog'
import { Field, Input, Textarea } from './ui/input'
import { ErrorText } from './ui/misc'

const HELP: Record<Category, string> = {
  classic_ml: 'Tabular data with scikit-learn, XGBoost, LightGBM',
  deep_learning: 'Neural networks in PyTorch or Keras',
  llm_finetuning: 'LoRA and QLoRA on pretrained language models',
  computer_vision: 'Image classification',
  custom: 'Your own Python workflow',
}

export function ProjectDialog({ open, onOpenChange, flow }: { flow?: Flow; open: boolean; onOpenChange: (o: boolean) => void }) {
  const { workspace } = useSession()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [category, setCategory] = useState<Category>(flow ? workflows[flow].category : 'classic_ml')
  const qc = useQueryClient()
  const nav = useNavigate()
  const create = useMutation({
    mutationFn: () => api.createProject(workspace.id, { name, description, category, workflow: flow }),
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['projects'] })
      qc.invalidateQueries({ queryKey: ['overview'] })
      onOpenChange(false)
      nav(flow ? `/projects/${p.id}/${workflows[flow].start}?flow=${flow}` : `/projects/${p.id}`)
    },
  })
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title={flow ? 'New project · ' + workflows[flow].label : 'New project'} description={`In ${workspace.name}`} className="w-[min(580px,calc(100vw-32px))]">
      <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
        <Field label="Name"><Input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Customer churn" required maxLength={120} /></Field>
        {!flow && <fieldset>
          <legend className="mb-1.5 text-xs font-medium text-dim">Kind of project</legend>
          <div className="grid grid-cols-2 gap-1.5">
            {(Object.keys(CATEGORY_LABEL) as Category[]).map((c) => (
              <label key={c} className={cn('flex cursor-pointer gap-2.5 rounded-md border px-3 py-2', category === c ? 'border-accent bg-accent/5' : 'border-line hover:border-line-strong')}>
                <input type="radio" name="category" value={c} checked={category === c} onChange={() => setCategory(c)} className="sr-only" />
                <span className="mt-1.5 size-2 shrink-0 rounded-full" style={{ background: CATEGORY_COLOR[c] }} />
                <span>
                  <span className="block text-[13px] font-medium">{CATEGORY_LABEL[c]}</span>
                  <span className="block text-[11px] leading-snug text-faint">{HELP[c]}</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>}
        <Field label="Description (optional)"><Textarea value={description} onChange={(e) => setDescription(e.target.value)} placeholder="What are you trying to predict?" /></Field>
        <ErrorText error={create.error} />
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button variant="primary" disabled={!name.trim() || create.isPending}>Create project</Button>
        </div>
      </form>
    </Dialog>
  )
}
