import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { api, type Step } from '@/lib/api'

type Choice = { id: string; custom?: Step[] }

export function choosePipeline(qc: QueryClient, dataset: string, choice: Choice) {
  qc.setQueryData(['pipeline-choice', dataset], choice)
  if (choice.custom) sessionStorage.removeItem('pipeline:' + dataset)
  else sessionStorage.setItem('pipeline:' + dataset, choice.id)
}

export function usePipeline(project: string, dataset: string, defaults: Step[]) {
  const qc = useQueryClient()
  const list = useQuery({ queryKey: ['pipelines', project], queryFn: () => api.pipelines(project) })
  const { data: choice } = useQuery<Choice>({
    queryKey: ['pipeline-choice', dataset], enabled: false,
    initialData: () => ({ id: sessionStorage.getItem('pipeline:' + dataset) || 'recommended' }),
  })
  const options = list.data?.filter(p => p.dataset_id === dataset) ?? []
  const saved = options.find(p => p.id === choice.id)
  const steps = choice.custom ?? saved?.steps ?? (choice.id === 'recommended' ? defaults : [])
  const missing = !saved && !choice.custom && !['recommended','none'].includes(choice.id)
  return { project, dataset, options, saved, steps, choice, missing, list,
    choose: (next: Choice) => choosePipeline(qc, dataset, next) }
}
