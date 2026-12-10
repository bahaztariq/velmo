import { PageHeader } from '@/components/AppShell'
import { Empty } from '@/components/ui/misc'

const COPY: Record<string, { title: string; phase: string; body: string }> = {
  models: { title: 'Models', phase: 'Phase 2', body: 'Trained models and their exports (ONNX, SafeTensors, GGUF and more) will be listed here.' },
  experiments: { title: 'Experiments', phase: 'Phase 2', body: 'Every training run will record its data, settings and metrics here so you can compare and reproduce them.' },
  jobs: { title: 'Training jobs', phase: 'Phase 2', body: 'Queued and running jobs, with live loss curves and logs, will show up here once training workers land.' },
  code: { title: 'Code Studio', phase: 'Phase 5', body: 'Inspect and edit the Python behind any visual workflow, and run your own scripts on this server.' },
}

export function SoonPage({ which }: { which: keyof typeof COPY }) {
  const c = COPY[which]
  return (
    <>
      <PageHeader title={c.title} />
      <div className="px-8 py-16"><Empty title={`Coming in ${c.phase}`}>{c.body}</Empty></div>
    </>
  )
}
