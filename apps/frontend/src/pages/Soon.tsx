import { PageHeader } from '@/components/AppShell'
import { Empty } from '@/components/ui/misc'

const COPY: Record<string, { title: string; phase: string; body: string }> = {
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
