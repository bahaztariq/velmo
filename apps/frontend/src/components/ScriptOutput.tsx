import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { StatusPill } from '@/components/RunStatus'
import { Panel } from '@/components/ui/misc'
import { api, type RunLog } from '@/lib/api'
import { formatBytes } from '@/lib/utils'

/** Follows a script run's output as it is written, then lists the files it saved. */
export function ScriptOutput({ runId }: { runId: string }) {
  const acc = useRef({ runId, text: '', offset: 0 })
  const box = useRef<HTMLPreElement>(null)
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ['run-log', runId],
    queryFn: async () => {
      if (acc.current.runId !== runId) acc.current = { runId, text: '', offset: 0 }
      const d = await api.runLog(runId, acc.current.offset)
      acc.current.text += d.text
      acc.current.offset = d.offset
      // The run list beside the output should flip to the final status at the same moment.
      if (d.done) qc.invalidateQueries({ queryKey: ['script-runs'] })
      return { ...d, text: acc.current.text }
    },
    refetchInterval: (s) => (s.state.data?.done ? false : 1000),
  })
  const last: RunLog | undefined = q.data
  const text = last?.text ?? ''
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight }, [text])
  return (
    <Panel title={<span className="flex items-center gap-2">Output {last && <StatusPill status={last.status} />}</span>}>
      <pre ref={box} className="max-h-96 min-h-32 overflow-auto whitespace-pre-wrap p-4 font-mono text-[12px] leading-5">
        {text || (last?.status === 'queued' ? 'Waiting for a worker…' : last?.done ? '(no output)' : 'Starting…')}
      </pre>
      {last?.status === 'failed' && last.error && <pre className="whitespace-pre-wrap border-t border-line p-4 font-mono text-[12px] text-bad">{last.error}</pre>}
      {last && last.files.length > 0 && (
        <ul className="divide-y divide-line border-t border-line">
          {last.files.map((f) => (
            <li key={f.id} className="flex items-center gap-2 px-4 py-2 text-[12px]">
              <span className="flex-1 font-mono">{f.name}</span><span className="text-dim">{formatBytes(f.size_bytes)}</span>
              <a href={api.artifactUrl(f.id)} className="text-dim hover:text-fg" aria-label={`Download ${f.name}`}><Download className="size-3.5" /></a>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  )
}
