import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/input'
import { ErrorText, Panel } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { timeAgo } from '@/lib/utils'

/** Team notes on a run. Whoever started the run is notified of new notes. */
export function Notes({ expId, me }: { expId: string; me?: string }) {
  const qc = useQueryClient()
  const [text, setText] = useState('')
  const q = useQuery({ queryKey: ['notes', expId], queryFn: () => api.notes(expId) })
  const refresh = () => qc.invalidateQueries({ queryKey: ['notes', expId] })
  const add = useMutation({ mutationFn: () => api.addNote(expId, text), onSuccess: () => { setText(''); refresh() } })
  const del = useMutation({ mutationFn: api.deleteNote, onSuccess: refresh })
  return (
    <Panel title="Notes">
      <ul className="divide-y divide-line">
        {q.data?.map((n) => (
          <li key={n.id} className="space-y-0.5 px-4 py-2.5 text-[12px]">
            <p className="flex items-center gap-2"><span className="font-medium">{n.author}</span><span className="text-faint">{timeAgo(n.created_at)}</span>
              {n.user_id === me && <button className="ml-auto text-faint hover:text-fg" aria-label="Delete note" onClick={() => del.mutate(n.id)}><Trash2 className="size-3.5" /></button>}
            </p>
            <p className="whitespace-pre-wrap">{n.body}</p>
          </li>
        ))}
      </ul>
      <form className="space-y-2 border-t border-line p-3" onSubmit={(e) => { e.preventDefault(); if (text.trim()) add.mutate() }}>
        <Textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="What did you notice? Teammates see this on the run." className="min-h-16" />
        <div className="flex items-center justify-between"><ErrorText error={add.error ?? del.error} /><Button size="sm" type="submit" disabled={!text.trim() || add.isPending}>Add note</Button></div>
      </form>
    </Panel>
  )
}
