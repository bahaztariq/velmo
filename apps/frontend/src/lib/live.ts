import { useQueryClient } from '@tanstack/react-query'
import { useEffect } from 'react'

/** Subscribe to worker events for one experiment or a whole project, and fold them into the query cache. */
export function useLiveEvents(kind: 'experiments' | 'projects', id: string | undefined, enabled = true) {
  const qc = useQueryClient()
  useEffect(() => {
    if (!id || !enabled) return
    let ws: WebSocket | null = null
    let closed = false
    let retry: number | undefined
    let pending: number | undefined
    const refresh = (expId: string) => {
      window.clearTimeout(pending)
      pending = window.setTimeout(() => {
        qc.invalidateQueries({ queryKey: ['experiment', expId] })
        qc.invalidateQueries({ queryKey: ['experiments'] })
      }, 250)
    }
    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      ws = new WebSocket(`${proto}://${location.host}/api/ws/${kind}/${id}`)
      ws.onmessage = (m) => {
        const e = JSON.parse(m.data)
        if (e.type === 'metric') {
          qc.setQueryData<Record<string, [number, number][]>>(['metrics', e.experiment_id], (old) => {
            if (!old) return old
            const s = old[e.name] ?? []
            return { ...old, [e.name]: [...s, [e.step, e.value]] }
          })
        } else {
          refresh(e.experiment_id)
        }
      }
      ws.onclose = () => { if (!closed) retry = window.setTimeout(connect, 3000) }
    }
    connect()
    return () => { closed = true; window.clearTimeout(retry); window.clearTimeout(pending); ws?.close() }
  }, [kind, id, enabled, qc])
}
