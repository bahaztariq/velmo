import * as Popover from '@radix-ui/react-popover'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Bell } from 'lucide-react'
import { useNavigate } from 'react-router'
import { api } from '@/lib/api'
import { cn, timeAgo } from '@/lib/utils'

export function NotificationBell({ side = 'bottom', align = 'end' }: { side?: 'bottom' | 'right' | 'top'; align?: 'start' | 'end' }) {
  const qc = useQueryClient()
  const nav = useNavigate()
  const q = useQuery({ queryKey: ['notifications'], queryFn: api.notifications, refetchInterval: 20000 })
  const unread = q.data?.filter((n) => !n.read).length ?? 0
  const readAll = useMutation({ mutationFn: api.readAllNotifications, onSuccess: () => qc.invalidateQueries({ queryKey: ['notifications'] }) })
  const open = useMutation({ mutationFn: api.readNotification, onSuccess: () => qc.invalidateQueries({ queryKey: ['notifications'] }) })
  return (
    <Popover.Root>
      <Popover.Trigger className="relative grid size-8 place-items-center rounded-lg text-dim hover:bg-hover hover:text-fg" aria-label={`Notifications${unread ? `, ${unread} unread` : ''}`}>
        <Bell className="size-4" />
        {unread > 0 && <span className="absolute right-1.5 top-1.5 size-1.5 rounded-full bg-tangerine" />}
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content side={side} align={align} sideOffset={8} className="z-50 w-80 rounded-lg border border-line-strong bg-raised shadow-xl">
          <header className="flex items-center justify-between border-b border-line px-3 py-2 text-[12px]">
            <span className="font-medium">Notifications</span>
            {unread > 0 && <button className="text-dim hover:text-fg" onClick={() => readAll.mutate()}>Mark all read</button>}
          </header>
          <ul className="max-h-80 divide-y divide-line overflow-auto">
            {!q.data?.length && <li className="px-3 py-6 text-center text-xs text-faint">Finished and failed runs show up here.</li>}
            {q.data?.map((n) => (
              <li key={n.id}>
                <Popover.Close asChild>
                  <button onClick={() => { open.mutate(n.id); if (n.link) nav(n.link) }} className={cn('flex w-full gap-2 px-3 py-2 text-left text-[12px] hover:bg-hover', n.read && 'text-dim')}>
                    <i className={cn('mt-1.5 size-1.5 shrink-0 rounded-full', n.kind.endsWith('failed') ? 'bg-bad' : 'bg-ok', n.read && 'opacity-30')} />
                    <span className="flex-1">{n.title}</span>
                    <span className="shrink-0 text-[11px] text-faint">{timeAgo(n.created_at)}</span>
                  </button>
                </Popover.Close>
              </li>
            ))}
          </ul>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
