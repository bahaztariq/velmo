import * as D from '@radix-ui/react-dialog'
import { X } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '@/lib/utils'

export function Dialog({ open, onOpenChange, title, description, children, className }: {
  open: boolean; onOpenChange: (o: boolean) => void; title: string; description?: string; children: ReactNode; className?: string
}) {
  return (
    <D.Root open={open} onOpenChange={onOpenChange}>
      <D.Portal>
        <D.Overlay className="fixed inset-0 z-40 bg-black/60 backdrop-blur-[2px]" />
        <D.Content
          className={cn(
            'fixed left-1/2 top-[12vh] z-50 w-[min(520px,calc(100vw-32px))] -translate-x-1/2 rounded-lg border border-line bg-panel shadow-2xl shadow-black/50',
            className,
          )}
        >
          <div className="flex items-start justify-between border-b border-line px-5 py-4">
            <div>
              <D.Title className="font-display text-[15px] font-semibold">{title}</D.Title>
              {description && <D.Description className="mt-0.5 text-xs text-dim">{description}</D.Description>}
            </div>
            <D.Close className="rounded p-1 text-faint hover:bg-hover hover:text-fg" aria-label="Close">
              <X className="size-4" />
            </D.Close>
          </div>
          <div className="p-5">{children}</div>
        </D.Content>
      </D.Portal>
    </D.Root>
  )
}
