// Kerniq's Button is BoardUI's Button. This adapter keeps the call sites we already
// have (children-first icons, `sm`/`md`/`icon` sizes, native form submit) working.
import type { ButtonHTMLAttributes } from 'react'
import { Button as BoardButton } from '@/components/base/buttons/button'
import { cn } from '@/lib/utils'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'
type Size = 'sm' | 'md' | 'icon'

export type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant | null; size?: Size | null }

export function Button({ className, variant, size, type, children, ...props }: ButtonProps) {
  const s = size ?? 'md'
  return (
    <BoardButton
      type={type ?? 'submit'}
      variant={variant === 'primary' ? 'primary' : 'secondary'}
      size={s === 'sm' ? 'xs' : 'small'}
      className={cn('[&_svg]:size-3.5 [&_svg]:shrink-0 [&>span]:gap-1.5', s === 'sm' && 'h-7 px-2 text-xs', s === 'icon' && 'size-7 px-0',
        variant === 'ghost' && 'border-transparent bg-transparent text-dim shadow-none hover:border-transparent hover:text-fg',
        variant === 'danger' && 'text-bad hover:border-bad/50',
        className)}
      {...props}
    >
      {children}
    </BoardButton>
  )
}
