import { useId } from 'react'

// Kerniq mark: four arcs in rose, sky, orange and yellow. The top pair crosses
// in royal blue, the bottom pair in red-orange. Source: docs/brand/kerniq-mark.svg
export function LogoMark({ size = 20 }: { size?: number }) {
  const id = useId().replace(/:/g, '')
  return (
    <svg width={size} height={size} viewBox="290 160 416 416" aria-hidden="true">
      <defs>
        <clipPath id={`${id}-kt`}><path d="M664.9 263.9 A236 236 0 0 1 331.1 263.9 L387.7 207.3 A156 156 0 0 0 608.3 207.3 Z" /></clipPath>
        <clipPath id={`${id}-kb`}><path d="M331.1 476.1 A236 236 0 0 1 664.9 476.1 L608.3 532.7 A156 156 0 0 0 387.7 532.7 Z" /></clipPath>
      </defs>
      <path d="M664.9 263.9 A236 236 0 0 1 331.1 263.9 L387.7 207.3 A156 156 0 0 0 608.3 207.3 Z" fill="#FF8DF0" />
      <path d="M695.0 411.0 A236 236 0 0 1 459.0 175.0 L539.0 175.0 A156 156 0 0 0 695.0 331.0 Z" fill="#12A8F8" />
      <path d="M695.0 411.0 A236 236 0 0 1 459.0 175.0 L539.0 175.0 A156 156 0 0 0 695.0 331.0 Z" fill="#3060FF" clipPath={`url(#${id}-kt)`} />
      <path d="M331.1 476.1 A236 236 0 0 1 664.9 476.1 L608.3 532.7 A156 156 0 0 0 387.7 532.7 Z" fill="#FF6200" />
      <path d="M301.0 329.0 A236 236 0 0 1 537.0 565.0 L457.0 565.0 A156 156 0 0 0 301.0 409.0 Z" fill="#FFC000" />
      <path d="M301.0 329.0 A236 236 0 0 1 537.0 565.0 L457.0 565.0 A156 156 0 0 0 301.0 409.0 Z" fill="#E8340C" clipPath={`url(#${id}-kb)`} />
    </svg>
  )
}

export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <LogoMark size={22} />
      <span className="font-display text-[15px] font-bold tracking-[-0.02em]">kerniq</span>
    </span>
  )
}
