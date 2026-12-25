// The mark: a V of two rounded strokes that join at a node, with a third colour where they overlap.
// Source: docs/brand/kerniq-mark.svg
export function LogoMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-194 -194 388 388" aria-hidden="true">
      <path d="M-170.1 -72.7 A66 66 0 0 1 -53.9 -135.3 L58.1 72.7 A66 66 0 0 1 -58.1 135.3 Z" fill="#FF8DF0" />
      <path d="M170.1 -72.7 A66 66 0 0 0 53.9 -135.3 L-58.1 72.7 A66 66 0 0 0 58.1 135.3 Z" fill="#3060FF" />
      <path d="M0 -35.2 L58.1 72.7 A66 66 0 1 1 -58.1 72.7 Z" fill="#FF6200" />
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
