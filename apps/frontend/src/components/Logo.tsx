// The mark: a V whose left arm falls straight and whose right arm rises on a curve, with a third
// colour where they overlap. Source: docs/brand/kerniq-mark.svg
export function LogoMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-207 -212 424 424" aria-hidden="true">
      <path d="M-190 -165 L-72 -165 L44.1 144.1 A240 330 0 0 1 -40 165 L-66 165 Z" fill="#FF6200" />
      <path d="M200 -165 A240 330 0 0 1 -40 165 L-66 165 L-110.3 47 L-40 47 A122 212 0 0 0 82 -165 Z" fill="#3060FF" />
      <path d="M-110.3 47 L-40 47 A122 212 0 0 0 2.6 33.6 L44.1 144.1 A240 330 0 0 1 -40 165 L-66 165 Z" fill="#8424D6" />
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
