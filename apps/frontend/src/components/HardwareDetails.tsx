import { useQuery } from '@tanstack/react-query'
import { ChevronDown } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router'
import { Empty, Meter, Panel } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { cn, formatBytes } from '@/lib/utils'

/** Per-GPU and per-core detail behind the Overview's hardware cards. Opens itself when the link ends in #hardware. */
export function HardwareDetails() {
  const { hash } = useLocation()
  const [open, setOpen] = useState(hash === '#hardware')
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    if (hash !== '#hardware') return
    setOpen(true) // eslint-disable-line react-hooks/set-state-in-effect
    ref.current?.scrollIntoView({ block: 'start' })
  }, [hash])
  const hw = useQuery({ queryKey: ['hardware'], queryFn: api.hardware, refetchInterval: 2000, enabled: open }).data
  return (
    <section id="hardware" ref={ref} className="scroll-mt-4">
      <button type="button" aria-expanded={open} aria-controls="hardware-details" onClick={() => setOpen(!open)}
        className="flex items-center gap-1.5 rounded-md px-1 text-[13px] font-medium text-dim outline-none hover:text-fg focus-visible:ring-2 focus-visible:ring-border-focus-ring">
        <ChevronDown className={cn('size-4 transition-transform motion-reduce:transition-none', !open && '-rotate-90')} aria-hidden />
        {open ? 'Hide GPU and CPU core details' : 'Show GPU and CPU core details'}
        {open && hw && <span className="ms-2 font-normal text-faint">{hw.platform.system} {hw.platform.release}, {hw.platform.machine}</span>}
      </button>
      {open && (
        <div id="hardware-details" className="mt-3">
          <div className="grid gap-5 lg:grid-cols-2">
            <Panel title="GPUs" className="overflow-hidden rounded-2xl">
              {hw?.gpu.gpus.length ? (
                <ul className="divide-y divide-line">
                  {hw.gpu.gpus.map((g) => (
                    <li key={g.index} className="space-y-2 px-4 py-3">
                      <div className="flex justify-between"><span className="font-medium">GPU {g.index} · {g.name}</span><span className="text-xs text-faint">driver {g.driver}</span></div>
                      <div className="tabular grid grid-cols-[90px_1fr_80px] items-center gap-3 text-xs text-dim">
                        <span>Utilization</span><Meter value={g.utilization_pct ?? 0} color="var(--color-tangerine)" /><span className="text-right">{g.utilization_pct ?? 'n/a'}%</span>
                        <span>VRAM</span><Meter value={g.memory_total_mb ? (100 * (g.memory_used_mb ?? 0)) / g.memory_total_mb : 0} color="var(--color-sun)" /><span className="text-right">{formatBytes((g.memory_used_mb ?? 0) * 1024 ** 2)}</span>
                        <span>Temperature</span><span /><span className="text-right">{g.temperature_c != null ? `${g.temperature_c}°C` : 'n/a'}</span>
                        <span>Power</span><span /><span className="text-right">{g.power_w != null ? `${g.power_w.toFixed(0)} W` : 'n/a'}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <Empty title="No GPU in use">{hw?.gpu.detail ?? 'Checking…'} Kerniq still runs classic ML on CPU.</Empty>
              )}
            </Panel>
            <Panel title="CPU cores" className="overflow-hidden rounded-2xl">
              <div className="grid grid-cols-[repeat(auto-fill,minmax(64px,1fr))] gap-2 p-4">
                {hw?.cpu.per_core.map((p, i) => (
                  <div key={i} className="rounded-md border border-line p-2">
                    <div className="text-[11px] text-faint">Core {i}</div>
                    <div className="tabular text-[13px] font-medium">{p.toFixed(0)}%</div>
                    <Meter value={p} color="var(--color-sky)" />
                  </div>
                ))}
              </div>
            </Panel>
          </div>
        </div>
      )}
    </section>
  )
}
