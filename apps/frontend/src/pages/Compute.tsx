import { useQuery } from '@tanstack/react-query'
import { PageHeader } from '@/components/AppShell'
import { HardwareStrip } from '@/components/HardwareStrip'
import { Empty, Meter, Panel } from '@/components/ui/misc'
import { api } from '@/lib/api'
import { formatBytes } from '@/lib/utils'

export function ComputePage() {
  const hw = useQuery({ queryKey: ['hardware'], queryFn: api.hardware, refetchInterval: 2000 }).data
  return (
    <>
      <PageHeader title="Compute" crumbs={hw ? `${hw.platform.system} ${hw.platform.release} · ${hw.platform.machine}` : undefined} />
      <div className="space-y-6 px-8 py-6">
        <HardwareStrip />
        <div className="grid gap-6 lg:grid-cols-2">
          <Panel title="GPUs">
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
          <Panel title="CPU cores">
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
    </>
  )
}
