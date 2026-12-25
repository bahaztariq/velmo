import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { Area, AreaChart, ResponsiveContainer, YAxis } from 'recharts'
import { api, type Hardware } from '@/lib/api'
import { formatBytes } from '@/lib/utils'

const HISTORY = 60

type Sample = { t: number; cpu: number; mem: number; gpu: number | null; vram: number | null }

function useHardwareHistory() {
  const q = useQuery({ queryKey: ['hardware'], queryFn: api.hardware, refetchInterval: 2000 })
  const [history, setHistory] = useState<Sample[]>([])
  const last = useRef<Hardware | undefined>(undefined)
  useEffect(() => {
    const hw = q.data
    if (!hw || hw === last.current) return
    last.current = hw
    const g = hw.gpu.gpus[0]
    setHistory((h) => [
      ...h.slice(-(HISTORY - 1)),
      {
        t: Date.now(),
        cpu: hw.cpu.percent,
        mem: hw.memory.percent,
        gpu: g?.utilization_pct ?? null,
        vram: g && g.memory_total_mb ? (100 * (g.memory_used_mb ?? 0)) / g.memory_total_mb : null,
      },
    ])
  }, [q.data])
  return { hw: q.data, history, error: q.error }
}

function Spark({ data, k, color, height = 36 }: { data: Sample[]; k: keyof Sample; color: string; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 2, right: 0, bottom: 0, left: 0 }}>
        <defs>
          <linearGradient id={`g-${k}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.35} />
            <stop offset="100%" stopColor={color} stopOpacity={0} />
          </linearGradient>
        </defs>
        <YAxis domain={[0, 100]} hide />
        <Area type="monotone" dataKey={k} stroke={color} strokeWidth={1.5} fill={`url(#g-${k})`} isAnimationActive={false} connectNulls />
      </AreaChart>
    </ResponsiveContainer>
  )
}

function StatCard({ label, value, sub, foot, children }: { label: string; value: string; sub: string; foot?: React.ReactNode; children?: React.ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col rounded-2xl border border-line bg-panel p-5" aria-label={label}>
      <div className="flex items-baseline justify-between gap-2">
        <h2 className="text-[13px] font-medium text-dim">{label}</h2>
        <span className="truncate text-[12px] text-faint" title={sub}>{sub}</span>
      </div>
      <p className="tabular mt-1 font-display text-[28px] font-semibold leading-9 tracking-[-0.01em]">{value}</p>
      <div className="mt-auto pt-3">{children}</div>
      {foot && <p className="mt-2 truncate text-[12px] text-faint">{foot}</p>}
    </section>
  )
}

/** The same live stats as four separate cards, for the top of the Overview. GPU and VRAM share one card. */
export function HardwareCards() {
  const { hw, history, error } = useHardwareHistory()
  if (error) return <div className="rounded-2xl border border-line bg-panel px-5 py-4 text-xs text-bad">Can't read hardware stats: {String((error as Error).message)}</div>
  const g = hw?.gpu.gpus[0]
  return (
    <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-4" aria-label="Live hardware usage">
      <StatCard label="CPU" value={hw ? `${hw.cpu.percent.toFixed(0)}%` : '—'} sub={hw ? `${hw.cpu.cores} cores` : ''} foot={hw ? `Load average ${hw.cpu.load_avg[0].toFixed(2)} over 1 minute` : undefined}>
        <Spark data={history} k="cpu" color="var(--color-sky)" height={44} />
      </StatCard>
      <StatCard label="Memory" value={hw ? `${hw.memory.percent.toFixed(0)}%` : '—'} sub={hw ? `of ${formatBytes(hw.memory.total)}` : ''} foot={hw ? `${formatBytes(hw.memory.used)} in use` : undefined}>
        <Spark data={history} k="mem" color="var(--color-rose)" height={44} />
      </StatCard>
      {g ? (
        <StatCard label="GPU" value={g.utilization_pct != null ? `${g.utilization_pct.toFixed(0)}%` : 'n/a'} sub={`${g.name}${g.temperature_c != null ? `, ${g.temperature_c}°C` : ''}`}
          foot={g.memory_total_mb ? `VRAM ${formatBytes((g.memory_used_mb ?? 0) * 1024 ** 2)} of ${formatBytes(g.memory_total_mb * 1024 ** 2)}` : undefined}>
          <Spark data={history} k="gpu" color="var(--color-tangerine)" height={44} />
        </StatCard>
      ) : (
        <StatCard label="GPU" value={hw ? 'None' : '—'} sub="CPU mode">
          <p className="text-[12px] leading-snug text-faint">{hw ? 'No NVIDIA GPU found. Classic ML still runs on the CPU.' : 'Checking…'}</p>
        </StatCard>
      )}
      <StatCard label="Storage" value={hw ? formatBytes(hw.disk.free) : '—'} sub={hw ? `free of ${formatBytes(hw.disk.total)}` : ''} foot={hw ? `${hw.disk.percent.toFixed(0)}% used` : undefined}>
        <div className="h-1.5 overflow-hidden rounded-full bg-line" role="meter" aria-label="Storage used" aria-valuemin={0} aria-valuemax={100} aria-valuenow={hw?.disk.percent ?? 0}>
          <div className="h-full rounded-full bg-accent" style={{ width: `${hw?.disk.percent ?? 0}%` }} />
        </div>
      </StatCard>
    </div>
  )
}
