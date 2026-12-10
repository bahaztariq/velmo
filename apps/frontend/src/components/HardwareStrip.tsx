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

function Spark({ data, k, color }: { data: Sample[]; k: keyof Sample; color: string }) {
  return (
    <ResponsiveContainer width="100%" height={36}>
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

function Cell({ label, value, sub, children }: { label: string; value: string; sub: string; children?: React.ReactNode }) {
  return (
    <div className="min-w-0 flex-1 px-4 py-3">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs text-dim">{label}</span>
        <span className="truncate text-[11px] text-faint">{sub}</span>
      </div>
      <div className="tabular mt-0.5 font-display text-lg font-semibold">{value}</div>
      <div className="mt-1">{children}</div>
    </div>
  )
}

export function HardwareStrip() {
  const { hw, history, error } = useHardwareHistory()
  if (error) return <div className="rounded-lg border border-line bg-panel px-4 py-3 text-xs text-bad">Can't read hardware stats: {String((error as Error).message)}</div>
  const g = hw?.gpu.gpus[0]
  return (
    <div className="flex divide-x divide-line overflow-hidden rounded-lg border border-line bg-panel max-lg:flex-wrap" aria-label="Live hardware usage">
      <Cell label="CPU" value={hw ? `${hw.cpu.percent.toFixed(0)}%` : '—'} sub={hw ? `${hw.cpu.cores} cores · load ${hw.cpu.load_avg[0].toFixed(2)}` : ''}>
        <Spark data={history} k="cpu" color="var(--color-sky)" />
      </Cell>
      <Cell label="Memory" value={hw ? formatBytes(hw.memory.used) : '—'} sub={hw ? `of ${formatBytes(hw.memory.total)}` : ''}>
        <Spark data={history} k="mem" color="var(--color-rose)" />
      </Cell>
      {g ? (
        <>
          <Cell label={`GPU ${g.index}`} value={g.utilization_pct != null ? `${g.utilization_pct.toFixed(0)}%` : 'n/a'} sub={`${g.name}${g.temperature_c != null ? ` · ${g.temperature_c}°C` : ''}`}>
            <Spark data={history} k="gpu" color="var(--color-tangerine)" />
          </Cell>
          <Cell label="VRAM" value={g.memory_used_mb != null ? formatBytes(g.memory_used_mb * 1024 ** 2) : 'n/a'} sub={g.memory_total_mb ? `of ${formatBytes(g.memory_total_mb * 1024 ** 2)}` : ''}>
            <Spark data={history} k="vram" color="var(--color-sun)" />
          </Cell>
        </>
      ) : (
        <Cell label="GPU" value={hw ? 'None' : '—'} sub="CPU mode">
          <p className="pt-1 text-[11px] leading-snug text-faint">{hw?.gpu.detail ?? 'Checking…'}</p>
        </Cell>
      )}
      <Cell label="Storage" value={hw ? formatBytes(hw.disk.free) : '—'} sub={hw ? `free of ${formatBytes(hw.disk.total)}` : ''}>
        <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-line">
          <div className="h-full rounded-full bg-accent" style={{ width: `${hw?.disk.percent ?? 0}%` }} />
        </div>
      </Cell>
    </div>
  )
}
