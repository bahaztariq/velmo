import { useQuery } from '@tanstack/react-query'
import { Field, Input, Select } from '@/components/ui/input'
import { api } from '@/lib/api'

import type { Resources } from '@/lib/api'

/** Where a run trains: auto (GPU with the most free memory, else CPU), CPU only, or one GPU; optionally wait for free memory. */
export function DevicePicker({ value, onChange, suggestGb }: { value: Resources; onChange: (r: Resources) => void; suggestGb?: number | null }) {
  const hw = useQuery({ queryKey: ['hardware'], queryFn: api.hardware, staleTime: 60_000 })
  const gpus = hw.data?.gpu.gpus ?? []
  return (
    <>
      <Field label="Device" hint={gpus.length ? 'Auto picks the GPU with the most free memory' : 'No NVIDIA GPU found; runs use the CPU'}>
        <Select value={value.device} onChange={(e) => onChange({ ...value, device: e.target.value })} className="w-full">
          <option value="auto">Auto</option>
          <option value="cpu">CPU only</option>
          {gpus.map((g) => <option key={g.index} value={String(g.index)}>GPU {g.index}: {g.name}</option>)}
        </Select>
      </Field>
      {gpus.length > 0 && value.device !== 'cpu' && (
        <Field label="Wait for free GPU memory (GB)" hint={suggestGb ? `0 starts right away. The estimate for this run is ${suggestGb} GB.` : '0 starts right away'}>
          <Input type="number" min={0} step={1} value={value.min_free_gb} onChange={(e) => onChange({ ...value, min_free_gb: Number(e.target.value) })} />
        </Field>
      )}
    </>
  )
}
