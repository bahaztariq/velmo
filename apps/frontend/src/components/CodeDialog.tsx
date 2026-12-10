// "View / edit as code" for every visual setup: a standalone Python script to read, copy or download,
// and the setup itself as JSON that can be edited and loaded back into the form.
import { useEffect, useState } from 'react'
import { Check, Copy, Download } from 'lucide-react'
import { Modal, ModalBody, ModalHeader } from '@/components/base/modal/modal'
import { SegmentedControl, SegmentedControlItem } from '@/components/base/segmented-control/segmented-control'
import { Button } from '@/components/ui/button'
import { ErrorText } from '@/components/ui/misc'
import type { CodeExport } from '@/lib/api'

type View = 'python' | 'json'

export function CodeDialog({ open, onOpenChange, title, load, config, onApply }: {
  open: boolean
  onOpenChange: (o: boolean) => void
  title: string
  /** Fetches the generated script for what is on screen. */
  load: () => Promise<CodeExport>
  /** The setup as plain data; shown as editable JSON when onApply is given. */
  config?: unknown
  onApply?: (config: any) => void
}) {
  const [view, setView] = useState<View>('python')
  const [data, setData] = useState<CodeExport | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [text, setText] = useState('')
  const [parseError, setParseError] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!open) return
    setData(null); setError(null); setParseError(''); setView('python')
    setText(JSON.stringify(config ?? {}, null, 2))
    load().then(setData, setError)
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  const shown = view === 'python' ? data?.code ?? '' : text
  const copy = async () => {
    await navigator.clipboard.writeText(shown)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  const download = () => {
    const name = view === 'python' ? data?.filename ?? 'train.py' : 'kerniq-setup.json'
    const url = URL.createObjectURL(new Blob([shown], { type: view === 'python' ? 'text/x-python' : 'application/json' }))
    const a = Object.assign(document.createElement('a'), { href: url, download: name })
    a.click()
    URL.revokeObjectURL(url)
  }
  const apply = () => {
    try {
      onApply?.(JSON.parse(text))
      onOpenChange(false)
    } catch (e) {
      setParseError(e instanceof Error ? e.message : 'This isn\'t valid JSON')
    }
  }

  return (
    <Modal isOpen={open} onOpenChange={onOpenChange} size="xl">
      <ModalHeader title={title} description="The same steps as the form, in the same order: split first, preprocessing learned on the training rows only." />
      <ModalBody>
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl aria-label="Code view" selectedKeys={[view]} onSelectionChange={(k) => { const v = [...(k as Set<string>)][0] as View | undefined; if (v) setView(v) }}>
            <SegmentedControlItem id="python">Python script</SegmentedControlItem>
            {onApply && <SegmentedControlItem id="json">Setup as JSON</SegmentedControlItem>}
          </SegmentedControl>
          <div className="flex-1" />
          <Button size="sm" variant="ghost" onClick={copy} disabled={!shown}>{copied ? <Check /> : <Copy />}{copied ? 'Copied' : 'Copy'}</Button>
          <Button size="sm" variant="ghost" onClick={download} disabled={!shown}><Download />Download</Button>
        </div>
        {view === 'python' ? (
          <>
            <ErrorText error={error} />
            <pre className="mt-3 max-h-[60vh] overflow-auto rounded-md border border-line bg-canvas p-3 font-mono text-[11.5px] leading-relaxed text-fg">
              {data ? data.code : error ? '' : 'Writing the script…'}
            </pre>
            <p className="mt-2 text-[11px] text-faint">Run it with <code className="font-mono">python {data?.filename ?? 'train.py'} your-data-file</code>. It needs pandas and scikit-learn, plus the library of the chosen model.</p>
          </>
        ) : (
          <>
            <textarea value={text} onChange={(e) => { setText(e.target.value); setParseError('') }} spellCheck={false} aria-label="Setup as JSON"
              className="mt-3 h-[60vh] w-full resize-none rounded-md border border-line bg-canvas p-3 font-mono text-[11.5px] leading-relaxed text-fg outline-none focus:border-[var(--color-accent)]" />
            {parseError && <p className="mt-1 text-xs text-[var(--color-bad)]">{parseError}</p>}
            <div className="mt-3 flex justify-end gap-2">
              <Button variant="ghost" onClick={() => setText(JSON.stringify(config ?? {}, null, 2))}>Reset</Button>
              <Button variant="primary" onClick={apply}>Load into the form</Button>
            </div>
          </>
        )}
      </ModalBody>
    </Modal>
  )
}
