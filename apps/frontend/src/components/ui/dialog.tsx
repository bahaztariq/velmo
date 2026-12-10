// Kerniq's Dialog is BoardUI's Modal (React Aria: focus trap, Escape, scroll lock).
import type { ReactNode } from 'react'
import { Modal, ModalBody, ModalHeader } from '@/components/base/modal/modal'

export function Dialog({ open, onOpenChange, title, description, children, className }: {
  open: boolean; onOpenChange: (o: boolean) => void; title: string; description?: string; children: ReactNode; className?: string
}) {
  const wide = !!className && /5[5-9]\d|6\d\d/.test(className)
  return (
    <Modal isOpen={open} onOpenChange={onOpenChange} size={wide ? 'lg' : 'md'}>
      <ModalHeader title={title} description={description} />
      <ModalBody>{children}</ModalBody>
    </Modal>
  )
}
