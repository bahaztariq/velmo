import { createContext, useContext } from 'react'
import type { Dataset } from '@/lib/api'

export const Selection = createContext({ id: '', select: (_id: string) => {} })

export function useDatasetChoice(options?: Dataset[]): [string, (id: string) => void] {
  const { id, select } = useContext(Selection)
  return [options?.find(d => d.id === id)?.id ?? options?.[0]?.id ?? '', select]
}
