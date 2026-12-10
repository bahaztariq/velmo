import { useEffect, useState } from 'react'

type Ready = { status: string; checks: Record<string, string> }

// Placeholder shell for Phase 1, step 1: proves the frontend can reach the API.
// The real dashboard replaces this in step 4.
export default function App() {
  const [ready, setReady] = useState<Ready | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/ready')
      .then((r) => r.json())
      .then(setReady)
      .catch((e) => setError(String(e)))
  }, [])

  return (
    <main style={{ padding: 48, maxWidth: 640 }}>
      <h1 style={{ fontSize: 20, fontWeight: 600 }}>Kerniq Studio</h1>
      {error && <p>API unreachable: {error}</p>}
      {!error && !ready && <p>Checking services…</p>}
      {ready && (
        <ul>
          {Object.entries(ready.checks).map(([name, state]) => (
            <li key={name}>
              {name}: {state}
            </li>
          ))}
        </ul>
      )}
    </main>
  )
}
