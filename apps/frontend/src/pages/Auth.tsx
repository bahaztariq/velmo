import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { api } from '@/lib/api'
import { Wordmark } from '@/components/Logo'
import { Button } from '@/components/ui/button'
import { Field, Input } from '@/components/ui/input'
import { ErrorText } from '@/components/ui/misc'

export function AuthPage() {
  const setup = useQuery({ queryKey: ['setup'], queryFn: api.setup })
  const firstRun = setup.data?.needs_setup
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const registering = firstRun || mode === 'register'
  const [form, setForm] = useState({ name: '', email: '', password: '' })
  const qc = useQueryClient()
  const submit = useMutation({
    mutationFn: () => (registering ? api.register(form) : api.login(form)),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['me'] }),
  })
  const set = (k: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [k]: e.target.value })

  if (setup.isLoading) return null
  return (
    <div className="grid min-h-screen place-items-center px-4">
      <div className="w-full max-w-[360px]">
        <Wordmark />
        <h1 className="mt-8 font-display text-xl font-semibold">{firstRun ? 'Set up Kerniq' : registering ? 'Create your account' : 'Sign in'}</h1>
        <p className="mt-1 text-dim">
          {firstRun ? 'Create the admin account for this server. You can add teammates later.' : 'Your self-hosted workspace for machine learning.'}
        </p>
        <form className="mt-6 space-y-4" onSubmit={(e) => { e.preventDefault(); submit.mutate() }}>
          {registering && (
            <Field label="Name"><Input value={form.name} onChange={set('name')} required autoComplete="name" autoFocus /></Field>
          )}
          <Field label="Email"><Input type="email" value={form.email} onChange={set('email')} required autoComplete="email" autoFocus={!registering} /></Field>
          <Field label="Password" hint={registering ? 'At least 8 characters.' : undefined}>
            <Input type="password" value={form.password} onChange={set('password')} required minLength={registering ? 8 : 1} autoComplete={registering ? 'new-password' : 'current-password'} />
          </Field>
          <ErrorText error={submit.error} />
          <Button variant="primary" className="h-9 w-full" disabled={submit.isPending}>
            {firstRun ? 'Create admin account' : registering ? 'Create account' : 'Sign in'}
          </Button>
        </form>
        {!firstRun && setup.data?.allow_signup && (
          <button className="mt-4 text-xs text-dim hover:text-fg" onClick={() => setMode(registering ? 'login' : 'register')}>
            {registering ? 'Have an account? Sign in' : 'New here? Create an account'}
          </button>
        )}
        {!firstRun && !setup.data?.allow_signup && <p className="mt-4 text-xs text-faint">Need an account? Ask an admin of this server to add you.</p>}
      </div>
    </div>
  )
}
