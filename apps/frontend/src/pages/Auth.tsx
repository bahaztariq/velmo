import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router'
import { ApiError, api } from '@/lib/api'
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
  const [code, setCode] = useState<string | null>(null)  // set once the server asks for a second factor
  const qc = useQueryClient()
  const submit = useMutation({
    mutationFn: () => (registering ? api.register(form) : api.login({ email: form.email, password: form.password, code: code ?? undefined })),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['me'] }),
    onError: (e) => { if (e instanceof ApiError && e.message === 'two_factor_required') setCode('') },
  })
  const needCode = code !== null
  const shownError = submit.error instanceof ApiError && submit.error.message === 'two_factor_required' ? null : submit.error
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
          {needCode && (
            <Field label="Code from your authenticator app" hint="Or one of your recovery codes.">
              <Input value={code} onChange={(e) => setCode(e.target.value)} required autoFocus inputMode="numeric" autoComplete="one-time-code" />
            </Field>
          )}
          <ErrorText error={shownError} />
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
        {!firstRun && !registering && <Link to="/forgot-password" className="mt-2 block text-xs text-dim hover:text-fg">Forgot your password?</Link>}
      </div>
    </div>
  )
}

function AuthFrame({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="grid min-h-screen place-items-center px-4">
      <div className="w-full max-w-[360px]">
        <Wordmark />
        <h1 className="mt-8 font-display text-xl font-semibold">{title}</h1>
        {children}
        <Link to="/login" className="mt-4 block text-xs text-dim hover:text-fg">Back to sign in</Link>
      </div>
    </div>
  )
}

export function ForgotPasswordPage() {
  const avail = useQuery({ queryKey: ['reset-available'], queryFn: api.resetAvailable })
  const [email, setEmail] = useState('')
  const send = useMutation({ mutationFn: () => api.requestReset(email) })
  return (
    <AuthFrame title="Reset your password">
      {avail.data && !avail.data.email ? (
        <p className="mt-2 text-dim">This server doesn't send email. Ask an admin for a reset link: they can make one in Settings, under Server accounts.</p>
      ) : send.isSuccess ? (
        <p className="mt-2 text-dim">If {email} has an account, a reset link is on its way. It works for 2 hours.</p>
      ) : (
        <form className="mt-6 space-y-4" onSubmit={(e) => { e.preventDefault(); send.mutate() }}>
          <Field label="Email"><Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus autoComplete="email" /></Field>
          <ErrorText error={send.error} />
          <Button variant="primary" className="h-9 w-full" disabled={send.isPending}>Email me a reset link</Button>
        </form>
      )}
    </AuthFrame>
  )
}

export function ResetPasswordPage() {
  const [params] = useSearchParams()
  const nav = useNavigate()
  const token = params.get('token') ?? ''
  const [pw, setPw] = useState('')
  const [pw2, setPw2] = useState('')
  const save = useMutation({ mutationFn: () => api.confirmReset({ token, new_password: pw }) })
  return (
    <AuthFrame title="Choose a new password">
      {save.isSuccess ? (
        <>
          <p className="mt-2 text-dim">Your password is changed and every other session is signed out.</p>
          <Button variant="primary" className="mt-4 h-9 w-full" onClick={() => nav('/login')}>Sign in</Button>
        </>
      ) : (
        <form className="mt-6 space-y-4" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
          <Field label="New password" hint="At least 8 characters."><Input type="password" minLength={8} value={pw} onChange={(e) => setPw(e.target.value)} required autoFocus autoComplete="new-password" /></Field>
          <Field label="Type it again"><Input type="password" value={pw2} onChange={(e) => setPw2(e.target.value)} required autoComplete="new-password" /></Field>
          {pw2 && pw !== pw2 && <p className="text-xs text-bad">The two passwords differ.</p>}
          <ErrorText error={save.error} />
          <Button variant="primary" className="h-9 w-full" disabled={save.isPending || !token || pw !== pw2}>Save password</Button>
        </form>
      )}
    </AuthFrame>
  )
}
