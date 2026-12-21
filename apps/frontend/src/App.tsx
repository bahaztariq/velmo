import { BuildPage, DeploymentsPage, StoragePage } from "@/pages/Build"
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { AppShell } from '@/components/AppShell'
import { api, ApiError } from '@/lib/api'
import { SessionProvider } from '@/lib/session'
import { AuthPage, ForgotPasswordPage, ResetPasswordPage } from '@/pages/Auth'
import { CodeStudioPage } from '@/pages/CodeStudio'
import { ComputePage } from '@/pages/Compute'
import { DatasetDetailPage } from '@/pages/DatasetDetail'
import { DatasetsPage } from '@/pages/Datasets'
import { ExperimentDetailPage } from '@/pages/ExperimentDetail'
import { OverviewPage } from '@/pages/Overview'
import { ProjectDetailPage } from '@/pages/ProjectDetail'
import { ProjectsPage } from '@/pages/Projects'
import { ExperimentsPage, JobsPage, ModelsPage } from '@/pages/Runs'
import { FineTuningPage } from '@/pages/FineTuning'
import { SettingsPage } from '@/pages/Settings'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (n, e) => !(e instanceof ApiError && e.status < 500) && n < 2,
      refetchOnWindowFocus: false,
    },
  },
})

function Gate() {
  const me = useQuery({ queryKey: ['me'], queryFn: api.me, retry: false })
  if (me.isLoading) return null
  if (!me.data) {
    return (
      <Routes>
        <Route path="/login" element={<AuthPage />} />
        <Route path="/forgot-password" element={<ForgotPasswordPage />} />
        <Route path="/reset-password" element={<ResetPasswordPage />} />
        <Route path="*" element={<Navigate to="/login" replace />} />
      </Routes>
    )
  }
  return (
    <SessionProvider user={me.data}>
      <Routes>
        <Route element={<AppShell />}>
          <Route index element={<OverviewPage />} />
          <Route path="build/:kind" element={<BuildPage />} />
          <Route path="storage" element={<StoragePage />} />
          <Route path="deployments" element={<DeploymentsPage />} />
          <Route path="projects" element={<ProjectsPage />} />
          <Route path="projects/:id" element={<ProjectDetailPage />} />
          <Route path="projects/:id/:tab" element={<ProjectDetailPage />} />
          <Route path="datasets" element={<DatasetsPage />} />
          <Route path="datasets/:id" element={<DatasetDetailPage />} />
          <Route path="compute" element={<ComputePage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="settings/:section" element={<SettingsPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="finetune" element={<FineTuningPage />} />
          <Route path="experiments" element={<ExperimentsPage />} />
          <Route path="experiments/:id" element={<ExperimentDetailPage />} />
          <Route path="jobs" element={<JobsPage />} />
          <Route path="code" element={<CodeStudioPage />} />
          <Route path="reset-password" element={<ResetPasswordPage />} />
          <Route path="login" element={<Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </SessionProvider>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Gate />
      </BrowserRouter>
    </QueryClientProvider>
  )
}
