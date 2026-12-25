// Typed client for the Velmo API. Cookies carry the session.

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function failure(res: Response): Promise<ApiError> {
  const detail = (await res.json().catch(() => null))?.detail
  return new ApiError(res.status, typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join(', ') : res.statusText)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const res = await fetch(`/api${path}`, { ...init, headers, credentials: 'same-origin' })
  if (res.status === 204) return undefined as T
  if (!res.ok) throw await failure(res)
  return (await res.json().catch(() => null)) as T
}

const json = (method: string, data?: unknown): RequestInit => ({ method, body: data === undefined ? undefined : JSON.stringify(data) })

export type User = { id: string; email: string; name: string; is_admin: boolean; created_at: string; totp_enabled?: boolean }
export type ApiTokenT = { id: string; name: string; prefix: string; created_at: string; expires_at: string | null; last_used_at: string | null; token?: string }
export type AuditEventT = { id: string; created_at: string; actor: string; action: string; method: string; path: string; status: number; ip: string; via: string; detail: Record<string, any> }
export type Role = 'owner' | 'admin' | 'member' | 'viewer'
export type Workspace = { id: string; name: string; description: string; created_at: string; role: Role | null }
export type Overview = { projects: number; active_projects: number; archived_projects: number; datasets: number; dataset_bytes: number; members: number }
export type Category = 'classic_ml' | 'deep_learning' | 'llm_finetuning' | 'computer_vision' | 'custom'
export type Project = {
  id: string; workspace_id: string; name: string; description: string; category: Category
  status: 'active' | 'archived'; settings: Record<string, unknown>; created_at: string; updated_at: string; dataset_count: number
}
export type Column = { name: string; type: string; missing: number; missing_pct: number }
export type Profile = {
  kind?: 'tabular' | 'text' | 'images'; columns?: Column[]; missing_cells?: number
  classes?: Record<string, number>; lines?: number; whitespace_tokens?: number
  mean_chars?: number; min_chars?: number; max_chars?: number; median_chars?: number
  source?: { type: string; ref: string }
}
export type DatasetVersion = { id: string; version: number; original_filename: string; size_bytes: number; sha256: string; row_count: number | null; profile: Profile; created_at: string }
export type RowExplanation = { base: number; output: number; contributions: { feature: string; value: unknown; shap: number }[] }
export type Dataset = { id: string; project_id: string; name: string; description: string; format: string; created_at: string; updated_at: string; versions: DatasetVersion[] }
export type Preview = { columns: string[]; rows: unknown[][]; offset: number; limit: number; total: number | null }
export type Member = { user: User; role: Role; created_at: string }
export type HubItem = { source: 'huggingface' | 'kaggle'; id: string; title: string; url: string; downloads: number | null; likes: number | null; task: string | null; size_bytes: number | null; gated: boolean; curated: boolean }
export type HubSearch = { results: HubItem[]; huggingface: string; kaggle: string; kaggle_note?: string }
export type ImportJob = { id: string; project_id: string; source: string; ref: string; options: Record<string, string>; status: 'queued' | 'running' | 'completed' | 'failed'; bytes_done: number; bytes_total: number | null; message: string; dataset_id: string | null; refresh_hours: number | null; next_refresh_at: string | null; last_refresh_at: string | null; has_secret: boolean }
export type ImportIn = { source: string; ref?: string; config?: string; split?: string; file?: string; connection?: string; query?: string; name?: string; max_rows?: number; access_key?: string; secret_key?: string; endpoint?: string; region?: string; refresh_hours?: number | null }
export type Gpu = { index: number; name: string; utilization_pct: number | null; memory_used_mb: number | null; memory_total_mb: number | null; temperature_c: number | null; power_w: number | null; driver: string }
export type Hardware = {
  cpu: { percent: number; per_core: number[]; cores: number; load_avg: number[] }
  memory: { total: number; used: number; percent: number }
  disk: { path: string; total: number; used: number; free: number; percent: number }
  platform: { system: string; release: string; machine: string }
  gpu: { status: string; gpus: Gpu[]; detail?: string }
}

export type RunStatus = 'pending' | 'queued' | 'preparing' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled'
export const ACTIVE: RunStatus[] = ['pending', 'queued', 'preparing', 'running']
export type Experiment = {
  id: string; project_id: string; name: string; framework: string; task: string; algorithm: string
  dataset_id: string | null; dataset_version: number | null; config: Record<string, any>; status: RunStatus
  progress: number; message: string; error: string; metrics: Record<string, number>; hardware: Record<string, any>
  worker: string; parent_id: string | null; tags: string[]; queued_at: string | null; started_at: string | null
  finished_at: string | null; created_at: string; created_by: string; results?: Record<string, any>
}
export type Artifact = { id: string; experiment_id: string; kind: string; format: string; size_bytes: number; meta: Record<string, any>; created_at: string }
export type ParamSpec = { name: string; type: 'int' | 'float' | 'choice' | 'bool' | 'columns' | 'text' | 'code' | 'dataset' | 'multi'; default: any; min?: number; max?: number; log?: boolean; choices?: string[]; choice_labels?: Record<string, string>; placeholder?: string; required?: boolean }
export type Algorithm = { task: string; label: string; cls: string; params: ParamSpec[] }
export type StepSpec = { label: string; group: string; stage: 'rows' | 'fit' | 'train_rows'; params: ParamSpec[] }
export type Catalog = { tasks: string[]; supervised: string[]; algorithms: Record<string, Algorithm>; preprocessing: Record<string, StepSpec>; scoring: Record<string, string[]>; split_methods: string[]; cv_strategies: string[]; automl_candidates?: Record<string, string[]> }
export type Step = { id?: string; type: string; params: Record<string, any> }
export type Pipeline = { id: string; project_id: string; name: string; dataset_id: string | null; steps: Step[]; graph: Record<string, any>; updated_at: string }
export type Frame = { columns: string[]; rows: Record<string, unknown>[]; shape: [number, number] }
export type PipelinePreview = { before: Frame; after: Frame; sampled: boolean; missing_after: number; skipped: string[] }
export type EdaMeta = { rows_used: number; rows_scanned: number; sampled: boolean; total_rows: number | null; version: number }
export type ColumnSummary = {
  name: string; type: string; kind: 'numeric' | 'categorical'; missing: number; missing_pct: number; unique: number
  mean?: number | null; std?: number | null; min?: number | null; q1?: number | null; median?: number | null; q3?: number | null; max?: number | null
  skew?: number | null; zeros?: number; top?: { value: string; count: number }[]
}
export type Notification = { id: string; kind: string; title: string; link: string; read: boolean; created_at: string }
export type Workers = { reachable: boolean; workers: Record<string, string[]>; queued: Record<string, number>; error?: string }

export type Layer = { id?: string; type: string; params?: Record<string, any> }
export type LayerSpec = { label: string; group: string; params: ParamSpec[] }
export type DeepCatalog = { layers: Record<string, LayerSpec>; templates: Record<string, { label: string; input: 'tabular' | 'image'; layers: Layer[] }>; optimizers: string[]; schedulers: string[]; tasks: string[]; torch_only_optimizers?: string[]; losses?: Record<string, string[]>; inits?: string[]; augmentations?: Record<string, string> }
export type NetCheck = { ok: true; layers: { type: string; shape: number[]; params: number }[]; total_params: number; output_shape: number[] } | { ok: false; error: string; index: number }
export type Architecture = { id: string; project_id: string; name: string; framework: 'pytorch' | 'keras'; graph: { input?: 'tabular' | 'image'; layers?: Layer[] }; updated_at: string }
export type ExportFormat = 'pickle' | 'onnx' | 'torchscript' | 'safetensors' | 'savedmodel' | 'merged' | 'gguf'

export type CachedModel = { id: string; source: 'huggingface' | 'local' | 'kaggle' | 'trained'; ref: string; revision: string; path: string; size_bytes: number; status: 'queued' | 'running' | 'completed' | 'failed'; message: string; meta: { architectures?: string[]; model_type?: string; context_length?: number; params?: number; has_chat_template?: boolean; causal_lm?: boolean; vision?: boolean } }
export type FinetuneCatalog = { methods: Record<string, string>; techniques: Record<string, string>; backends: Record<string, string>; formats: Record<string, string>; training: Record<string, any>; lora: Record<string, any>; optimizers: string[]; gpu_only_optimizers: string[]; schedulers: string[]; dpo_losses: string[]; gguf_types: string[] }
export type FormatPreview = { ok: true; format: string; columns: string[]; rows_read: number; skipped: number; records: Record<string, any>[]; rows_total?: number } | { ok: false; error: string; columns: string[] }
export type FitCheck = { ok: boolean; problems: string[]; warnings: string[]; estimate_gb: number | null; params: number | null; architectures?: string[]; context_length?: number; gpus: { name: string; memory_total_mb: number; memory_used_mb: number }[] }
export type Script = { id: string; project_id: string; name: string; code: string; environment: string; dataset_ids: string[]; timeout_s: number; memory_gb: number; packages?: string[]; updated_at: string }
export type CodeCatalog = { environments: Record<string, { queue: string; label: string }>; templates: Record<string, { label: string; environment: string; code: string }> }
export type RunLog = { text: string; offset: number; done: boolean; status: RunStatus; error: string; files: { id: string; name: string; size_bytes: number }[] }
export type DeploymentT = { id: string; project_id: string; experiment_id: string; name: string; status: 'active' | 'stopped'; key_prefix: string; requests: number; last_used_at: string | null; created_at: string; api_key?: string; rate_limit?: number | null }
export type Monitoring = {
  hours: number; bucket_seconds: number; rate_limit: number | null
  series: { time: string; ok: number; errors: number; limited: number; p50_ms: number | null; p95_ms: number | null }[]
  totals: { requests: number; errors: number; limited: number; p50_ms: number | null; p95_ms: number | null; rows: number }
  recent_errors: { time: string; error: string }[]
  drift: { available: false; reason: string } | { available: true; served_rows: number; training_version: number; columns: { column: string; psi: number | null; status: string }[] }
}
export type Snippets = { path: string; payload: string; curl: string; python: string; javascript: string }
export type Resources = { device: string; min_free_gb: number }
export const DEFAULT_RESOURCES: Resources = { device: 'auto', min_free_gb: 0 }
export type Note = { id: string; user_id: string; author: string; body: string; created_at: string }
export type ChatMessage = { role: 'system' | 'user' | 'assistant'; content: string }

export type CodeExport = { filename: string; code: string; config: Record<string, any>; input_shape?: number[] }

export const api = {
  setup: () => request<{ needs_setup: boolean; allow_signup: boolean }>('/auth/setup'),
  me: () => request<User>('/auth/me'),
  register: (d: { email: string; name: string; password: string }) => request<User>('/auth/register', json('POST', d)),
  login: (d: { email: string; password: string; code?: string }) => request<User>('/auth/login', json('POST', d)),
  changePassword: (d: { current_password: string; new_password: string }) => request<void>('/auth/password', json('POST', d)),
  resetAvailable: () => request<{ email: boolean }>('/auth/password-reset/available'),
  requestReset: (email: string) => request<{ sent: boolean }>('/auth/password-reset/request', json('POST', { email })),
  confirmReset: (d: { token: string; new_password: string }) => request<void>('/auth/password-reset/confirm', json('POST', d)),
  resetLink: (userId: string) => request<{ link: string; expires_hours: number }>(`/users/${userId}/reset-link`, { method: 'POST' }),
  resetTwoFactor: (userId: string) => request<void>(`/users/${userId}/2fa/reset`, { method: 'POST' }),
  setupTwoFactor: () => request<{ secret: string; uri: string }>('/auth/2fa/setup', { method: 'POST' }),
  enableTwoFactor: (code: string) => request<{ recovery_codes: string[] }>('/auth/2fa/enable', json('POST', { code })),
  disableTwoFactor: (password: string) => request<void>('/auth/2fa/disable', json('POST', { password })),
  tokens: () => request<ApiTokenT[]>('/auth/tokens'),
  createToken: (d: { name: string; expires_days: number | null }) => request<ApiTokenT>('/auth/tokens', json('POST', d)),
  deleteToken: (id: string) => request<void>(`/auth/tokens/${id}`, { method: 'DELETE' }),
  audit: (q: { before?: string; actor?: string; action?: string } = {}) =>
    request<AuditEventT[]>(`/audit?${new URLSearchParams(Object.entries(q).filter(([, v]) => v) as [string, string][])}`),
  logout: () => request<void>('/auth/logout', { method: 'POST' }),

  users: () => request<User[]>('/users'),
  createUser: (d: { email: string; name: string; password: string }) => request<User>('/users', json('POST', d)),

  workspaces: () => request<Workspace[]>('/workspaces'),
  createWorkspace: (d: { name: string; description?: string }) => request<Workspace>('/workspaces', json('POST', d)),
  updateWorkspace: (id: string, d: { name?: string; description?: string }) => request<Workspace>(`/workspaces/${id}`, json('PATCH', d)),
  overview: (id: string) => request<Overview>(`/workspaces/${id}/overview`),
  members: (id: string) => request<Member[]>(`/workspaces/${id}/members`),
  addMember: (id: string, d: { email: string; role: Role }) => request<Member>(`/workspaces/${id}/members`, json('POST', d)),
  setRole: (id: string, userId: string, role: Role) => request<Member>(`/workspaces/${id}/members/${userId}`, json('PATCH', { role })),
  notes: (expId: string) => request<Note[]>(`/experiments/${expId}/notes`),
  addNote: (expId: string, body: string) => request<Note>(`/experiments/${expId}/notes`, json('POST', { body })),
  deleteNote: (id: string) => request<void>(`/notes/${id}`, { method: 'DELETE' }),
  removeMember: (id: string, userId: string) => request<void>(`/workspaces/${id}/members/${userId}`, { method: 'DELETE' }),

  projects: (wsId: string, archived = false) => request<Project[]>(`/workspaces/${wsId}/projects?include_archived=${archived}`),
  createProject: (wsId: string, d: { name: string; description: string; category: Category; workflow?: import('@/lib/workflows').Flow }) => request<Project>(`/workspaces/${wsId}/projects`, json('POST', d)),
  project: (id: string) => request<Project>(`/projects/${id}`),
  updateProject: (id: string, d: Partial<Pick<Project, 'name' | 'description' | 'category' | 'settings'>>) => request<Project>(`/projects/${id}`, json('PATCH', d)),
  archiveProject: (id: string) => request<Project>(`/projects/${id}/archive`, { method: 'POST' }),
  unarchiveProject: (id: string) => request<Project>(`/projects/${id}/unarchive`, { method: 'POST' }),
  duplicateProject: (id: string) => request<Project>(`/projects/${id}/duplicate`, { method: 'POST' }),
  deleteProject: (id: string) => request<void>(`/projects/${id}`, { method: 'DELETE' }),

  workspaceDatasets: (wsId: string) => request<Dataset[]>(`/workspaces/${wsId}/datasets`),
  datasets: (projectId: string) => request<Dataset[]>(`/projects/${projectId}/datasets`),
  dataset: (id: string) => request<Dataset>(`/datasets/${id}`),
  uploadDataset: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<Dataset>(`/projects/${projectId}/datasets`, { method: 'POST', body: fd })
  },
  deleteDataset: (id: string) => request<void>(`/datasets/${id}`, { method: 'DELETE' }),
  preview: (id: string, version: number | undefined, offset: number, limit: number) =>
    request<Preview>(`/datasets/${id}/preview?offset=${offset}&limit=${limit}${version ? `&version=${version}` : ''}`),
  imageUrl: (id: string, member: string) => `/api/datasets/${id}/image?member=${encodeURIComponent(member)}`,
  downloadUrl: (id: string, version: number) => `/api/datasets/${id}/download?version=${version}`,

  hubDatasets: (q: string, source: string) => request<HubSearch>(`/hub/datasets?q=${encodeURIComponent(q)}&source=${source}`),
  hubModels: (q: string, source: string) => request<HubSearch>(`/hub/models?q=${encodeURIComponent(q)}&source=${source}`),
  hfSplits: (dataset: string) => request<{ config: string; split: string }[]>(`/hub/huggingface/splits?dataset=${encodeURIComponent(dataset)}`),
  startImport: (projectId: string, d: ImportIn) => request<ImportJob>(`/projects/${projectId}/imports`, json('POST', d)),
  imageOverview: <T,>(id: string, version: number) => request<T>(`/datasets/${id}/images/overview?version=${version}&per_class=8`),
  runImport: (id: string) => request<ImportJob>(`/imports/${id}/run`, json('POST', {})),
  scheduleImport: (id: string, refresh_hours: number | null) => request<ImportJob>(`/imports/${id}`, json('PATCH', { refresh_hours })),
  imports: (projectId: string) => request<ImportJob[]>(`/projects/${projectId}/imports`),

  hardware: () => request<Hardware>('/system/hardware'),

  catalog: () => request<Catalog>('/catalog/classic'),
  experiments: (projectId: string) => request<Experiment[]>(`/projects/${projectId}/experiments`),
  workspaceExperiments: (wsId: string, active = false) => request<Experiment[]>(`/workspaces/${wsId}/experiments?active=${active}`),
  createExperiment: (projectId: string, d: { name: string; framework?: string; task: string; algorithm: string; dataset_id: string; dataset_version?: number; config: Record<string, any>; tags?: string[] }) =>
    request<Experiment>(`/projects/${projectId}/experiments`, json('POST', d)),
  experiment: (id: string) => request<Experiment>(`/experiments/${id}`),
  updateExperiment: (id: string, d: { name?: string; tags?: string[] }) => request<Experiment>(`/experiments/${id}`, json('PATCH', d)),
  experimentMetrics: (id: string) => request<Record<string, [number, number][]>>(`/experiments/${id}/metrics`),
  pauseExperiment: (id: string) => request<Experiment>(`/experiments/${id}/pause`, { method: 'POST' }),
  resumeExperiment: (id: string) => request<Experiment>(`/experiments/${id}/resume`, { method: 'POST' }),
  predictImage: (id: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<{ predictions: unknown[]; probabilities?: Record<string, number>[] }>(`/experiments/${id}/predict-image`, { method: 'POST', body: fd })
  },
  deepCatalog: () => request<DeepCatalog>('/catalog/deep'),
  setupCode: (projectId: string, d: object) => request<CodeExport>(`/projects/${projectId}/code`, json('POST', d)),
  pipelineCode: (projectId: string, d: object) => request<CodeExport>(`/projects/${projectId}/pipelines/code`, json('POST', d)),
  experimentCode: (id: string) => request<CodeExport>(`/experiments/${id}/code`),
  checkNetwork: (d: { layers: Layer[]; input_shape: number[]; n_outputs: number }) => request<NetCheck>('/netspec/check', json('POST', d)),
  architectures: (projectId: string) => request<Architecture[]>(`/projects/${projectId}/architectures`),
  saveArchitecture: (projectId: string, d: Pick<Architecture, 'name' | 'framework' | 'graph'>, id?: string) =>
    request<Architecture>(id ? `/architectures/${id}` : `/projects/${projectId}/architectures`, json(id ? 'PUT' : 'POST', d)),
  deleteArchitecture: (id: string) => request<void>(`/architectures/${id}`, { method: 'DELETE' }),
  cancelExperiment: (id: string) => request<Experiment>(`/experiments/${id}/cancel`, { method: 'POST' }),
  reproduceExperiment: (id: string) => request<Experiment>(`/experiments/${id}/reproduce`, { method: 'POST' }),
  deleteExperiment: (id: string) => request<void>(`/experiments/${id}`, { method: 'DELETE' }),
  compare: (ids: string[]) => request<Experiment[]>(`/experiments/compare?${ids.map((i) => `ids=${i}`).join('&')}`),
  artifacts: (id: string) => request<Artifact[]>(`/experiments/${id}/artifacts`),
  artifactUrl: (id: string) => `/api/artifacts/${id}/download`,
  exportArtifact: (id: string, format: ExportFormat, outtype?: string) => request<Artifact>(`/artifacts/${id}/export`, json('POST', { format, ...(outtype ? { outtype } : {}) })),

  deployments: (projectId: string) => request<DeploymentT[]>(`/projects/${projectId}/deployments`),
  deploy: (expId: string, name: string) => request<DeploymentT>(`/experiments/${expId}/deployments`, json('POST', { name })),
  setDeploymentStatus: (id: string, status: 'active' | 'stopped') => request<DeploymentT>(`/deployments/${id}`, json('PATCH', { status })),
  rotateKey: (id: string) => request<DeploymentT>(`/deployments/${id}/rotate-key`, { method: 'POST' }),
  setRateLimit: (id: string, rate_limit: number | null) => request<DeploymentT>(`/deployments/${id}/rate-limit`, json('PUT', { rate_limit })),
  monitoring: (id: string, hours: number) => request<Monitoring>(`/deployments/${id}/monitoring?hours=${hours}`),
  deleteDeployment: (id: string) => request<void>(`/deployments/${id}`, { method: 'DELETE' }),
  /** Calls a deployed endpoint the way a client would, with its API key instead of the session. */
  serve: (id: string, key: string, body: unknown) => request<Record<string, unknown>>(`/serve/${id}/predict`, { method: 'POST', body: JSON.stringify(body), headers: { Authorization: `Bearer ${key}` } }),
  snippets: (id: string) => request<Snippets>(`/deployments/${id}/snippets`),
  bundleUrl: (id: string) => `/api/deployments/${id}/bundle`,

  codeCatalog: () => request<CodeCatalog>('/code/catalog'),
  scripts: (projectId: string) => request<Script[]>(`/projects/${projectId}/scripts`),
  createScript: (projectId: string, d: Partial<Script>) => request<Script>(`/projects/${projectId}/scripts`, json('POST', d)),
  updateScript: (id: string, d: Partial<Script>) => request<Script>(`/scripts/${id}`, json('PUT', d)),
  deleteScript: (id: string) => request<void>(`/scripts/${id}`, { method: 'DELETE' }),
  runScript: (id: string) => request<Experiment>(`/scripts/${id}/run`, { method: 'POST' }),
  scriptRuns: (id: string) => request<Experiment[]>(`/scripts/${id}/runs`),
  runLog: (id: string, offset = 0) => request<RunLog>(`/experiments/${id}/log?offset=${offset}`),

  finetuneCatalog: () => request<FinetuneCatalog>('/catalog/finetune'),
  models: () => request<CachedModel[]>('/models'),
  downloadModel: (repo_id: string, revision = '') => request<CachedModel>('/models/huggingface', json('POST', { repo_id, revision })),
  localFolders: () => request<{ root: string; host_hint: string; folders: string[] }>('/models/local-folders'),
  importLocalModel: (folder: string) => request<CachedModel>('/models/local', json('POST', { folder })),
  retryModel: (id: string) => request<CachedModel>(`/models/${id}/retry`, { method: 'POST' }),
  deleteModel: (id: string) => request<void>(`/models/${id}`, { method: 'DELETE' }),
  previewFinetuneData: (projectId: string, d: { dataset_id: string; method: string; format: string; columns?: Record<string, string>; system_prompt?: string }) =>
    request<FormatPreview>(`/projects/${projectId}/finetune/preview`, json('POST', d)),
  checkFit: (d: { model_id: string; technique: string; backend: string; max_length: number; batch_size: number }) => request<FitCheck>('/finetune/check', json('POST', d)),
  chat: (id: string, d: { messages: ChatMessage[]; max_new_tokens?: number; temperature?: number; base_only?: boolean }) =>
    request<{ output: string }>(`/experiments/${id}/chat`, json('POST', d)),
  predict: (id: string, rows: Record<string, unknown>[], explain = false) => request<{ predictions: unknown[]; probabilities?: Record<string, number>[]; explanations?: RowExplanation[] | null }>(`/experiments/${id}/predict`, json('POST', { rows, explain })),
  predictBatch: (id: string, src: { file?: File; datasetId?: string; name?: string }) => {
    const fd = new FormData()
    if (src.file) fd.append('file', src.file)
    if (src.datasetId) fd.append('dataset_id', src.datasetId)
    if (src.name) fd.append('name', src.name)
    return request<Dataset>(`/experiments/${id}/predict-batch`, { method: 'POST', body: fd })
  },

  pipelines: (projectId: string) => request<Pipeline[]>(`/projects/${projectId}/pipelines`),
  createPipeline: (projectId: string, d: Omit<Pipeline, 'id' | 'project_id' | 'updated_at'>) => request<Pipeline>(`/projects/${projectId}/pipelines`, json('POST', d)),
  updatePipeline: (id: string, d: Omit<Pipeline, 'id' | 'project_id' | 'updated_at'>) => request<Pipeline>(`/pipelines/${id}`, json('PUT', d)),
  deletePipeline: (id: string) => request<void>(`/pipelines/${id}`, { method: 'DELETE' }),
  exportCleaned: async (projectId: string, d: { dataset_id: string; steps: Step[]; target?: string; format: 'csv' | 'parquet' }) => {
    const res = await fetch(`/api/projects/${projectId}/pipelines/export`, { ...json('POST', d), headers: { 'Content-Type': 'application/json' }, credentials: 'same-origin' })
    if (!res.ok) throw await failure(res)
    return res.blob()
  },
  saveCleaned: (projectId: string, d: { dataset_id: string; steps: Step[]; target?: string; name: string }) =>
    request<Dataset>(`/projects/${projectId}/pipelines/save-dataset`, json('POST', d)),
  previewPipeline: (projectId: string, d: { dataset_id: string; version?: number; steps: Step[]; target?: string }) =>
    request<PipelinePreview>(`/projects/${projectId}/pipelines/preview`, json('POST', d)),

  eda: <T,>(datasetId: string, kind: string, params: Record<string, string | number | undefined> = {}) => {
    const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== '').map(([k, v]) => [k, String(v)]))
    return request<EdaMeta & T>(`/datasets/${datasetId}/eda/${kind}?${q}`)
  },

  /** Like eda, but list values repeat the parameter (columns=a&columns=b). */
  edaMulti: <T,>(datasetId: string, kind: string, params: Record<string, string | number | string[] | undefined> = {}) => {
    const q = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (Array.isArray(v)) v.forEach((x) => q.append(k, x))
      else if (v !== undefined && v !== '') q.append(k, String(v))
    })
    return request<EdaMeta & T>(`/datasets/${datasetId}/eda/${kind}?${q}`)
  },

  notifications: () => request<Notification[]>('/notifications'),
  readNotification: (id: string) => request<void>(`/notifications/${id}/read`, { method: 'POST' }),
  readAllNotifications: () => request<void>('/notifications/read-all', { method: 'POST' }),
  workers: () => request<Workers>('/system/workers'),
}

export const CATEGORY_LABEL: Record<Category, string> = {
  classic_ml: 'Classic ML',
  deep_learning: 'Deep learning',
  llm_finetuning: 'LLM fine-tuning',
  computer_vision: 'Computer vision',
  custom: 'Custom',
}

export const CATEGORY_COLOR: Record<Category, string> = {
  classic_ml: 'var(--color-sky)',
  deep_learning: 'var(--color-accent)',
  llm_finetuning: 'var(--color-rose)',
  computer_vision: 'var(--color-sun)',
  custom: 'var(--color-tangerine)',
}
