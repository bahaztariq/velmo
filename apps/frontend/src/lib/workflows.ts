import type { Experiment, Project } from '@/lib/api'
import { RiBrainLine, RiNodeTree, RiChatAiLine, RiSparklingLine } from '@remixicon/react'

export const workflows = {
  classic: { label: 'Machine Learning', category: 'classic_ml', icon: RiNodeTree,
    description: 'Explore a table, prepare features and train a model.',
    start: 'data' },
  neural: { label: 'Deep Learning', category: 'deep_learning', icon: RiBrainLine,
    description: 'Build a network for images or tables with PyTorch or Keras.',
    start: 'data' },
  finetune: { label: 'LLM Fine-tuning', category: 'llm_finetuning', icon: RiChatAiLine,
    description: 'Choose a base model, format examples and train an adapter or the full model.',
    start: 'base' },
  automl: { label: 'AutoML', category: 'classic_ml', icon: RiSparklingLine,
    description: 'Choose a target and time budget. Compare algorithms using cross-validation.',
    start: 'data' },
} as const
export type Flow = keyof typeof workflows
export const flows = Object.keys(workflows) as Flow[]
export function flowOf(p: Project, choice?: string | null): Flow {
  return flows.find(k => k === choice) ?? flows.find(k => k === p.settings.workflow)
    ?? (p.category === 'llm_finetuning' ? 'finetune' : ['deep_learning', 'computer_vision'].includes(p.category) ? 'neural' : 'classic')
}
export function stageName(flow: Flow, stage: string) {
  const names: Record<string, string> = {
    transform: 'Transform', base: 'Base model', data: 'Datasets', eda: 'Explore', preprocessing: 'Pipelines', experiments: 'History', overview: 'Overview',
    model: flow === 'neural' ? 'Architecture' : flow === 'automl' ? 'Target & budget' : 'Algorithm',
    format: 'Formatting', finetune: 'Method & training', training: 'Training',
    evaluation: flow === 'automl' ? 'Leaderboard' : 'Evaluate', deploy: 'Deploy',
    test: 'Test model', playground: 'Test model', export: 'Export',
  }
  return names[stage] ?? stage
}

export function runFlow(run: Experiment): Flow | null {
  if (run.framework === 'finetune') return 'finetune'
  if (run.framework === 'python') return null
  if (['pytorch', 'keras'].includes(run.framework)) return 'neural'
  return run.algorithm === 'automl' || run.config.automl ? 'automl' : 'classic'
}

export function accepts(flow: Flow, format: string) {
  if (format === 'images') return flow === 'neural'
  if (format === 'text') return flow === 'finetune'
  return true
}


export function projectSections(flow: Flow) {
  const llm = flow === 'finetune'
  const neural = flow === 'neural'
  return [
    { label: 'Overview', views: ['overview'] },
    { label: 'Data', views: ['data', 'eda'] },
    { label: 'Pipelines', views: [llm ? 'format' : neural ? 'transform' : 'preprocessing'] },
    { label: 'Build', views: llm ? ['base', 'finetune'] : ['model'] },
    { label: 'Experiments', views: llm ? ['experiments', 'training'] : ['experiments', 'training', 'evaluation'] },
    { label: 'Models', views: [llm ? 'playground' : 'test', 'export', 'deploy'] },
  ]
}
