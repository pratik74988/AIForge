import { vi } from 'vitest'

export const API_URL = 'http://127.0.0.1:8000'

export const testUser = {
  id: '11111111-1111-4111-8111-111111111111',
  email: 'alice@example.com',
  is_active: true,
  created_at: '2026-12-26T10:00:00Z',
  updated_at: '2026-12-26T10:00:00Z',
}

export const authResponse = {
  access_token: 'test-access-token',
  token_type: 'bearer',
  user: testUser,
}

export const projectOne = {
  id: '22222222-2222-4222-8222-222222222221',
  user_id: testUser.id,
  name: 'Customer Churn',
  description: 'Predict churn from account activity.',
  created_at: '2026-12-26T10:05:00Z',
  updated_at: '2026-12-26T10:05:00Z',
  training_runs_count: 3,
  registered_models_count: 1,
  active_deployments_count: 1,
  failed_deployments_count: 0,
}

export const projectTwo = {
  id: '22222222-2222-4222-8222-222222222222',
  user_id: testUser.id,
  name: 'Fraud Detection',
  description: 'Detect fraudulent transactions.',
  created_at: '2026-12-26T10:06:00Z',
  updated_at: '2026-12-26T10:06:00Z',
  training_runs_count: 0,
  registered_models_count: 0,
  active_deployments_count: 0,
  failed_deployments_count: 0,
}

export function dashboardFor(project) {
  return {
    project,
    overview: {
      training_runs: project.training_runs_count,
      registered_models: project.registered_models_count,
      active_deployments: project.active_deployments_count,
      failed_deployments: project.failed_deployments_count,
    },
    training_runs: [],
    registered_models: [],
    deployments: [],
  }
}

export const datasetProfile = {
  dataset: { rows: 1200, columns: 6, missing_cells: 0 },
  columns: [
    { name: 'tenure', dtype: 'int64', role: 'numeric', missing: 0 },
    { name: 'monthly_charges', dtype: 'float64', role: 'numeric', missing: 0 },
    { name: 'churn', dtype: 'int64', role: 'target', missing: 0 },
  ],
  target: 'churn',
  task_type: 'classification',
}

export const trainingSpec = {
  task: { type: 'classification', target: 'churn' },
  model: { framework: 'sklearn', template: 'classification', algorithm: 'logistic_regression' },
  preprocessing: { steps: ['impute', 'scale'] },
  split: { strategy: 'stratified', test_size: 0.2, random_state: 42 },
  evaluation: { primary_metric: 'f1', metrics: ['accuracy', 'f1'] },
  hyperparameters: { C: 1.0 },
}

export const compliancePass = {
  approved: true,
  requires_human_approval: false,
  errors: [],
  warnings: [],
}

export const complianceRequiresApproval = {
  approved: true,
  requires_human_approval: true,
  errors: [],
  warnings: [
    {
      code: 'HUMAN_APPROVAL_REQUIRED',
      message: 'Compliance warnings require explicit human approval.',
    },
  ],
}

export const complianceRejected = {
  approved: false,
  requires_human_approval: false,
  errors: [
    {
      code: 'DISALLOWED_ALGORITHM',
      message: 'Algorithm is not permitted by policy.',
    },
  ],
  warnings: [],
}

export function planResponse(status, compliance = compliancePass) {
  return {
    status,
    attempts_used: status === 'REJECTED' ? 2 : 1,
    max_attempts: 2,
    proposed_spec: trainingSpec,
    original_spec: trainingSpec,
    recommendations: [],
    requires_approval: compliance.requires_human_approval,
    compliance,
  }
}

export const compileResponse = {
  status: 'compiled',
  template: 'classification',
  algorithm: 'logistic_regression',
  preprocessing_steps: ['impute', 'scale'],
  hyperparameters: { C: 1.0 },
  evaluation_metrics: ['accuracy', 'f1'],
  primary_metric: 'f1',
}

export const trainingResponse = {
  status: 'completed',
  metrics: { accuracy: 0.91, f1: 0.87 },
  execution_time_seconds: 1.42,
  tracking: {
    run_id: 'run-abcdef12',
    experiment_id: '1',
    status: 'FINISHED',
    artifacts: ['model'],
  },
}

export const registeredModel = {
  name: 'aiforge-aiforge-run-abcdef12',
  version: 1,
  description: 'AIForge model trained in experiment aiforge.',
}

export function deploymentResponse(status = 'PENDING', overrides = {}) {
  return {
    deployment_id: '33333333-3333-4333-8333-333333333331',
    deployment_name: 'aiforge-abcdef12',
    namespace: 'default',
    model_name: registeredModel.name,
    model_version: 1,
    model_uri: `models:/${registeredModel.name}/1`,
    storage_uri: 'pvc://aiforge-model-artifacts/aiforge-abcdef12',
    status,
    endpoint: status === 'READY' ? 'http://aiforge-abcdef12.default.example.com' : null,
    failure_reason: status === 'FAILED' ? 'Insufficient memory: predictor pod OOMKilled' : null,
    status_message: status === 'READY' ? 'InferenceService is ready.' : 'Provisioning predictor.',
    created_at: '2026-12-26T10:20:00Z',
    updated_at: '2026-12-26T10:20:00Z',
    ...overrides,
  }
}

export function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

/**
 * Route a mocked global.fetch by URL path+method. Handlers receive (url, options).
 */
export function mockFetch(handlers) {
  const calls = []
  const fetchMock = vi.fn(async (input, options = {}) => {
    const url = typeof input === 'string' ? input : input.url
    const method = (options.method || 'GET').toUpperCase()
    calls.push({ url, options })
    const key = `${method} ${new URL(url, API_URL).pathname}`
    const matched = Object.entries(handlers).find(([pattern]) =>
      pattern instanceof RegExp ? pattern.test(key) : pattern === key
    )
    const handler = matched ? matched[1] : handlers[method] || handlers['*']
    if (!handler) {
      throw new Error(`Unexpected fetch: ${key}`)
    }
    const resolved = Array.isArray(handler)
      ? handler.shift() ?? handler[handler.length - 1]
      : handler
    return typeof resolved === 'function'
      ? resolved(url, options, calls)
      : resolved
  })
  vi.stubGlobal('fetch', fetchMock)
  return { fetchMock, calls }
}
