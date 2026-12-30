import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { ProjectDashboard } from '../projects/ProjectDashboard'
import { jsonResponse, mockFetch, projectOne } from '../../test/fixtures'
import { MonitoringDashboard } from './MonitoringDashboard'

const DEPLOYMENT_ID = '33333333-3333-4333-8333-333333333331'
const REF_ID = '44444444-4444-4444-8444-444444444441'
const REPORT_ID = '55555555-5555-4555-8555-555555555551'

const deployment = {
  id: DEPLOYMENT_ID,
  model_name: 'aiforge-churn',
  model_version: 3,
  kserve_deployment_name: 'aiforge-churn-v3',
  namespace: 'default',
  status: 'READY',
  monitoring_enabled: true,
}

const config = {
  id: 'cfg-1',
  deployment_id: DEPLOYMENT_ID,
  project_id: projectOne.id,
  user_id: '11111111-1111-4111-8111-111111111111',
  enabled: true,
  capture_enabled: true,
  capture_sampling_rate: 0.5,
  excluded_columns: ['email'],
  capture_features: false,
  schedule_interval_minutes: 60,
  capture_retention_days: 30,
  report_retention_days: 90,
  reference_dataset_id: REF_ID,
  created_at: '2026-12-28T10:00:00Z',
  updated_at: '2026-12-28T11:00:00Z',
}

const referenceDataset = {
  id: REF_ID,
  project_id: projectOne.id,
  user_id: config.user_id,
  deployment_id: DEPLOYMENT_ID,
  name: 'churn_baseline',
  version: 2,
  source_type: 'manual_upload',
  row_count: 500,
  target_column: 'churn',
  task_type: 'classification',
  artifact_uri: 'runs:/run-1/baseline.csv',
  fingerprint_sha256: 'a'.repeat(64),
  created_at: '2026-12-28T09:00:00Z',
}

const driftReport = {
  id: REPORT_ID,
  deployment_id: DEPLOYMENT_ID,
  project_id: projectOne.id,
  user_id: config.user_id,
  reference_dataset_id: REF_ID,
  report_type: 'data_drift',
  status: 'COMPLETED',
  trigger: 'manual',
  reference_rows: 500,
  current_rows: 240,
  ground_truth_rows: 32,
  drift_detected: true,
  drift_share: 0.4,
  performance_degraded: null,
  summary_json: {
    drift_detected: true,
    drift_share: 0.4,
    reference_rows: 500,
    current_rows: 240,
    drifted_columns: [
      { column: 'monthly_charges', drift_detected: true, drift_score: 0.82 },
      { column: 'tenure', drift_detected: false, drift_score: 0.12 },
    ],
  },
  html_artifact_uri: `runs:/run-1/reports/${DEPLOYMENT_ID}/drift_report.html`,
  json_artifact_uri: `runs:/run-1/reports/${DEPLOYMENT_ID}/drift_report.json`,
  created_at: '2026-12-28T12:00:00Z',
  completed_at: '2026-12-28T12:01:00Z',
}

const summary = {
  deployment_id: DEPLOYMENT_ID,
  project_id: projectOne.id,
  kserve_deployment_name: deployment.kserve_deployment_name,
  model_version: 3,
  deployment_status: 'READY',
  monitoring_config: config,
  drift_status: 'DRIFT_DETECTED',
  drift_state: 'drift_detected',
  latest_report_id: REPORT_ID,
  latest_report_status: 'COMPLETED',
  latest_report_at: driftReport.created_at,
  latest_report_completed_at: driftReport.completed_at,
  latest_report_summary: driftReport.summary_json,
}

const unavailableMetrics = {
  deployment_id: DEPLOYMENT_ID,
  range: '1h',
  prometheus_available: false,
  error: 'Prometheus unavailable: Connection refused',
  request_rate: null,
  error_rate: null,
  latency_p50: null,
  latency_p95: null,
  latency_p99: null,
  cpu_usage: null,
  memory_bytes: null,
  pod_status: 'READY',
  series: {},
}

const availableMetrics = {
  ...unavailableMetrics,
  prometheus_available: true,
  error: null,
  request_rate: 2.5,
  error_rate: 0.02,
  latency_p50: 0.04,
  latency_p95: 0.12,
  latency_p99: 0.25,
}

function defaultHandlers(overrides = {}) {
  return {
    [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/summary`]: jsonResponse(
      summary
    ),
    [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/config`]:
      jsonResponse(config),
    [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/metrics`]: jsonResponse(
      unavailableMetrics
    ),
    [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reports`]:
      jsonResponse([driftReport]),
    [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reference-datasets`]:
      jsonResponse([referenceDataset]),
    ...overrides,
  }
}

async function openSection(user, name) {
  await user.click(
    screen.getByRole('button', { name: new RegExp(name, 'i') })
  )
}

describe('MonitoringDashboard', () => {
  it('shows deployment context, drift state and explicit Prometheus unavailability', async () => {
    mockFetch(defaultHandlers())
    render(
      <MonitoringDashboard
        project={projectOne}
        deployment={deployment}
        onBack={vi.fn()}
      />
    )

    expect(
      await screen.findByText('aiforge-churn-v3')
    ).toBeInTheDocument()
    expect(screen.getByText('Drift detected')).toBeInTheDocument()
    expect(await screen.findByText('Metrics unavailable')).toBeInTheDocument()
    expect(screen.getByText('Prometheus unavailable: Connection refused')).toBeInTheDocument()
    const metricsPanel = screen.getByText('Operational metrics').closest('section')
    expect(within(metricsPanel).getAllByText('Unavailable')).toHaveLength(7)
    expect(screen.queryByText('0.000 req/s')).not.toBeInTheDocument()
    expect(screen.getByText('PREDICTION CAPTURE')).toBeInTheDocument()
    expect(screen.getByText('Enabled')).toBeInTheDocument()
  })

  it('renders real Prometheus metrics when available', async () => {
    mockFetch(
      defaultHandlers({
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/metrics`]:
          jsonResponse(availableMetrics),
      })
    )
    render(<MonitoringDashboard deployment={deployment} />)

    expect(await screen.findByText('Monitoring metrics available')).toBeInTheDocument()
    expect(screen.getByText('2.500 req/s')).toBeInTheDocument()
    expect(screen.getByText('2.00%')).toBeInTheDocument()
    expect(screen.getByText('120 ms')).toBeInTheDocument()
  })

  it('shows drift summary, drifted columns, history and downloads reports', async () => {
    const user = userEvent.setup()
    const urlSpy = vi.fn(() => 'blob:report')
    URL.createObjectURL = urlSpy
    URL.revokeObjectURL = vi.fn()
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {})
    const { fetchMock } = mockFetch(
      defaultHandlers({
        [`GET /api/monitoring/reports/${REPORT_ID}/artifact`]: [
          new Response('<html>Drift report</html>', {
            status: 200,
            headers: { 'Content-Type': 'text/html' },
          }),
          jsonResponse({ metrics: [] }),
        ],
      })
    )

    render(<MonitoringDashboard deployment={deployment} />)
    await screen.findByText('aiforge-churn-v3')
    await openSection(user, 'Drift')

    expect(await screen.findAllByText('40.00%')).toHaveLength(2)
    expect(screen.getByText(/monthly_charges · 0\.820/)).toBeInTheDocument()
    expect(screen.queryByText(/tenure · 0\.120/)).not.toBeInTheDocument()
    expect(screen.getByText('churn_baseline')).toBeInTheDocument()
    expect(screen.getByText('COMPLETED')).toBeInTheDocument()

    await user.click(screen.getAllByRole('button', { name: 'HTML' })[0])
    await waitFor(() => expect(urlSpy).toHaveBeenCalled())
    expect(clickSpy).toHaveBeenCalled()

    await user.click(screen.getAllByRole('button', { name: 'JSON' })[0])
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some((call) =>
          call[0].includes(`/reports/${REPORT_ID}/artifact?format=json`)
        )
      ).toBe(true)
    )
  })

  it('triggers on-demand drift evaluation with a selected reference dataset', async () => {
    const user = userEvent.setup()
    const { fetchMock } = mockFetch(
      defaultHandlers({
        [`POST /api/monitoring/deployments/${DEPLOYMENT_ID}/evaluate`]:
          jsonResponse(driftReport, 202),
      })
    )
    render(<MonitoringDashboard deployment={deployment} />)
    await screen.findByText('aiforge-churn-v3')
    await openSection(user, 'Drift')

    await user.click(await screen.findByRole('button', { name: 'Run evaluation' }))
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some((call) =>
          call[0].includes(`/evaluate?reference_dataset_id=${REF_ID}`)
        )
      ).toBe(true)
    )
    expect(
      await screen.findByText(/Drift evaluation completed: drift detected/i)
    ).toBeInTheDocument()
  })

  it('distinguishes unavailable prediction data from zero activity', async () => {
    const user = userEvent.setup()
    const handlers = defaultHandlers({
      [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reports`]:
        jsonResponse([]),
    })
    mockFetch(handlers)
    const { rerender } = render(<MonitoringDashboard deployment={deployment} />)
    await screen.findByText('aiforge-churn-v3')
    await openSection(user, 'Predictions')

    expect(await screen.findByText('Capture counts unavailable')).toBeInTheDocument()
    expect(screen.queryByText('0')).not.toBeInTheDocument()

    handlers[`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reports`] =
      jsonResponse([
        { ...driftReport, current_rows: 0, ground_truth_rows: 0 },
      ])
    rerender(<MonitoringDashboard deployment={deployment} />)
    await user.click(screen.getByRole('button', { name: /Refresh/i }))

    expect(await screen.findAllByText('0')).toHaveLength(2)
    expect(
      screen.getByText(/Zero predictions were captured in that evaluation window/i)
    ).toBeInTheDocument()
    expect(
      screen.getByText(/No ground-truth labels have been recorded yet/i)
    ).toBeInTheDocument()
  })

  it('lists and registers reference datasets', async () => {
    const user = userEvent.setup()
    const { fetchMock } = mockFetch(
      defaultHandlers({
        [`POST /api/monitoring/deployments/${DEPLOYMENT_ID}/reference-dataset`]:
          [jsonResponse({ ...referenceDataset, name: 'new_baseline', version: 3 }, 201)],
      })
    )
    render(<MonitoringDashboard deployment={deployment} />)
    await screen.findByText('aiforge-churn-v3')
    await openSection(user, 'Reference datasets')

    expect(await screen.findByText('churn_baseline')).toBeInTheDocument()
    expect(screen.getByText('500')).toBeInTheDocument()

    const file = new File(['a,b\n1,2\n'], 'new_baseline.csv', { type: 'text/csv' })
    await user.upload(screen.getByLabelText(/CSV FILE/i), file)
    await user.type(screen.getByPlaceholderText(/Defaults to file name/i), 'new_baseline')
    await user.clear(screen.getByLabelText(/VERSION/i))
    await user.type(screen.getByLabelText(/VERSION/i), '3')
    await user.click(screen.getByRole('button', { name: /Register dataset/i }))

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          (call) =>
            call[0].includes('/reference-dataset') &&
            (call[1].method || 'GET').toUpperCase() === 'POST'
        )
      ).toBe(true)
    )
    expect(
      await screen.findByText(/Registered new_baseline v3/i)
    ).toBeInTheDocument()
  })

  it('saves capture settings and rotates ingest token with confirmation', async () => {
    const user = userEvent.setup()
    const updatedConfig = { ...config, capture_features: true, excluded_columns: ['email', 'phone'] }
    const rawToken = 'one-time-raw-ingest-token'
    const { fetchMock } = mockFetch(
      defaultHandlers({
        [`PUT /api/monitoring/deployments/${DEPLOYMENT_ID}/config`]:
          jsonResponse(updatedConfig),
        [`POST /api/monitoring/deployments/${DEPLOYMENT_ID}/ingest-token/rotate`]:
          jsonResponse({ token: rawToken }),
      })
    )
    render(<MonitoringDashboard deployment={deployment} />)
    await screen.findByText('aiforge-churn-v3')
    await openSection(user, 'Configuration')

    expect(await screen.findByText(/Capture & evaluation settings/i)).toBeInTheDocument()
    await user.click(screen.getByRole('checkbox', { name: /Enable feature capture/i }))
    await user.type(screen.getByPlaceholderText('email, ssn'), ', phone')
    await user.click(screen.getByRole('button', { name: /Save settings/i }))

    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          (call) =>
            call[0].includes('/config') &&
            (call[1].method || 'GET').toUpperCase() === 'PUT' &&
            call[1].body instanceof FormData &&
            call[1].body.get('capture_features') === 'true' &&
            call[1].body.get('excluded_columns') === 'email,phone'
        )
      ).toBe(true)
    )
    expect(
      await screen.findByText(/Monitoring configuration saved/i)
    ).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /Rotate ingest token/i }))
    const dialog = screen.getByRole('dialog')
    expect(
      within(dialog).getByText(/predictor will restart/i)
    ).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Rotate token' }))

    expect(await screen.findByText(rawToken)).toBeInTheDocument()
    expect(screen.queryByText(/token_hash/i)).not.toBeInTheDocument()
    expect(
      fetchMock.mock.calls.some(
        (call) =>
          call[0].includes('/ingest-token/rotate') &&
          (call[1].method || 'GET').toUpperCase() === 'POST'
      )
    ).toBe(true)
  })

  it('handles section API failures without rendering fabricated metrics', async () => {
    mockFetch(
      defaultHandlers({
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/summary`]:
          jsonResponse({ detail: 'Summary failed' }, 500),
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/config`]:
          jsonResponse({ detail: 'Config not found' }, 404),
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/metrics`]:
          jsonResponse({ detail: 'Metrics failed' }, 503),
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reports`]:
          jsonResponse({ detail: 'Reports failed' }, 500),
        [`GET /api/monitoring/deployments/${DEPLOYMENT_ID}/reference-datasets`]:
          jsonResponse({ detail: 'Reference failed' }, 500),
      })
    )
    render(<MonitoringDashboard deployment={deployment} />)

    expect(await screen.findByText('Summary failed')).toBeInTheDocument()
    expect(screen.getByText('Metrics unavailable')).toBeInTheDocument()
    const metricsPanel = screen.getByText('Operational metrics').closest('section')
    expect(within(metricsPanel).getAllByText('Unavailable')).toHaveLength(7)
    expect(screen.getByText('Monitoring status')).toBeInTheDocument()
  })
})

describe('ProjectDashboard monitoring navigation', () => {
  it('opens monitoring from the deployments tab with the selected deployment', async () => {
    const user = userEvent.setup()
    mockFetch(defaultHandlers())
    render(
      <ProjectDashboard
        project={projectOne}
        dashboard={{
          project: projectOne,
          overview: {},
          training_runs: [],
          registered_models: [],
          deployments: [deployment],
        }}
        busy=""
        onRefreshDashboard={vi.fn()}
        onStartPipeline={vi.fn()}
        onDeleteDeployment={vi.fn()}
        onInspectRun={vi.fn()}
      />
    )

    await user.click(screen.getByRole('button', { name: /Deployments/i }))
    await user.click(
      within(screen.getByRole('table')).getByRole('button', { name: /Monitoring/i })
    )
    expect(await screen.findByText('aiforge-churn-v3')).toBeInTheDocument()
    expect(screen.getByText('Drift detected')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Back to deployments/i })).toBeInTheDocument()
  })
})
