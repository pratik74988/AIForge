import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import App from './App'
import { AuthProvider } from './AuthProvider'
import { setAuthToken } from '../services/api'
import {
  compileResponse,
  compliancePass,
  complianceRejected,
  complianceRequiresApproval,
  dashboardFor,
  datasetProfile,
  deploymentResponse,
  jsonResponse,
  mockFetch,
  planResponse,
  projectOne,
  registeredModel,
  testUser,
  trainingResponse,
} from '../test/fixtures'

const baseHandlers = (overrides = {}) => ({
  'GET /api/auth/me': jsonResponse(testUser),
  'GET /api/projects': jsonResponse([projectOne]),
  [`GET /api/projects/${projectOne.id}/dashboard`]: jsonResponse(
    dashboardFor(projectOne)
  ),
  'POST /api/analyze': jsonResponse(datasetProfile),
  [/^GET \/api\/pipeline\/plan\/status\//]: jsonResponse({
    request_id: 'req-1',
    stage: 'GENERATING_PLAN',
    attempt_number: 1,
    max_attempts: 2,
    message: 'Generating initial TrainingSpec.',
  }),
  ...overrides,
})

async function startWorkflow(overrides = {}, { withPlan = false } = {}) {
  setAuthToken('test-token')
  const user = userEvent.setup()
  const helpers = mockFetch(baseHandlers(overrides))
  const { container } = render(
    <AuthProvider>
      <App />
    </AuthProvider>
  )

  await user.click(await screen.findByRole('button', { name: /Open Project/i }))
  await user.click(
    await screen.findByRole('button', { name: /Build \/ Train Pipeline/i })
  )

  const csv = new File(['tenure,churn\n1,0\n2,1\n'], 'churn.csv', {
    type: 'text/csv',
  })
  await user.upload(container.querySelector('input[type="file"]'), csv)
  await user.click(screen.getByRole('button', { name: /Analyze dataset/i }))
  expect(
    await screen.findByText('Dataset profile created successfully.')
  ).toBeInTheDocument()

  if (withPlan) {
    await user.click(
      screen.getByRole('button', { name: /Generate & validate plan/i })
    )
  }

  return { user, ...helpers }
}

async function approveAndCompile(user) {
  const checkbox = screen.getByRole('checkbox', {
    name: /explicitly approve this proposed specification/i,
  })
  await user.click(checkbox)
  const compileButton = screen.getByRole('button', { name: /Compile pipeline/i })
  await waitFor(() => expect(compileButton).toBeEnabled())
  await user.click(compileButton)
  await screen.findByRole('button', { name: /Start model training/i })
}

async function reachTraining(overrides = {}) {
  const helpers = await startWorkflow(
    {
      'POST /api/pipeline/plan': jsonResponse(
        planResponse('COMPLIANT', compliancePass)
      ),
      'POST /api/pipeline/compile': jsonResponse(compileResponse),
      ...overrides,
    },
    { withPlan: true }
  )
  await screen.findByText('Policy checks passed')
  await approveAndCompile(helpers.user)
  return helpers
}

describe('workflow integration', () => {
  it('handles planner-compliance success through compile', async () => {
    const { user } = await startWorkflow(
      {
        'POST /api/pipeline/plan': jsonResponse(
          planResponse('COMPLIANT', compliancePass)
        ),
        'POST /api/pipeline/compile': jsonResponse(compileResponse),
      },
      { withPlan: true }
    )

    expect(await screen.findByText('Policy checks passed')).toBeInTheDocument()
    expect(
      screen.getByText(/0 error\(s\) · 0 warning\(s\) · 1 attempt\(s\)/)
    ).toBeInTheDocument()

    const compileButton = screen.getByRole('button', { name: /Compile pipeline/i })
    expect(compileButton).toBeDisabled()
    await approveAndCompile(user)
  })

  it('blocks compilation for REQUIRES_APPROVAL', async () => {
    const { user } = await startWorkflow(
      {
        'POST /api/pipeline/plan': jsonResponse(
          planResponse('REQUIRES_APPROVAL', complianceRequiresApproval)
        ),
      },
      { withPlan: true }
    )

    expect(
      await screen.findByText('Additional human approval required')
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'Additional policy approval is required. The compile action remains blocked.'
      )
    ).toBeInTheDocument()

    await user.click(
      screen.getByRole('checkbox', {
        name: /explicitly approve this proposed specification/i,
      })
    )
    expect(
      screen.getByRole('button', { name: /Compile pipeline/i })
    ).toBeDisabled()
  })

  it('blocks compilation for REJECTED and shows compliance violations', async () => {
    await startWorkflow(
      {
        'POST /api/pipeline/plan': jsonResponse(
          planResponse('REJECTED', complianceRejected)
        ),
      },
      { withPlan: true }
    )

    expect(
      await screen.findByText('Plan rejected by compliance')
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'Compilation is blocked because hard compliance violations remain after 2 attempt(s).'
      )
    ).toBeInTheDocument()
    expect(screen.getByText('DISALLOWED_ALGORITHM:')).toBeInTheDocument()
    expect(
      screen.getByText('Algorithm is not permitted by policy.')
    ).toBeInTheDocument()
  })

  it('handles training success', async () => {
    const { user, fetchMock } = await reachTraining({
      'POST /api/pipeline/train': jsonResponse(trainingResponse),
      'GET /api/experiments/runs': jsonResponse({ count: 0, runs: [] }),
    })

    await user.click(screen.getByRole('button', { name: /Start model training/i }))

    expect(
      await screen.findByText('Training completed successfully')
    ).toBeInTheDocument()
    expect(screen.getByText('0.9100')).toBeInTheDocument()
    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).includes('/api/pipeline/train')
      )
    ).toBe(true)
  })

  it('surfaces training failure', async () => {
    const { user } = await reachTraining({
      'POST /api/pipeline/train': jsonResponse(
        { detail: 'Compliance validation reported errors.' },
        422
      ),
    })

    await user.click(screen.getByRole('button', { name: /Start model training/i }))

    expect(
      await screen.findByText('Compliance validation reported errors.')
    ).toBeInTheDocument()
    expect(
      screen.queryByText('Training completed successfully')
    ).not.toBeInTheDocument()
  })

  it('handles deployment success through polling', async () => {
    const { user } = await reachTraining({
      'POST /api/pipeline/train': jsonResponse(trainingResponse),
      'GET /api/experiments/runs': jsonResponse({ count: 0, runs: [] }),
      'POST /api/models/register': jsonResponse(registeredModel, 201),
      'POST /api/models/deploy': jsonResponse(deploymentResponse('DEPLOYING'), 202),
      'GET /api/deployments/aiforge-abcdef12': jsonResponse(
        deploymentResponse('READY')
      ),
    })

    await user.click(screen.getByRole('button', { name: /Start model training/i }))
    await screen.findByText('Training completed successfully')
    const deployButton = screen.getByRole('button', { name: /Deploy model/i })
    await waitFor(() => expect(deployButton).toBeEnabled())
    await user.click(deployButton)
    expect(
      await screen.findByText('Model deployed successfully', {}, { timeout: 5000 })
    ).toBeInTheDocument()
    expect(
      screen.getByText('http://aiforge-abcdef12.default.example.com')
    ).toBeInTheDocument()
  })

  it('surfaces deployment failure reason', async () => {
    const { user } = await reachTraining({
      'POST /api/pipeline/train': jsonResponse(trainingResponse),
      'GET /api/experiments/runs': jsonResponse({ count: 0, runs: [] }),
      'POST /api/models/register': jsonResponse(registeredModel, 201),
      'POST /api/models/deploy': jsonResponse(deploymentResponse('FAILED'), 202),
      'GET /api/deployments/aiforge-abcdef12': jsonResponse(
        deploymentResponse('FAILED')
      ),
    })

    await user.click(screen.getByRole('button', { name: /Start model training/i }))
    await screen.findByText('Training completed successfully')
    const deployButton = screen.getByRole('button', { name: /Deploy model/i })
    await waitFor(() => expect(deployButton).toBeEnabled())
    await user.click(deployButton)

    expect(
      await screen.findByText('Model deployment failed', {}, { timeout: 5000 })
    ).toBeInTheDocument()
    expect(
      screen.getByText('Insufficient memory: predictor pod OOMKilled')
    ).toBeInTheDocument()
  })
})
