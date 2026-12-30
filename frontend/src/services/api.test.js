import { describe, expect, it, vi } from 'vitest'
import {
  API_BASE_URL,
  getAuthToken,
  setAuthToken,
  setUnauthorizedHandler,
} from './api'
import { loginUser } from './authService'
import { deployModelRequest, getDeploymentStatus } from './deploymentService'
import { listExperimentRuns } from './experimentService'
import { jsonResponse, mockFetch, testUser } from '../test/fixtures'

describe('API service boundary', () => {
  it('sends auth headers and returns parsed responses', async () => {
    setAuthToken('token-abc')
    const { calls } = mockFetch({
      'POST /api/auth/login': jsonResponse({
        access_token: 'token-abc',
        token_type: 'bearer',
        user: testUser,
      }),
    })

    const result = await loginUser({ email: testUser.email, password: 'Password123!' })

    expect(result.user.email).toBe(testUser.email)
    expect(calls[0].url).toBe(`${API_BASE_URL}/api/auth/login`)
    expect(calls[0].options.headers.Authorization).toBe('Bearer token-abc')
    expect(JSON.parse(calls[0].options.body)).toEqual({
      email: testUser.email,
      password: 'Password123!',
    })
  })

  it('clears token and invokes unauthorized handler on 401', async () => {
    setAuthToken('expired-token')
    const onUnauthorized = vi.fn()
    setUnauthorizedHandler(onUnauthorized)
    mockFetch({
      'GET /api/experiments/runs': jsonResponse(
        { detail: 'Could not validate credentials' },
        401
      ),
    })

    await expect(listExperimentRuns()).rejects.toThrow(
      'Could not validate credentials'
    )

    expect(getAuthToken()).toBe('')
    expect(onUnauthorized).toHaveBeenCalledTimes(1)
    setUnauthorizedHandler(null)
  })

  it('does not clear token on 403 forbidden', async () => {
    setAuthToken('token-abc')
    const onUnauthorized = vi.fn()
    setUnauthorizedHandler(onUnauthorized)
    mockFetch({
      'GET /api/experiments/runs': jsonResponse(
        { detail: 'Not permitted for this project' },
        403
      ),
    })

    await expect(listExperimentRuns()).rejects.toThrow(
      'Not permitted for this project'
    )

    expect(getAuthToken()).toBe('token-abc')
    expect(onUnauthorized).not.toHaveBeenCalled()
    setUnauthorizedHandler(null)
  })

  it('surfaces 404 and 409 details as errors', async () => {
    mockFetch({
      'GET /api/deployments/missing': jsonResponse(
        { detail: "Deployment 'missing' not found" },
        404
      ),
      'POST /api/models/deploy': jsonResponse(
        {
          detail:
            "Deployment 'aiforge-demo' already exists in namespace 'default'.",
        },
        409
      ),
    })

    await expect(getDeploymentStatus('missing')).rejects.toThrow(
      "Deployment 'missing' not found"
    )
    await expect(
      deployModelRequest({
        modelName: 'demo',
        version: 1,
        deploymentName: 'aiforge-demo',
      })
    ).rejects.toThrow('already exists')
  })

  it('extracts the message from structured quota and name-conflict errors', async () => {
    const quota = {
      code: 'DEPLOYMENT_QUOTA_EXCEEDED',
      message: 'You have reached your active deployment limit of 2.',
      limit: 2,
      active_count: 2,
    }
    const nameConflict = {
      code: 'DEPLOYMENT_NAME_CONFLICT',
      message: "Deployment 'aiforge-demo' already exists in namespace 'default'.",
      deployment_name: 'aiforge-demo',
      namespace: 'default',
    }
    const { fetchMock } = mockFetch({
      'POST /api/models/deploy': [
        jsonResponse({ detail: quota }, 429),
        jsonResponse({ detail: nameConflict }, 409),
      ],
    })

    const payload = {
      modelName: 'demo',
      version: 1,
      deploymentName: 'aiforge-demo',
    }

    await expect(deployModelRequest(payload)).rejects.toThrow(quota.message)
    await expect(deployModelRequest(payload)).rejects.toThrow(
      nameConflict.message
    )
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('formats validation error arrays and falls back on empty errors', async () => {
    mockFetch({
      'GET /api/experiments/runs': jsonResponse(
        { detail: [{ msg: 'Field required' }, { msg: 'Invalid value' }] },
        422
      ),
    })
    await expect(listExperimentRuns()).rejects.toThrow(
      'Field required; Invalid value'
    )

    mockFetch({
      'GET /api/experiments/runs': jsonResponse({}, 500),
    })
    await expect(listExperimentRuns()).rejects.toThrow('Request failed')
  })
})
