import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useDeploymentPolling } from './useDeploymentPolling'
import { deploymentResponse, jsonResponse } from '../test/fixtures'

describe('useDeploymentPolling', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('stops polling and reports success when the deployment becomes READY', async () => {
    const ready = deploymentResponse('READY')
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(ready))
    vi.stubGlobal('fetch', fetchMock)
    const onUpdate = vi.fn()

    const { result } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: 'aiforge-abcdef12',
        initialDeployment: deploymentResponse('DEPLOYING'),
        onUpdate,
      })
    )

    expect(result.current.isPolling).toBe(true)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })

    expect(result.current.deployment.status).toBe('READY')
    expect(result.current.deployment.endpoint).toBe(ready.endpoint)
    expect(result.current.isPolling).toBe(false)
    expect(onUpdate).toHaveBeenCalledWith(ready)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000)
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('exposes the backend failure reason for FAILED deployments', async () => {
    const failed = deploymentResponse('FAILED')
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(failed))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: failed.deployment_name,
        initialDeployment: deploymentResponse('DEPLOYING'),
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })

    expect(result.current.deployment.status).toBe('FAILED')
    expect(result.current.deployment.failure_reason).toBe(
      'Insufficient memory: predictor pod OOMKilled'
    )
    expect(result.current.isPolling).toBe(false)
  })

  it('stops polling on TIMEOUT from backend or local attempt exhaustion', async () => {
    const timedOut = deploymentResponse('TIMEOUT', {
      failure_reason: 'InferenceService readiness timed out after 300s.',
    })
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(timedOut))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: timedOut.deployment_name,
        initialDeployment: deploymentResponse('DEPLOYING'),
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    expect(result.current.deployment.status).toBe('TIMEOUT')
    expect(result.current.isPolling).toBe(false)

    // Local timeout when maxAttempts is exhausted without a terminal status.
    const deploying = deploymentResponse('DEPLOYING')
    const localFetch = vi.fn().mockResolvedValue(jsonResponse(deploying))
    vi.stubGlobal('fetch', localFetch)

    const { result: localResult } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: deploying.deployment_name,
        initialDeployment: deploying,
        maxAttempts: 1,
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000)
    })
    expect(localResult.current.deployment.status).toBe('TIMEOUT')
    expect(localResult.current.deployment.failure_reason).toMatch(/timed out/i)
    expect(localResult.current.isPolling).toBe(false)
  })

  it('aborts outstanding requests on unmount', async () => {
    let capturedSignal = null
    let resolveFetch = null
    const fetchMock = vi.fn(
      (_url, options) =>
        new Promise((resolve) => {
          capturedSignal = options.signal
          resolveFetch = resolve
        })
    )
    vi.stubGlobal('fetch', fetchMock)
    const onUpdate = vi.fn()

    const { unmount } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: 'aiforge-abcdef12',
        initialDeployment: deploymentResponse('DEPLOYING'),
        onUpdate,
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(capturedSignal.aborted).toBe(false)

    unmount()
    expect(capturedSignal.aborted).toBe(true)

    await act(async () => {
      resolveFetch(jsonResponse(deploymentResponse('READY')))
    })
    expect(onUpdate).not.toHaveBeenCalled()
  })

  it('pauses polling with an error after repeated network failures', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new Error('Network unreachable'))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() =>
      useDeploymentPolling({
        apiBase: 'http://127.0.0.1:8000',
        deploymentName: 'aiforge-abcdef12',
        initialDeployment: deploymentResponse('DEPLOYING'),
      })
    )

    await act(async () => {
      // Initial 2000ms + 3 backoff intervals (3000, 4500, 6000ms capped).
      await vi.advanceTimersByTimeAsync(20000)
    })

    expect(fetchMock).toHaveBeenCalledTimes(4)
    expect(result.current.pollError).toBe('Network unreachable')
    expect(result.current.isPolling).toBe(false)
  })

  it('does not create duplicate polling loops on re-render', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(deploymentResponse('DEPLOYING')))
    vi.stubGlobal('fetch', fetchMock)
    const onUpdate = vi.fn()

    const props = {
      apiBase: 'http://127.0.0.1:8000',
      deploymentName: 'aiforge-abcdef12',
      initialDeployment: deploymentResponse('DEPLOYING'),
      onUpdate,
    }

    const callbacks = [onUpdate]
    const { rerender } = renderHook((p) => useDeploymentPolling(p), {
      initialProps: props,
    })

    // New callback identity and parent re-renders must not spawn another loop.
    for (let i = 0; i < 3; i += 1) {
      const next = vi.fn()
      callbacks.push(next)
      rerender({ ...props, onUpdate: next })
    }

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2600)
    })
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(callbacks.reduce((total, fn) => total + fn.mock.calls.length, 0)).toBe(2)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000)
    })
    expect(fetchMock.mock.calls.length).toBeLessThanOrEqual(5)
  })
})
