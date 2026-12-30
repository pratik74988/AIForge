import { useState } from 'react'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { AuthProvider } from '../../app/AuthProvider'
import { useAuth } from '../../hooks/useAuth'
import { Login } from './Login'
import { Register } from './Register'
import { getAuthToken, setAuthToken } from '../../services/api'
import { authResponse, jsonResponse, mockFetch, testUser } from '../../test/fixtures'

function AuthProbe() {
  const auth = useAuth()
  const [mode, setMode] = useState('login')
  return (
    <div>
      <div data-testid="auth-state">
        {auth.initializing
          ? 'initializing'
          : auth.isAuthenticated
            ? `authenticated:${auth.user.email}`
            : 'anonymous'}
      </div>
      {mode === 'login' ? (
        <Login
          onLogin={auth.login}
          onSwitchToRegister={() => setMode('register')}
        />
      ) : (
        <Register
          onRegister={auth.register}
          onSwitchToLogin={() => setMode('login')}
        />
      )}
    </div>
  )
}

function renderAuth() {
  return render(
    <AuthProvider>
      <AuthProbe />
    </AuthProvider>
  )
}

describe('authentication', () => {
  it('logs in successfully and persists the session token', async () => {
    const user = userEvent.setup()
    const { fetchMock } = mockFetch({
      'POST /api/auth/login': jsonResponse(authResponse),
    })
    renderAuth()

    await user.type(screen.getByLabelText(/EMAIL/i), testUser.email)
    await user.type(screen.getByLabelText(/PASSWORD/i), 'Password123!')
    await user.click(screen.getByRole('button', { name: /Sign in/i }))

    await waitFor(() => {
      expect(screen.getByTestId('auth-state')).toHaveTextContent(
        `authenticated:${testUser.email}`
      )
    })
    expect(getAuthToken()).toBe('test-access-token')
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/api/auth/login'),
      expect.objectContaining({ method: 'POST' })
    )
  })

  it('shows backend error on invalid credentials', async () => {
    const user = userEvent.setup()
    mockFetch({
      'POST /api/auth/login': jsonResponse(
        { detail: 'Invalid email or password' },
        401
      ),
    })
    renderAuth()

    await user.type(screen.getByLabelText(/EMAIL/i), testUser.email)
    await user.type(screen.getByLabelText(/PASSWORD/i), 'wrong-password')
    await user.click(screen.getByRole('button', { name: /Sign in/i }))

    expect(await screen.findByText('Invalid email or password')).toBeInTheDocument()
    expect(screen.getByTestId('auth-state')).toHaveTextContent('anonymous')
    expect(getAuthToken()).toBe('')
  })

  it('registers successfully and displays backend registration failures', async () => {
    const user = userEvent.setup()
    const { fetchMock } = mockFetch({
      'POST /api/auth/register': [
        jsonResponse(authResponse, 201),
        jsonResponse({ detail: 'Email already registered' }, 400),
      ],
    })
    renderAuth()
    await user.click(screen.getByRole('button', { name: /Create an account/i }))

    await user.type(screen.getByLabelText(/^EMAIL$/i), testUser.email)
    await user.type(screen.getByLabelText(/PASSWORD \(MIN 8 CHARACTERS\)/i), 'Password123!')
    await user.type(screen.getByLabelText(/CONFIRM PASSWORD/i), 'Password123!')
    await user.click(screen.getByRole('button', { name: /Create account/i }))

    await waitFor(() => {
      expect(screen.getByTestId('auth-state')).toHaveTextContent(
        `authenticated:${testUser.email}`
      )
    })
    expect(getAuthToken()).toBe('test-access-token')

    // Client-side validation before touching the network.
    await user.clear(screen.getByLabelText(/PASSWORD \(MIN 8 CHARACTERS\)/i))
    await user.type(screen.getByLabelText(/PASSWORD \(MIN 8 CHARACTERS\)/i), 'short')
    await user.clear(screen.getByLabelText(/CONFIRM PASSWORD/i))
    await user.type(screen.getByLabelText(/CONFIRM PASSWORD/i), 'short')
    await user.click(screen.getByRole('button', { name: /Create account/i }))
    expect(
      screen.getByText('Password must be at least 8 characters long.')
    ).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(1)

    // Backend rejection (duplicate email).
    await user.clear(screen.getByLabelText(/PASSWORD \(MIN 8 CHARACTERS\)/i))
    await user.type(screen.getByLabelText(/PASSWORD \(MIN 8 CHARACTERS\)/i), 'Password123!')
    await user.clear(screen.getByLabelText(/CONFIRM PASSWORD/i))
    await user.type(screen.getByLabelText(/CONFIRM PASSWORD/i), 'Password123!')
    await user.click(screen.getByRole('button', { name: /Create account/i }))

    expect(await screen.findByText('Email already registered')).toBeInTheDocument()
  })

  it('initializes authentication state from a stored valid token', async () => {
    setAuthToken('valid-token')
    const { fetchMock } = mockFetch({
      'GET /api/auth/me': jsonResponse(testUser),
    })
    renderAuth()

    await waitFor(() => {
      expect(screen.getByTestId('auth-state')).toHaveTextContent(
        `authenticated:${testUser.email}`
      )
    })
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/api/auth/me'),
      expect.objectContaining({ headers: { Authorization: 'Bearer valid-token' } })
    )
  })

  it('clears expired/invalid sessions and handles later 401 responses', async () => {
    setAuthToken('expired-token')
    const { fetchMock } = mockFetch({
      'GET /api/auth/me': jsonResponse(
        { detail: 'Could not validate credentials' },
        401
      ),
      'GET /api/projects': jsonResponse({ detail: 'Token expired' }, 401),
    })
    renderAuth()

    await waitFor(() => {
      expect(screen.getByTestId('auth-state')).toHaveTextContent('anonymous')
    })
    expect(getAuthToken()).toBe('')

    // A later 401 from any API call also clears session via unauthorized handler.
    setAuthToken('another-expired-token')
    const { apiRequest } = await import('../../services/api')
    await expect(apiRequest('/api/projects')).rejects.toThrow('Token expired')
    expect(getAuthToken()).toBe('')
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })
})
