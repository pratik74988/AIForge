import { act, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { useProjects } from '../../hooks/useProjects'
import { ProjectList } from './ProjectList'
import {
  dashboardFor,
  jsonResponse,
  mockFetch,
  projectOne,
  projectTwo,
  testUser,
} from '../../test/fixtures'

describe('project navigation', () => {
  it('renders project lists with counts and opens a selected project', async () => {
    const user = userEvent.setup()
    const onOpenProject = vi.fn()
    render(
      <ProjectList
        user={testUser}
        projects={[projectOne, projectTwo]}
        loading={false}
        onCreateProject={vi.fn()}
        onOpenProject={onOpenProject}
        onRefresh={vi.fn()}
        onLogout={vi.fn()}
      />
    )

    expect(screen.getByText('Customer Churn')).toBeInTheDocument()
    expect(screen.getByText('Fraud Detection')).toBeInTheDocument()
    expect(screen.getByText(testUser.email)).toBeInTheDocument()

    const churnCard = screen.getByText('Customer Churn').closest('.project-card')
    expect(churnCard).toHaveTextContent('3')
    expect(churnCard).toHaveTextContent('1')

    await user.click(
      screen.getAllByRole('button', { name: /Open Project/i })[0]
    )
    expect(onOpenProject).toHaveBeenCalledWith(projectOne)
  })

  it('creates a project through the modal and opens the created workspace', async () => {
    const user = userEvent.setup()
    const created = {
      ...projectTwo,
      name: 'New Project',
      description: 'Fresh workspace',
    }
    const onCreateProject = vi.fn().mockResolvedValue(created)
    const onOpenProject = vi.fn().mockResolvedValue(undefined)

    render(
      <ProjectList
        user={testUser}
        projects={[]}
        loading={false}
        onCreateProject={onCreateProject}
        onOpenProject={onOpenProject}
        onRefresh={vi.fn()}
        onLogout={vi.fn()}
      />
    )

    expect(screen.getByText('No projects yet')).toBeInTheDocument()
    await user.click(screen.getAllByRole('button', { name: /Create Project/i })[0])
    const dialog = within(screen.getByRole('dialog'))

    await user.type(dialog.getByLabelText(/PROJECT NAME/i), '  New Project  ')
    await user.type(dialog.getByLabelText(/DESCRIPTION/i), '  Fresh workspace  ')
    await user.click(dialog.getByRole('button', { name: /Create project/i }))

    await waitFor(() => {
      expect(onCreateProject).toHaveBeenCalledWith({
        name: 'New Project',
        description: 'Fresh workspace',
      })
    })
    await waitFor(() => {
      expect(onOpenProject).toHaveBeenCalledWith(created)
    })
  })

  it('renders an empty state while loading and surfaces creation errors', async () => {
    const user = userEvent.setup()
    const onCreateProject = vi
      .fn()
      .mockRejectedValue(new Error('Project name already exists'))

    render(
      <ProjectList
        user={testUser}
        projects={[]}
        loading
        onCreateProject={onCreateProject}
        onOpenProject={vi.fn()}
        onRefresh={vi.fn()}
        onLogout={vi.fn()}
      />
    )

    expect(screen.getByText('Loading your projects...')).toBeInTheDocument()
    await user.click(screen.getAllByRole('button', { name: /Create Project/i })[0])
    const dialog = within(screen.getByRole('dialog'))
    await user.type(dialog.getByLabelText(/PROJECT NAME/i), 'Customer Churn')
    await user.click(dialog.getByRole('button', { name: /Create project/i }))

    expect(await screen.findByText('Project name already exists')).toBeInTheDocument()
  })

  it('loads projects, opens one, and refreshes project-scoped dashboard on switch', async () => {
    const { fetchMock } = mockFetch({
      'GET /api/projects': jsonResponse([projectOne, projectTwo]),
      'POST /api/projects': jsonResponse(
        { ...projectTwo, id: 'new-id', name: 'Fresh' },
        201
      ),
      'GET /api/projects/22222222-2222-4222-8222-222222222221/dashboard':
        jsonResponse(dashboardFor(projectOne)),
      'GET /api/projects/22222222-2222-4222-8222-222222222222/dashboard':
        jsonResponse(dashboardFor(projectTwo)),
    })

    const { result } = renderHook(() => useProjects())

    await act(async () => {
      await result.current.loadProjects()
    })
    expect(result.current.projects).toHaveLength(2)
    expect(result.current.loadingProjects).toBe(false)

    await act(async () => {
      await result.current.openProject(projectOne)
    })
    expect(result.current.activeProject.name).toBe('Customer Churn')
    expect(result.current.dashboard.project.id).toBe(projectOne.id)
    expect(result.current.dashboard.overview.training_runs).toBe(3)

    // Switching to another project scopes dashboard data to the new project.
    await act(async () => {
      await result.current.openProject(projectTwo)
    })
    expect(result.current.activeProject.name).toBe('Fraud Detection')
    expect(result.current.dashboard.project.id).toBe(projectTwo.id)
    expect(result.current.dashboard.overview.training_runs).toBe(0)
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining(`/api/projects/${projectTwo.id}/dashboard`),
      expect.anything()
    )

    await act(async () => {
      await result.current.createProject({ name: 'Fresh', description: null })
    })
    expect(result.current.projects[0].name).toBe('Fresh')
  })

  it('propagates project list loading errors', async () => {
    mockFetch({
      'GET /api/projects': jsonResponse({ detail: 'Database unavailable' }, 500),
    })
    const { result } = renderHook(() => useProjects())

    await act(async () => {
      await expect(result.current.loadProjects()).rejects.toThrow(
        'Database unavailable'
      )
    })
    expect(result.current.projects).toEqual([])
    expect(result.current.loadingProjects).toBe(false)
  })
})
