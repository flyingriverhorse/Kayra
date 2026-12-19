import { test, expect } from '@playwright/test';
import { mockBackend } from './fixtures/mockApi';

/**
 * Routes smoke: every top-level route mounts without triggering an
 * <ErrorBoundary>. Cheapest possible regression net for "did we break
 * the lazy import / route element of page X".
 */
const routes: Array<{ path: string; expect: RegExp | string }> = [
  { path: '/', expect: /dashboard/i },
  { path: '/canvas', expect: 'Components' },
  { path: '/jobs', expect: /jobs/i },
  { path: '/data', expect: /data/i },
  { path: '/eda', expect: /eda|exploratory/i },
];

test.describe('Routes mount cleanly', () => {
  test.beforeEach(async ({ page }) => {
    await mockBackend(page);
  });

  for (const [path, title] of [
    ['/registry', 'Model Registry'],
    ['/deployments', 'Model Deployments'],
    ['/slow-nodes', 'Slow Nodes'],
  ]) {
    test(`loads the lazy route ${path}`, async ({ page }) => {
      await page.route('**/api/deployment/active', route => route.fulfill({ status: 404 }));
      await page.route('**/api/deployment/history?*', route => route.fulfill({ json: [] }));
      await page.route('**/api/registry/models?*', route => route.fulfill({ json: [] }));
      await page.route('**/api/registry/stats', route => route.fulfill({
        json: { total_models: 0, total_versions: 0, active_deployments: 0 },
      }));
      await page.route('**/api/monitoring/slow-nodes?*', route => route.fulfill({
        json: { days: 7, unit: 'seconds', total_jobs_scanned: 0, total_node_runs: 0, aggregates: [] },
      }));
      await page.goto(path);
      // Check the page heading, since the sidebar contains these names before the module loads.
      await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible({ timeout: 10_000 });
    });
  }

  for (const route of routes) {
    test(`route ${route.path}`, async ({ page }) => {
      await page.goto(route.path);
      // The shared ErrorBoundary renders a "Something went wrong" UI.
      // Some content from the page itself is visible.
      await expect(page.locator('body')).toContainText(route.expect, { timeout: 10_000 });
      await expect(page.getByText(/something went wrong|reload page/i)).toHaveCount(0);
    });
  }
});
