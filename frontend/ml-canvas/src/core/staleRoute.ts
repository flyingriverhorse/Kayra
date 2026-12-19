const recoveryKey = 'skyulf:reloaded-entry';

export function isModuleLoadError(error: Error): boolean {
  return /failed to fetch dynamically imported module|error loading dynamically imported module|importing a module script failed|unable to preload css/i.test(error.message);
}

/** Reload a stale route once per build, only if the server retired this tab's entry script. */
export async function recoverStaleRoute(error: Error): Promise<void> {
  if (!isModuleLoadError(error)) return;
  const entry = document.querySelector<HTMLScriptElement>('script[type="module"][src^="/assets/"]');
  if (!entry) return;
  const originalUrl = window.location.href;
  try {
    if (sessionStorage.getItem(recoveryKey) === entry.src) return;
    const response = await fetch(entry.src, { method: 'HEAD', cache: 'no-store' });
    if (response.status !== 404 || window.location.href !== originalUrl) return;
    sessionStorage.setItem(recoveryKey, entry.src);
    window.location.reload();
  } catch {
    // Offline or storage disabled. The error boundary still offers a manual reload.
  }
}
