import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { recoverStaleRoute } from './staleRoute';

describe('lazy route recovery', () => {
  const failure = new TypeError('Failed to fetch dynamically imported module: /assets/page-old.js');
  const reload = vi.fn();
  const request = vi.fn();
  let script: HTMLScriptElement;

  beforeEach(() => {
    script = document.createElement('script');
    script.type = 'module';
    script.src = '/assets/index-old.js';
    document.head.appendChild(script);
    vi.stubGlobal('location', { href: '/registry?model=1', reload });
    vi.stubGlobal('fetch', request);
  });

  afterEach(() => {
    script.remove();
    sessionStorage.clear();
    vi.unstubAllGlobals();
    vi.resetAllMocks();
  });

  it('reloads only once for a retired build even if the old HTML is served again', async () => {
    request.mockResolvedValue({ status: 404 });
    await recoverStaleRoute(failure);
    await recoverStaleRoute(failure);
    expect(request).toHaveBeenCalledWith(script.src, { method: 'HEAD', cache: 'no-store' });
    expect(request).toHaveBeenCalledTimes(1);
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it('does not reload an unrelated render failure or an active build', async () => {
    await recoverStaleRoute(new Error('Invalid data'));
    expect(request).not.toHaveBeenCalled();
    request.mockResolvedValue({ status: 200 });
    await recoverStaleRoute(failure);
    expect(reload).not.toHaveBeenCalled();
  });

  it('leaves network failures and navigation away from the broken page alone', async () => {
    request.mockRejectedValueOnce(new TypeError('Offline')).mockResolvedValueOnce({ status: 404 });
    await recoverStaleRoute(failure);
    const recovering = recoverStaleRoute(failure);
    window.location.href = '/canvas';
    await recovering;
    expect(reload).not.toHaveBeenCalled();
  });
});
