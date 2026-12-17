// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.

export const reduced = matchMedia('(prefers-reduced-motion: reduce)');

// Decorative text must also settle when the animation ticker is suspended.
export function deadline(ms: number, finish: () => void) {
  let settled = false;
  const timer = window.setTimeout(clear, ms);
  document.addEventListener('visibilitychange', clear);
  reduced.addEventListener('change', clear);
  function clear() {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    document.removeEventListener('visibilitychange', clear);
    reduced.removeEventListener('change', clear);
    finish();
  }
  return clear;
}
