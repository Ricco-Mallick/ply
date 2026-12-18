/** The two rules the API enforces beyond the gate: what an invite may spend, and when results are public. */

/** What an invite may spend: one job in flight, and a daily ceiling (plan 0.3). */
export const INVITE_ACTIVE_LIMIT = 1;
export const INVITE_DAILY_LIMIT = 10;
export function inviteBudget(active: number, today: number): string | null {
  if (active >= INVITE_ACTIVE_LIMIT) return `an invite can have ${INVITE_ACTIVE_LIMIT} job in flight; this one is still ${active > 1 ? 'waiting' : 'running'}`;
  if (today >= INVITE_DAILY_LIMIT) return `an invite can start ${INVITE_DAILY_LIMIT} jobs a day`;
  return null;
}

/** Splats go to the viewer, not to people: a page on an allowed site may fetch one, or a caller with a key. A pasted link,
    wget, or a script gets nothing. Origin can be forged by a determined caller; this stops links, crawlers and casual saving. */
const SPLAT = /\.(spz|ply|splat|ksplat|sog|rad|radc)$/i;
const SCRIPT_UA = /^$|curl|wget|python|scrapy|go-http|java\/|okhttp|node-fetch|axios|undici|libwww|headless|bot\b|crawl|spider/i;
export function splatAllowed(file: string, h: { get(k: string): string | null }, origins: string[], keyed: boolean): boolean {
  if (!SPLAT.test(file) || keyed) return true;
  const o = h.get('origin') ?? '', mode = h.get('sec-fetch-mode'), ua = (h.get('user-agent') ?? '').replace(/cubot/i, '');
  return origins.includes(o) && (!mode || mode === 'cors') && !SCRIPT_UA.test(ua);
}

/** Results are served only for a job a human has seen (review) or approved (done), plan 0.4. */
export const PUBLISHED = new Set(['review', 'done']);
export function resultsVisible(status: string | null | undefined, file: string, publishedOnly: boolean): boolean {
  if (!publishedOnly) return true;
  if (!status) return true;                       // legacy scenes on the results host with no job row
  if (PUBLISHED.has(status)) return true;
  return file.startsWith('live/') || file === 'live-index.json' || file === 'pipeline.log' || file === 'report.json';
}
