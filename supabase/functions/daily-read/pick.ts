// Pure parts of `daily-read`: what may leave the server. Runs in Deno and in Node 22 (tests).

const NAME_RE = /^([0-9]{8})-[0-9]{6}-[0-9a-f]{4}\.json$/;

// Allowlist: no image, no install id, no exact time, no box. A new report field stays out until it is added here.
const REPORT_KEYS = ["kind", "category", "pkg", "level", "covered", "drawn_by_user", "scores", "app_version"] as const;

export function daysFrom(url: string): number | null {
  const raw = new URL(url).searchParams.get("days") ?? "2";
  return /^[1-7]$/.test(raw) ? Number(raw) : null;
}

/** First day to include, as YYYYMMDD (report names carry the phone's local day). */
export function sinceDay(now: Date, days: number): string {
  return new Date(now.getTime() - days * 86_400_000).toISOString().slice(0, 10).replaceAll("-", "");
}

/** The day of a report file, or null for images and anything unexpected. */
export function dayOf(name: string): string | null {
  return NAME_RE.exec(name)?.[1] ?? null;
}

export function pickReport(day: string, meta: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { day };
  for (const k of REPORT_KEYS) if (meta[k] !== undefined) out[k] = meta[k];
  return out;
}
