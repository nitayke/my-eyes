// Schemas 1 and 2 of the daily report (docs/metrics.md). Schema 2 (17 Dec 2026) adds three battery proxies;
// schema 1 is still accepted from builds already out (versionCode 3 and older). Kept apart from index.ts so it can be tested with
// `deno test supabase/functions/metrics/` without a database.

// The closed allowlist of photo-heavy apps a report may name (docs/metrics.md section 4). Same keys, same order
// as ReportApps.LIST in apps/android-spike/.../MetricsReport.kt (a unit test there checks this list).
export const APPS = [
  "instagram", "facebook", "tiktok", "youtube", "chrome", "whatsapp", "telegram", "samsung_internet",
  "firefox", "edge", "opera", "brave", "pinterest", "snapchat", "x", "reddit", "threads", "google",
  "messenger", "linkedin", "yad2", "ynet", "walla", "n12", "kan", "haaretz", "kikar", "bhol", "srugim",
  "aliexpress", "temu", "shein", "amazon",
] as const;
export const OTHER = "other";
/** At most this many allowlisted apps per report (the phone's top apps of the day), plus "other". */
export const TOP_N = 6;
export const APP_FIELDS = ["covers", "reveals", "reveals_hold", "recovers"] as const;

type Kind = "int" | "intOrNull" | "bool" | "day" | "version" | "device" | "apps";

// Every top-level field of schema 1, and nothing else.
export const FIELDS_V1: Record<string, Kind> = {
  schema: "int",
  day: "day",
  app_version: "version",
  model_version: "version",
  android_sdk: "int",
  device_model: "device",
  level: "int",
  block_men: "bool",
  days_since_install: "int",
  active_days_7: "int",
  service_enabled: "bool",
  scans: "int",
  new_regions: "int",
  covers: "int",
  covered_unclassified: "int",
  reveals: "int",
  reveals_hold: "int",
  recovers: "int",
  latency_p50: "intOrNull",
  latency_p90: "intOrNull",
  infer_p50: "intOrNull",
  infer_p90: "intOrNull",
  throttled: "int",
  discarded: "int",
  reconnects: "int",
  apps: "apps",
};

// Schema 2: schema 1 plus CPU seconds of the app process, screen-on minutes while filtering, scans under thermal
// throttling. The order of keys does not matter to the check.
export const FIELDS: Record<string, Kind> = {
  ...FIELDS_V1,
  cpu_sec: "int",
  screen_on_min: "int",
  hot_scans: "int",
};

const BY_SCHEMA: Record<number, Record<string, Kind>> = { 1: FIELDS_V1, 2: FIELDS };

const RANGES: Record<string, [number, number]> = {
  schema: [1, 2],
  screen_on_min: [0, 1440],
  android_sdk: [21, 99],
  level: [0, 4],
  days_since_install: [0, 20000],
  active_days_7: [0, 7],
};
const MAX_COUNT = 10_000_000;

const VERSION = /^[A-Za-z0-9._+-]{1,40}$/;
const DEVICE = /^[A-Za-z0-9 ._()+-]{1,60}$/;
const DAY = /^\d{4}-\d{2}-\d{2}$/;

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isCount(v: unknown, lo = 0, hi = MAX_COUNT): boolean {
  return typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi;
}

function sameKeys(o: Record<string, unknown>, keys: readonly string[]): boolean {
  const k = Object.keys(o);
  return k.length === keys.length && keys.every((x) => Object.hasOwn(o, x));
}

function validApps(v: unknown): boolean {
  if (!isObject(v) || !Object.hasOwn(v, OTHER)) return false;
  const named = Object.keys(v).filter((k) => k !== OTHER);
  const allow: readonly string[] = APPS;
  if (named.length > TOP_N || !named.every((k) => allow.includes(k))) return false;
  return Object.keys(v).every((a) => {
    const c = v[a];
    return isObject(c) && sameKeys(c, APP_FIELDS) && APP_FIELDS.every((f) => isCount(c[f]));
  });
}

/** A day no later than tomorrow (time zones) and no earlier than 60 days back. */
function validDay(v: unknown, now: Date): boolean {
  if (typeof v !== "string" || !DAY.test(v)) return false;
  const t = Date.parse(v + "T00:00:00Z");
  if (Number.isNaN(t) || new Date(t).toISOString().slice(0, 10) !== v) return false;
  const days = (now.getTime() - t) / 86_400_000;
  return days >= -1 && days <= 60;
}

/**
 * Returns the row to insert (exactly the listed fields, copied one by one) or null when the
 * report breaks the schema in any way.
 */
export function validate(body: unknown, now: Date): Record<string, unknown> | null {
  if (!isObject(body)) return null;
  const fields = BY_SCHEMA[body.schema as number];
  if (fields === undefined || !sameKeys(body, Object.keys(fields))) return null;
  const row: Record<string, unknown> = {};
  for (const [name, kind] of Object.entries(fields)) {
    const v = body[name];
    const [lo, hi] = RANGES[name] ?? [0, MAX_COUNT];
    const ok = (() => {
      switch (kind) {
        case "int": return isCount(v, lo, hi);
        case "intOrNull": return v === null || isCount(v, lo, hi);
        case "bool": return typeof v === "boolean";
        case "day": return validDay(v, now);
        case "version": return typeof v === "string" && VERSION.test(v);
        case "device": return typeof v === "string" && DEVICE.test(v);
        case "apps": return validApps(v);
      }
    })();
    if (!ok) return null;
    row[name] = v;
  }
  return row;
}
