// deno test supabase/functions/metrics/
import { assert, assertEquals } from "jsr:@std/assert@1";
import { APP_FIELDS, APPS, FIELDS, FIELDS_V1, validate } from "./schema.ts";

const NOW = new Date("2026-12-21T09:00:00Z");

function sample(): Record<string, unknown> {
  const apps: Record<string, unknown> = {};
  for (const a of [...APPS.slice(0, 6), "other"]) apps[a] = Object.fromEntries(APP_FIELDS.map((f) => [f, 1]));
  return {
    schema: 2, day: "2026-12-20", app_version: "0.5.0-beta1", model_version: "full_f6",
    android_sdk: 34, device_model: "Xiaomi 23129RN51X", level: 2, block_men: false,
    days_since_install: 17, active_days_7: 5, service_enabled: true,
    scans: 900, new_regions: 400, covers: 30, covered_unclassified: 2, reveals: 4, reveals_hold: 0,
    recovers: 1, latency_p50: 250, latency_p90: 480, infer_p50: 40, infer_p90: 90,
    throttled: 3, discarded: 12, reconnects: 1, cpu_sec: 754, screen_on_min: 180, hot_scans: 40, apps,
  };
}

function sampleV1(): Record<string, unknown> {
  const s = sample();
  s.schema = 1;
  delete s.cpu_sec;
  delete s.screen_on_min;
  delete s.hot_scans;
  return s;
}

Deno.test("a valid report keeps exactly the listed fields", () => {
  const row = validate(sample(), NOW);
  assert(row !== null);
  assertEquals(Object.keys(row).sort(), Object.keys(FIELDS).sort());
});

Deno.test("schema 1 from older builds is still accepted, without the schema 2 fields", () => {
  const row = validate(sampleV1(), NOW);
  assert(row !== null);
  assertEquals(Object.keys(row).sort(), Object.keys(FIELDS_V1).sort());
  assertEquals(validate({ ...sampleV1(), cpu_sec: 1 }, NOW), null);
  const missing = sample();
  delete missing.hot_scans;
  assertEquals(validate(missing, NOW), null);
  assertEquals(validate({ ...sample(), schema: 3 }, NOW), null);
  assertEquals(validate({ ...sample(), screen_on_min: 1441 }, NOW), null);
});

Deno.test("an extra field rejects the whole report", () => {
  assertEquals(validate({ ...sample(), install_id: "abc" }, NOW), null);
  const s = sample();
  (s.apps as Record<string, unknown>)["com.example"] = { covers: 1, reveals: 0, reveals_hold: 0, recovers: 0 };
  assertEquals(validate(s, NOW), null);
});

Deno.test("apps: at most six allowlisted keys plus other", () => {
  const seven = sample();
  (seven.apps as Record<string, unknown>)["telegram"] = { covers: 1, reveals: 0, reveals_hold: 0, recovers: 0 };
  assertEquals(validate(seven, NOW), null);
  const few = sample();
  few.apps = { kikar: { covers: 1, reveals: 0, reveals_hold: 0, recovers: 0 }, other: { covers: 0, reveals: 0, reveals_hold: 0, recovers: 0 } };
  assert(validate(few, NOW) !== null);
  const noOther = sample();
  delete (noOther.apps as Record<string, unknown>)["other"];
  assertEquals(validate(noOther, NOW), null);
});

Deno.test("a missing field or wrong type is rejected", () => {
  const s = sample();
  delete s.scans;
  assertEquals(validate(s, NOW), null);
  assertEquals(validate({ ...sample(), covers: "3" }, NOW), null);
  assertEquals(validate({ ...sample(), covers: -1 }, NOW), null);
  assertEquals(validate({ ...sample(), level: 5 }, NOW), null);
  assertEquals(validate({ ...sample(), day: "2026-12-20T10:00" }, NOW), null);
  assertEquals(validate({ ...sample(), day: "2025-01-01" }, NOW), null);
  assertEquals(validate({ ...sample(), device_model: "a\nb" }, NOW), null);
});

Deno.test("percentiles may be null", () => {
  assert(validate({ ...sample(), latency_p50: null, latency_p90: null, infer_p50: null, infer_p90: null }, NOW) !== null);
});
