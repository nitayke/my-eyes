// deno test supabase/functions/daily-read/   or   node --experimental-strip-types --test supabase/functions/daily-read/pick_test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { dayOf, daysFrom, pickReport, sinceDay } from "./pick.ts";

test("only allowed fields leave the server", () => {
  const out = pickReport("20261229", {
    id: "20261229-101500-a1b2", install: "ab12cd34", created_at: 1, box: [1, 2, 3, 4], frame_size: [1, 2],
    kind: "fp", category: "drawing", pkg: "com.whatsapp", level: 2, covered: true, app_version: "0.6.6-spike", surprise: "x",
  });
  assert.deepEqual(out, {
    day: "20261229", kind: "fp", category: "drawing", pkg: "com.whatsapp", level: 2, covered: true, app_version: "0.6.6-spike",
  });
});

test("only report files count, never images", () => {
  assert.equal(dayOf("20261229-101500-a1b2.json"), "20261229");
  assert.equal(dayOf("20261229-101500-a1b2.jpg"), null);
  assert.equal(dayOf("../x.json"), null);
});

test("days is 1 to 7, 2 by default", () => {
  assert.equal(daysFrom("https://x/f"), 2);
  assert.equal(daysFrom("https://x/f?days=7"), 7);
  for (const d of ["0", "8", "30", "-1", "x", "1.5"]) assert.equal(daysFrom(`https://x/f?days=${d}`), null);
});

test("sinceDay crosses a year", () => {
  assert.equal(sinceDay(new Date("2027-01-01T05:00:00Z"), 2), "20261230");
});
