// node --experimental-strip-types --test supabase/functions/routine-upload/schema_test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { validateRoutineUpload } from "./schema.ts";

const TINY_JPEG_B64 = btoa(String.fromCharCode(0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46));

function sampleMeta(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: "20261217-202500-ab12",
    install: "ab12cd34",
    kind: "routine",
    pkg: "com.whatsapp",
    level: 2,
    block_men: false,
    frame_size: [1080, 2400],
    nude_gate: 0.3,
    regions: [
      {
        box: [10, 20, 200, 220],
        covered: false,
        scores: { woman: 0.05, casual: 0.02, reveal: 0.01, man: 0.0, nude: 0.01, strong: 0.0, child: 0.03 },
      },
    ],
    app_version: "0.5.0-beta2-spike",
    created_at: 1797513900000,
    ...overrides,
  };
}

test("accepts valid routine screen capture", () => {
  const res = validateRoutineUpload({ meta: sampleMeta(), image_b64: TINY_JPEG_B64 });
  assert.ok(res !== null);
  assert.equal(res.install, "ab12cd34");
  assert.equal(res.imageBytes.length, 8);
});

test("accepts screen with a suspected-nude region (no server nudity gate since 19 Dec 2026)", () => {
  const res = validateRoutineUpload({
    meta: sampleMeta({
      regions: [
        {
          box: [0, 0, 100, 100],
          covered: true,
          scores: { woman: 0.9, casual: 0.9, reveal: 0.9, man: 0.0, nude: 0.45, strong: 0.9 },
        },
      ],
    }),
    image_b64: TINY_JPEG_B64,
  });
  assert.ok(res !== null);
});

test("rejects missing image, bad JPEG header, or path traversal", () => {
  assert.equal(validateRoutineUpload({ meta: sampleMeta() }), null);
  assert.equal(validateRoutineUpload({ meta: sampleMeta(), image_b64: btoa("hello123") }), null);
  assert.equal(validateRoutineUpload({ meta: sampleMeta({ id: "../x" }), image_b64: TINY_JPEG_B64 }), null);
});
