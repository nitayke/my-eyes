// Run with Deno (`deno test supabase/functions/collector-upload/`)
// or Node 22 (`node --experimental-strip-types --test supabase/functions/collector-upload/schema_test.ts`).
import assert from "node:assert/strict";
import { test } from "node:test";
import { validateUpload } from "./schema.ts";

// Minimal valid JPEG header + bytes
const TINY_JPEG_B64 = btoa(String.fromCharCode(0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46));

function sampleMeta(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: "20261217-101500-a1b2",
    install: "ab12cd34",
    kind: "fp",
    category: "drawing",
    pkg: "com.whatsapp",
    frame_age_s: 3,
    level: 2,
    block_men: false,
    covered: true,
    drawn_by_user: false,
    box: [10, 20, 110, 120],
    frame_size: [1080, 2400],
    scores: { woman: 0.12, casual: 0.1, reveal: 0.65, man: 0.01, nude: 0.02, strong: 0.4, child: 0.03 },
    nude_gate: 0.3,
    image: true,
    app_version: "0.5.0-beta2-collector",
    created_at: 1797477300000,
    ...overrides,
  };
}

test("accepts valid fp report with JPEG crop", () => {
  const res = validateUpload({ meta: sampleMeta(), image_b64: TINY_JPEG_B64 });
  assert.ok(res !== null);
  assert.equal(res.install, "ab12cd34");
  assert.equal(res.id, "20261217-101500-a1b2");
  assert.ok(res.imageBytes !== null && res.imageBytes.length === 8);
});

test("accepts valid fn report without image (nude)", () => {
  const res = validateUpload({
    meta: sampleMeta({ kind: "fn", category: "nude", image: false, no_image_reason: "category_nude" }),
  });
  assert.ok(res !== null);
  assert.equal(res.imageBytes, null);
});

test("keeps the image of a report with suspected nudity (user, 23 Dec 2026)", () => {
  const res = validateUpload({
    meta: sampleMeta({
      scores: { woman: 0.9, casual: 0.9, reveal: 0.9, man: 0.0, nude: 0.55, strong: 0.9 },
      nude_gate: 0.3,
      image: true,
    }),
    image_b64: TINY_JPEG_B64,
  });
  assert.ok(res !== null);
  assert.ok(res.imageBytes !== null && res.imageBytes.length === 8);
  assert.equal(res.meta.image, true);
  assert.equal(res.meta.no_image_reason, undefined);
});

test("rejects path traversal in id or install", () => {
  assert.equal(validateUpload({ meta: sampleMeta({ id: "../evil" }), image_b64: TINY_JPEG_B64 }), null);
  assert.equal(validateUpload({ meta: sampleMeta({ install: "../../x" }), image_b64: TINY_JPEG_B64 }), null);
});

test("rejects non-JPEG bytes or missing image_b64 when image=true", () => {
  assert.equal(validateUpload({ meta: sampleMeta(), image_b64: btoa("not a jpeg!") }), null);
  assert.equal(validateUpload({ meta: sampleMeta() }), null);
});

test("rejects unknown fields or mismatched kind/category", () => {
  assert.equal(validateUpload({ meta: sampleMeta({ extra: 1 }), image_b64: TINY_JPEG_B64 }), null);
  assert.equal(validateUpload({ meta: sampleMeta({ kind: "fp", category: "nude" }), image_b64: TINY_JPEG_B64 }), null);
  assert.equal(validateUpload({ meta: sampleMeta(), image_b64: TINY_JPEG_B64, bogus: 1 }), null);
});
