// Private error-report upload for the spike/collector flavor only (spec 6.2.7, user 23 Dec 2026).
// Validates X-Collector-Token, validates the JSON + optional JPEG crop (including suspected nudity,
// which is screened by the local PC child gate on ingest), and stores <install>/<id>.json (+ .jpg)
// in the private `collector-reports` bucket without overwriting existing objects.
// Never logs report contents, image bytes, or caller IP.
import { createClient } from "npm:@supabase/supabase-js@2";
import { validateUpload } from "./schema.ts";

const MAX_BODY = 650 * 1024; // JSON + base64 of <=450 KB JPEG
const BUCKET = "collector-reports";

const db = createClient(
  Deno.env.get("SUPABASE_URL")!,
  Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
  { auth: { persistSession: false, autoRefreshToken: false } },
);

function reply(status: number): Response {
  return new Response(null, { status });
}

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  const len = Math.max(ab.length, bb.length);
  let diff = ab.length ^ bb.length;
  for (let i = 0; i < len; i++) diff |= (ab[i] ?? 0) ^ (bb[i] ?? 0);
  return diff === 0;
}

async function readTextLimited(req: Request, maxBytes: number): Promise<string | null> {
  const cl = Number(req.headers.get("content-length"));
  if (Number.isFinite(cl) && cl > maxBytes) return null;
  if (!req.body) return "";
  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        return null;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return new TextDecoder().decode(merged);
}

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return reply(405);

  const expectedToken = Deno.env.get("COLLECTOR_TOKEN") ?? "";
  if (!expectedToken) return reply(503);
  const gotToken = req.headers.get("x-collector-token") ?? "";
  if (!timingSafeEqual(gotToken, expectedToken)) return reply(401);

  const text = await readTextLimited(req, MAX_BODY);
  if (text === null) return reply(413);

  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return reply(400);
  }

  const parsed = validateUpload(body);
  if (!parsed) return reply(422);

  const prefix = `${parsed.install}/${parsed.id}`;
  if (parsed.imageBytes) {
    const { error: imgErr } = await db.storage.from(BUCKET).upload(
      `${prefix}.jpg`,
      parsed.imageBytes,
      { contentType: "image/jpeg", upsert: false },
    );
    if (imgErr) {
      if (imgErr.message.toLowerCase().includes("already exists")) return reply(409);
      console.error("image upload failed", imgErr.message);
      return reply(500);
    }
  }

  const jsonBytes = new TextEncoder().encode(JSON.stringify(parsed.meta));
  const { error: metaErr } = await db.storage.from(BUCKET).upload(
    `${prefix}.json`,
    jsonBytes,
    { contentType: "application/json", upsert: false },
  );
  if (metaErr) {
    if (metaErr.message.toLowerCase().includes("already exists")) return reply(409);
    console.error("meta upload failed", metaErr.message);
    return reply(500);
  }

  return reply(204);
});
