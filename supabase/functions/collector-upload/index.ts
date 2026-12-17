// Private error-report upload for the collector flavor only (spec 6.2.7, user 17 Dec 2026).
// Validates X-Collector-Token, validates the JSON + optional JPEG crop, enforces a server-side
// nudity gate, and stores <install>/<id>.json (+ .jpg) in the private `collector-reports` bucket.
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
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return reply(405);

  const expectedToken = Deno.env.get("COLLECTOR_TOKEN") ?? "";
  if (!expectedToken) return reply(503);
  const gotToken = req.headers.get("x-collector-token") ?? "";
  if (!timingSafeEqual(gotToken, expectedToken)) return reply(401);

  const text = await req.text();
  if (text.length > MAX_BODY) return reply(413);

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
      { contentType: "image/jpeg", upsert: true },
    );
    if (imgErr) {
      console.error("image upload failed", imgErr.message);
      return reply(500);
    }
  }

  const jsonBytes = new TextEncoder().encode(JSON.stringify(parsed.meta));
  const { error: metaErr } = await db.storage.from(BUCKET).upload(
    `${prefix}.json`,
    jsonBytes,
    { contentType: "application/json", upsert: true },
  );
  if (metaErr) {
    console.error("meta upload failed", metaErr.message);
    return reply(500);
  }

  return reply(204);
});
