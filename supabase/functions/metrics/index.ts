// Opt-in aggregated daily metrics (spec 6.2.8). The field list in docs/metrics.md is the contract:
// a report with any field not listed there, a missing field or a wrong type is rejected whole.
// Stores only the listed fields. Never reads or stores the caller's IP or headers, never logs the body.
import { createClient } from "npm:@supabase/supabase-js@2";
import { validate } from "./schema.ts";

const MAX_BODY = 8 * 1024;
const RATE_WINDOW_MS = 60_000;
const RATE_LIMIT = 120; // per-isolate burst cap; no IP is ever read or stored
let windowStart = 0;
let windowCount = 0;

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
  const now = Date.now();
  if (now - windowStart >= RATE_WINDOW_MS) {
    windowStart = now;
    windowCount = 0;
  }
  if (++windowCount > RATE_LIMIT) return reply(429);

  const expectedKey = Deno.env.get("METRICS_TOKEN") ?? "";
  if (expectedKey) {
    const gotKey = req.headers.get("apikey") ?? "";
    if (!timingSafeEqual(gotKey, expectedKey)) return reply(401);
  }

  const text = await readTextLimited(req, MAX_BODY);
  if (text === null) return reply(413);
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return reply(400);
  }
  const row = validate(body, new Date());
  if (row === null) return reply(422);
  const { error } = await db.from("metrics_daily").insert(row);
  if (error) {
    console.error("insert failed", error.code); // the code only, never the row
    return reply(500);
  }
  return reply(204);
});
