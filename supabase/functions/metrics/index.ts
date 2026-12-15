// Opt-in aggregated daily metrics (spec 6.2.8). The field list in docs/metrics.md is the contract:
// a report with any field not listed there, a missing field or a wrong type is rejected whole.
// Stores only the listed fields. Never reads or stores the caller's IP or headers, never logs the body.
import { createClient } from "npm:@supabase/supabase-js@2";
import { validate } from "./schema.ts";

const MAX_BODY = 8 * 1024;

const db = createClient(
  Deno.env.get("SUPABASE_URL")!,
  Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
  { auth: { persistSession: false, autoRefreshToken: false } },
);

function reply(status: number): Response {
  return new Response(null, { status });
}

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return reply(405);
  const text = await req.text();
  if (text.length > MAX_BODY) return reply(413);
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
