// Read-only window for the daily cloud check (docs/daily-check.md): recent error reports without images, the number of
// routine captures, and the aggregated metrics rows. GET ?days=1..7 with X-Read-Token (secret DAILY_READ_TOKEN).
// The caller never gets the service-role key: this function can only read, and only what pick.ts lets out.
import { createClient } from "npm:@supabase/supabase-js@2";
import { dayOf, daysFrom, pickReport, sinceDay } from "./pick.ts";

const MAX_REPORTS = 200;
const PAGE = 1000;
const METRICS = "day,app_version,model_version,android_sdk,device_model,level,service_enabled,scans,covers,reveals," +
  "covered_unclassified,latency_p50,latency_p90,infer_p50,infer_p90,throttled,reconnects,cpu_sec,screen_on_min";

const db = createClient(
  Deno.env.get("SUPABASE_URL")!,
  Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!,
  { auth: { persistSession: false, autoRefreshToken: false } },
);

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  let diff = ab.length ^ bb.length;
  for (let i = 0; i < Math.max(ab.length, bb.length); i++) diff |= (ab[i] ?? 0) ^ (bb[i] ?? 0);
  return diff === 0;
}

/** Paths of the report files since a day, newest first. */
async function recent(bucket: string, since: string): Promise<{ path: string; day: string }[]> {
  const store = db.storage.from(bucket);
  const { data: installs, error } = await store.list("", { limit: PAGE });
  if (error) throw error;
  const found: { path: string; day: string }[] = [];
  for (const dir of installs) {
    // Names start with the date, so newest first lets us stop at the first old one.
    for (let offset = 0; ; offset += PAGE) {
      const { data, error } = await store.list(dir.name, { limit: PAGE, offset, sortBy: { column: "name", order: "desc" } });
      if (error) throw error;
      let old = false;
      for (const f of data) {
        const day = dayOf(f.name);
        if (day !== null && day < since) old = true;
        if (day !== null && day >= since) found.push({ path: `${dir.name}/${f.name}`, day });
      }
      if (old || data.length < PAGE) break;
    }
  }
  return found.sort((a, b) => b.day.localeCompare(a.day));
}

Deno.serve(async (req: Request) => {
  if (req.method !== "GET") return new Response(null, { status: 405 });
  const expected = Deno.env.get("DAILY_READ_TOKEN") ?? "";
  if (expected.length < 24) return new Response(null, { status: 503 });
  if (!timingSafeEqual(req.headers.get("x-read-token") ?? "", expected)) return new Response(null, { status: 401 });
  const days = daysFrom(req.url);
  if (days === null) return new Response(null, { status: 422 });

  try {
    const since = sinceDay(new Date(), days);
    const [files, routine] = await Promise.all([recent("collector-reports", since), recent("routine-screens", since)]);
    const reports = await Promise.all(files.slice(0, MAX_REPORTS).map(async ({ path, day }) => {
      const { data, error } = await db.storage.from("collector-reports").download(path);
      if (error) throw error;
      return pickReport(day, JSON.parse(await data.text()));
    }));
    const from = `${since.slice(0, 4)}-${since.slice(4, 6)}-${since.slice(6)}`;
    const { data: metrics, error } = await db.from("metrics_daily").select(METRICS).gte("received_on", from).limit(500);
    if (error) throw error;
    return Response.json(
      { since: from, reports_total: files.length, reports, routine_captures: routine.length, metrics },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch (e) {
    console.error("daily-read failed", (e as { message?: string }).message ?? "unknown");
    return new Response(null, { status: 500 });
  }
});
