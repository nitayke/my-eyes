-- Schema 2 of the daily metrics (docs/metrics.md, user 17 Dec 2026): three battery proxies.
-- Null in rows of schema 1 (builds already out keep sending it), required in schema 2 by the Edge Function.
alter table public.metrics_daily
    add column if not exists cpu_sec        integer check (cpu_sec >= 0),
    add column if not exists screen_on_min  integer check (screen_on_min between 0 and 1440),
    add column if not exists hot_scans      integer check (hot_scans >= 0);

alter table public.metrics_daily drop constraint if exists metrics_daily_schema_check;
alter table public.metrics_daily add constraint metrics_daily_schema_check check (schema in (1, 2));
