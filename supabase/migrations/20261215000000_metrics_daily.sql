-- Opt-in aggregated daily metrics (spec 6.2.8, field list: docs/metrics.md, schema 1).
-- One row per phone per day, numbers only. No identifier of any kind, no IP, no exact time:
-- the row has a random uuid (no insertion order) and the date it arrived.
-- Insert-only: only the Edge Function `metrics` writes, through the service role, and it can only INSERT.
-- Rows are deleted after 12 months by a pg_cron job (below).

create table if not exists public.metrics_daily (
    id                    uuid primary key default gen_random_uuid(),
    received_on           date not null default current_date,
    -- envelope
    schema                smallint not null check (schema = 1),
    day                   date not null,
    app_version           text not null check (app_version ~ '^[A-Za-z0-9._+-]{1,40}$'),
    model_version         text not null check (model_version ~ '^[A-Za-z0-9._+-]{1,40}$'),
    android_sdk           smallint not null check (android_sdk between 21 and 99),
    device_model          text not null check (device_model ~ '^[A-Za-z0-9 ._()+-]{1,60}$'),
    level                 smallint not null check (level between 0 and 4),
    block_men             boolean not null,
    days_since_install    integer not null check (days_since_install between 0 and 20000),
    active_days_7         smallint not null check (active_days_7 between 0 and 7),
    service_enabled       boolean not null,
    -- day totals, all apps
    scans                 integer not null check (scans >= 0),
    new_regions           integer not null check (new_regions >= 0),
    covers                integer not null check (covers >= 0),
    covered_unclassified  integer not null check (covered_unclassified >= 0),
    reveals               integer not null check (reveals >= 0),
    reveals_hold          integer not null check (reveals_hold >= 0),
    recovers              integer not null check (recovers >= 0),
    -- performance (ms; null when there was no scan that day)
    latency_p50           integer check (latency_p50 >= 0),
    latency_p90           integer check (latency_p90 >= 0),
    infer_p50             integer check (infer_p50 >= 0),
    infer_p90             integer check (infer_p90 >= 0),
    throttled             integer not null check (throttled >= 0),
    discarded             integer not null check (discarded >= 0),
    reconnects            integer not null check (reconnects >= 0),
    -- per app: {"instagram":{"covers":n,"reveals":n,"reveals_hold":n,"recovers":n}, ... "other":{...}}
    -- exactly the seven keys, checked by the Edge Function before insert
    apps                  jsonb not null check (jsonb_typeof(apps) = 'object')
);

create index if not exists metrics_daily_day on public.metrics_daily (day);

-- Nobody reads or writes through the public API: RLS on, no policies, no grants for anon/authenticated.
alter table public.metrics_daily enable row level security;
revoke all on public.metrics_daily from anon, authenticated;
-- The Edge Function (service role) may only insert. The developer reads in the dashboard / SQL editor (postgres).
revoke all on public.metrics_daily from service_role;
grant insert on public.metrics_daily to service_role;

-- 12-month retention.
create extension if not exists pg_cron with schema extensions;
select cron.schedule(
    'metrics-daily-retention',
    '17 3 * * *',
    $$delete from public.metrics_daily where received_on < current_date - interval '12 months'$$
);
