-- The Edge Function `daily-read` (read-only, own token) returns the aggregated rows to the daily cloud check.
-- Until now service_role could only insert. Still nothing for anon/authenticated, and no update or delete.
grant select on public.metrics_daily to service_role;
