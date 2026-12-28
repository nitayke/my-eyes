-- 14-day automatic retention cleanup for private developer collector/routine buckets.
-- Ensures unpulled screenshots never remain in cloud storage indefinitely.
create extension if not exists pg_cron with schema extensions;
select cron.schedule(
    'storage-private-retention',
    '23 3 * * *',
    $$delete from storage.objects
      where bucket_id in ('collector-reports', 'routine-screens')
        and created_at < now() - interval '14 days'$$
);
