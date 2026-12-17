-- Private Storage bucket for collector-flavor error reports (spec 6.2.7, user 17 Dec 2026).
-- Only service_role (the collector-upload Edge Function and the developer's local pull script)
-- can read, write or delete objects here. No public or anon RLS policies are added.

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
  'collector-reports',
  'collector-reports',
  false,
  524288,
  array['application/json', 'image/jpeg']
)
on conflict (id) do update set
  public = excluded.public,
  file_size_limit = excluded.file_size_limit,
  allowed_mime_types = excluded.allowed_mime_types;
