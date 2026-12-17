-- Private Storage bucket for developer's routine full-screen captures (spike flavor only, user 17 Dec 2026).
-- Only service_role (routine-upload Edge Function and local pull script) can read/write/delete here.

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
  'routine-screens',
  'routine-screens',
  false,
  524288,
  array['application/json', 'image/jpeg']
)
on conflict (id) do update set
  public = excluded.public,
  file_size_limit = excluded.file_size_limit,
  allowed_mime_types = excluded.allowed_mime_types;
