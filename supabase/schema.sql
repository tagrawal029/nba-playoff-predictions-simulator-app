create table if not exists public.app_snapshots (
  snapshot_key text primary key,
  captured_at timestamptz not null,
  payload jsonb not null,
  source_urls jsonb not null default '[]'::jsonb,
  validation_status text not null check (validation_status in ('valid', 'invalid'))
);

create table if not exists public.injury_snapshots (
  id bigint generated always as identity primary key,
  captured_at timestamptz not null,
  player_key text not null,
  player_name text not null,
  team_key text not null,
  status text not null,
  reason text not null default '',
  source_url text not null
);

create index if not exists injury_snapshots_player_time_idx
  on public.injury_snapshots (player_key, captured_at desc);

alter table public.app_snapshots enable row level security;
alter table public.injury_snapshots enable row level security;

create policy "Public can read validated latest snapshot"
  on public.app_snapshots
  for select
  using (validation_status = 'valid');
