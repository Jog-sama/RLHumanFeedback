-- run this in your supabase SQL editor (supabase dashboard > SQL Editor > New query)

create table if not exists preferences (
  id bigint generated always as identity primary key,
  example_id text not null,
  timestamp text not null,
  prompt text not null,
  response_a text not null,
  response_b text not null,
  preference text not null check (preference in ('A', 'B', 'tie')),
  reason text default '',
  gen_metadata jsonb,
  created_at timestamptz default now()
);

-- let the anon key read/write (needed for streamlit cloud since we use the anon key)
alter table preferences enable row level security;

create policy "allow all reads" on preferences for select using (true);
create policy "allow all inserts" on preferences for insert with check (true);
