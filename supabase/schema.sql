create extension if not exists vector with schema extensions;

create table if not exists public.documents (
    source_row integer primary key,
    doc_id text not null,
    source_type text not null,
    title text not null,
    content text not null
);
create table if not exists public.chunks (
    chunk_id text primary key,
    source_row integer not null references public.documents,
    char_start integer not null,
    char_end integer not null,
    chunk_text text not null,
    embedding extensions.halfvec(384) not null
);
create table if not exists public.search_index (
    name text primary key,
    manifest jsonb not null,
    imported_chunks integer not null default 0,
    ready boolean not null default false
);
alter table public.documents enable row level security;
alter table public.chunks enable row level security;
alter table public.search_index enable row level security;
revoke all on public.documents, public.chunks, public.search_index from anon, authenticated, public;
do $$
begin
    if not exists (select from pg_roles where rolname = 'firstagent_reader') then
        create role firstagent_reader login;
    end if;
end $$;
grant usage on schema public, extensions to firstagent_reader;
grant select on public.documents, public.chunks, public.search_index to firstagent_reader;

create table if not exists public.search_terms (
    term text primary key,
    chunk_count integer not null
);
alter table public.search_terms enable row level security;
revoke all on public.search_terms from anon, authenticated, public;
grant select on public.search_terms to firstagent_reader;

alter table public.search_index add column if not exists average_chunk_tokens double precision;
alter table public.search_index add column if not exists common_term_idf double precision;
