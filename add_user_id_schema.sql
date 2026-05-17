-- Add user_id to the entries table
ALTER TABLE entries ADD COLUMN IF NOT EXISTS user_id BIGINT;

-- Drop the old function
DROP FUNCTION IF EXISTS match_entries;

-- Create the new function that filters by user_id
CREATE OR REPLACE FUNCTION match_entries (
  query_embedding vector(3072),
  match_threshold float,
  match_count int,
  past_days int,
  p_user_id BIGINT
)
RETURNS TABLE (
  id uuid,
  raw_text text,
  created_at timestamp with time zone,
  similarity float
)
LANGUAGE sql STABLE
AS $$
  select
    entries.id,
    entries.raw_text,
    entries.created_at,
    1 - (entries.embedding <=> query_embedding) as similarity
  from entries
  where 
    entries.user_id = p_user_id
    and entries.created_at < (now() - (past_days || ' days')::interval)
    and 1 - (entries.embedding <=> query_embedding) > match_threshold
  order by entries.embedding <=> query_embedding
  limit match_count;
$$;
