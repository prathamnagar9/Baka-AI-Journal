-- Enable the pgvector extension to allow semantic search
CREATE EXTENSION IF NOT EXISTS vector;

-- The new gemini-embedding-2 model uses 3072 dimensions, so we need to update our table.
ALTER TABLE entries DROP COLUMN IF EXISTS embedding;
ALTER TABLE entries ADD COLUMN embedding vector(3072);

-- Drop the old function
DROP FUNCTION IF EXISTS match_entries;

-- Create the new function expecting 3072 dimensions
CREATE OR REPLACE FUNCTION match_entries (
  query_embedding vector(3072),
  match_threshold float,
  match_count int,
  past_days int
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
    -- Only match entries older than past_days
    entries.created_at < (now() - (past_days || ' days')::interval)
    and 1 - (entries.embedding <=> query_embedding) > match_threshold
  order by entries.embedding <=> query_embedding
  limit match_count;
$$;
