-- Create the entries table
CREATE TABLE IF NOT EXISTS entries (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    raw_text TEXT NOT NULL,
    entry_type TEXT DEFAULT 'text',
    audio_url TEXT
);

-- Create the extractions table
CREATE TABLE IF NOT EXISTS extractions (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    entry_id UUID REFERENCES entries(id) ON DELETE CASCADE,
    mood_score INTEGER,
    people TEXT[],
    topics TEXT[],
    decisions TEXT[],
    complaints TEXT[],
    goals TEXT[],
    sentiment TEXT
);
