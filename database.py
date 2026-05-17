import os
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

url: str = os.getenv("SUPABASE_URL")
key: str = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(url, key)

def save_entry(user_id: int, raw_text: str, entry_type: str = "text", embedding: list = None):
    """Saves raw entry and its vector embedding to DB and returns the inserted entry's ID."""
    data = {"user_id": user_id, "raw_text": raw_text, "entry_type": entry_type}
    if embedding:
        data["embedding"] = embedding
    response = supabase.table("entries").insert(data).execute()
    return response.data[0]['id']

def save_extraction(entry_id: str, extraction_data: dict):
    """Saves the extracted structured data linked to an entry."""
    data = {
        "entry_id": entry_id,
        "mood_score": extraction_data.get("mood_score"),
        "people": extraction_data.get("people", []),
        "topics": extraction_data.get("topics", []),
        "decisions": extraction_data.get("decisions", []),
        "complaints": extraction_data.get("complaints", []),
        "goals": extraction_data.get("goals", []),
        "sentiment": extraction_data.get("sentiment")
    }
    supabase.table("extractions").insert(data).execute()

def get_recent_entries(user_id: int, days: int = 7):
    """Fetches entries and their extractions from the last N days."""
    import datetime
    
    # Calculate the date N days ago
    past_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    
    # We use Supabase's ability to fetch joined tables in one query
    response = supabase.table("entries") \
        .select("id, created_at, raw_text, extractions(*)") \
        .eq("user_id", user_id) \
        .gte("created_at", past_date.isoformat()) \
        .order("created_at") \
        .execute()
        
    return response.data

def semantic_search(user_id: int, embedding_vector: list, past_days: int = 30, limit: int = 10):
    """Searches for similar entries older than past_days to find historical loops."""
    response = supabase.rpc("match_entries", {
        "p_user_id": user_id,
        "query_embedding": embedding_vector,
        "match_threshold": 0.3, # Adjust for strictness
        "match_count": limit,
        "past_days": past_days
    }).execute()
    return response.data

def reset_database(user_id: int, days: int = None):
    """Deletes all entries and extractions to reset the bot."""
    if days is None:
        # Using a condition that is always true to delete all rows for this user
        supabase.table("entries").delete().eq("user_id", user_id).execute()
    else:
        import datetime
        past_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
        supabase.table("entries").delete().eq("user_id", user_id).gte("created_at", past_date.isoformat()).execute()
