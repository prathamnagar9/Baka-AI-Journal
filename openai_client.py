import os
import json
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Define the schema for structured extraction
class JournalExtraction(BaseModel):
    mood_score: int = Field(description="Mood score from 1 to 10")
    people: List[str] = Field(description="List of people mentioned")
    topics: List[str] = Field(description="List of topics discussed")
    decisions: List[str] = Field(description="List of decisions made")
    complaints: List[str] = Field(description="List of complaints made")
    goals: List[str] = Field(description="List of goals stated")
    sentiment: str = Field(description="Overall sentiment of the entry")

def extract_journal_data(text: str) -> dict:
    """Uses OpenAI to extract structured data from a raw journal entry."""
    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an AI assistant for a personal journal. Your job is to read journal entries and carefully extract structured information from them."},
            {"role": "user", "content": text}
        ],
        response_format=JournalExtraction,
        temperature=0.2,
    )
    # The SDK returns a parsed object, we convert to dict
    return json.loads(completion.choices[0].message.content)

def transcribe_audio(audio_path: str) -> str:
    """Uses OpenAI Whisper to transcribe an audio file."""
    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="whisper-1", 
            file=audio_file
        )
    return transcription.text.strip()

def generate_weekly_summary(entries_data: list) -> str:
    """Uses OpenAI to generate a weekly insight report based on recent entries."""
    if not entries_data:
        return "You haven't logged any entries recently."
        
    formatted_log = ""
    for entry in entries_data:
        date_str = entry.get('created_at', '')[:10]
        text = entry.get('raw_text', '')
        
        extractions = entry.get('extractions', [])
        ext = extractions[0] if extractions else {}
        mood = ext.get('mood_score', 'N/A')
        
        formatted_log += f"Date: {date_str}\nMood: {mood}/10\nJournal: {text}\n\n"
        
    prompt = f"""
You are my brutally honest, Gen-Z best friend giving me my weekly "Vibe Check" report based on my journals.
Here are my journal entries from the past week:

{formatted_log}

Give me a punchy, Gen-Z styled weekly summary. I want it to be medium-length (not a huge essay, but not just one sentence). Give me realistic, actionable, and even HARSH advice if I need to hear it. 

Format it with these three quick sections:
1. ☕ **The Tea (Vibes & Themes)**: A quick rundown of my energy this week. What was I obsessing over? Did my mood flop or slay?
2. 🛑 **The Call-Out (Blind Spots)**: Be brutally honest. What am I complaining about but not fixing? What delulu behavior do I need to stop right now?
3. 💡 **The Reality Check (Harsh Advice)**: Give me 1 or 2 highly realistic, no-BS things I need to actually do next week to get my life together.

CRITICAL: Use authentic Gen-Z slang naturally (e.g., 'no cap', 'touch grass', 'main character energy', 'delulu', 'flop era', 'let him cook', 'vibes', etc.). Do not sound like a clinical therapist. Sound like a real bestie giving tough love.
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()

def generate_genz_pep_talk(entries_data: list, current_mood: int = None) -> str:
    """Uses OpenAI to generate a Gen-Z styled pep talk or hype up based on recent entries."""
    formatted_log = ""
    for entry in entries_data:
        date_str = entry.get('created_at', '')[:10]
        text = entry.get('raw_text', '')
        
        extractions = entry.get('extractions', [])
        ext = extractions[0] if extractions else {}
        mood = ext.get('mood_score', 'N/A')
        
        formatted_log += f"Date: {date_str}\nMood: {mood}/10\nJournal: {text}\n\n"

    mood_context = f"The user just logged an entry with a mood score of {current_mood}/10." if current_mood else ""

    prompt = f"""
You are the user's best friend and personal AI therapist. {mood_context}
Here are their journal entries from the past 7 days:

{formatted_log}

Your task:
1. Figure out *why* their mood is where it is based on the context.
2. IF THEY ARE SAD (mood <= 4): Give them highly practical, harsh tips to feel better.
3. IF THEY ARE HAPPY (mood >= 7): Hype them up! Congratulate them on slaying, validate their wins, and give tips to keep the momentum going.
4. IF THEY ARE NEUTRAL (mood 5-6): Give them a gentle nudge to do something fun or productive.
5. CRITICAL: Your tone must be authentic Gen-Z. Use Gen-Z slang naturally (e.g., 'touch grass', 'main character energy', 'vibes', 'no cap', 'let him cook', 'flop era', 'delulu', etc.), but remain deeply empathetic. Do NOT sound like a cringe millennial.

FORMATTING RULES (STRICTLY ENFORCED):
1. NO PARAGRAPHS. If you write a paragraph, you fail.
2. The entire message must be extremely short, punchy, and fast to read (under 100 words total).
3. For your advice, use EXACTLY this format, with a double line break (\n\n) after EVERY point:

👉 **[Emoji] [3-Word Title]**: [Exactly ONE short sentence of advice].

👉 **[Emoji] [3-Word Title]**: [Exactly ONE short sentence of advice].

4. Never write more than ONE sentence per bullet point. Make it visually empty and highly spaced out.
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()

def generate_embedding(text: str) -> list[float]:
    """Generates a mathematical vector embedding for semantic search."""
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-large"  # Outputs exactly 3072 dimensions to match our Supabase schema perfectly!
    )
    return response.data[0].embedding

def generate_monthly_analysis(current_entries: list, historical_matches: list) -> str:
    """Uses OpenAI to compare this month's entries to historical loops."""
    formatted_current = ""
    for entry in current_entries:
        formatted_current += f"Date: {entry.get('created_at', '')[:10]} | Journal: {entry.get('raw_text', '')}\n"
        
    formatted_historical = ""
    for entry in historical_matches:
        formatted_historical += f"Date: {entry.get('created_at', '')[:10]} | Journal: {entry.get('raw_text', '')}\n"

    prompt = f"""
You are the user's brutally honest Gen-Z AI analyst. 
We are doing a "Monthly Deep Analysis" to find historical loops.

Here are the user's journals from THIS month:
{formatted_current}

Here are mathematically similar historical journals from PREVIOUS months (semantic search matches):
{formatted_historical}

Your task: Compare this month's themes to the historical entries and point out the long-term behavioral loops.
Format it in three Gen-Z styled sections:
1. 🕵️ **The Investigation**: What pattern from the past is repeating right now?
2. 🔄 **The Loop**: Specifically point out the exact thing they are stuck doing/complaining about for months.
3. 🔨 **The Intervention**: Give them harsh, actionable advice on how to finally break this loop so they don't complain about it again 6 months from now.

Keep it concise and punchy.
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()
