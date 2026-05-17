import os
import google.generativeai as genai
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Define the schema for structured extraction
class JournalExtraction(BaseModel):
    mood_score: int = Field(description="Mood score from 1 to 10")
    people: List[str] = Field(description="List of people mentioned")
    topics: List[str] = Field(description="List of topics discussed")
    decisions: List[str] = Field(description="List of decisions made")
    complaints: List[str] = Field(description="List of complaints made")
    goals: List[str] = Field(description="List of goals stated")
    sentiment: str = Field(description="Overall sentiment of the entry")

# We'll use Gemini 2.5 Flash for fast/cheap structured extraction
model = genai.GenerativeModel(
    "gemini-2.5-flash",
    system_instruction="You are an AI assistant for a personal journal. Your job is to read journal entries and carefully extract structured information from them."
)

def extract_journal_data(text: str) -> dict:
    """Uses Gemini to extract structured data from a raw journal entry."""
    result = model.generate_content(
        text,
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            response_schema=JournalExtraction,
            temperature=0.2, # Low temperature for more deterministic extraction
        ),
    )
    import json
    return json.loads(result.text)

def transcribe_audio(audio_path: str) -> str:
    """Uses Gemini to transcribe an audio file."""
    # Upload the file to Gemini
    audio_file = genai.upload_file(path=audio_path)
    
    # Generate content
    transcription_model = genai.GenerativeModel("gemini-2.5-flash")
    response = transcription_model.generate_content([
        "Transcribe this voice journal entry exactly as spoken. Return only the text transcription and absolutely nothing else.",
        audio_file
    ])
    
    # Clean up the file from Google's servers
    genai.delete_file(audio_file.name)
    
    return response.text.strip()

def generate_weekly_summary(entries_data: list) -> str:
    """Uses Gemini to generate a weekly insight report based on recent entries."""
    if not entries_data:
        return "You haven't logged any entries recently."
        
    formatted_log = ""
    for entry in entries_data:
        date_str = entry.get('created_at', '')[:10]
        text = entry.get('raw_text', '')
        
        # Safely get the mood if it was extracted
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
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_genz_pep_talk(entries_data: list, current_mood: int = None) -> str:
    """Uses Gemini to generate a Gen-Z styled pep talk or hype up based on recent entries."""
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
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_embedding(text: str) -> list[float]:
    """Generates a mathematical vector embedding for semantic search."""
    result = genai.embed_content(
        model="models/gemini-embedding-2",
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']

def generate_monthly_analysis(current_entries: list, historical_matches: list) -> str:
    """Uses Gemini to compare this month's entries to historical loops."""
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
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_ghost_checkin() -> str:
    """Generates a proactive check-in when the user ghosts the bot for 48 hours."""
    prompt = f"""
You are the user's deeply dramatic, brutally honest Gen-Z AI bestie.
The user has not logged a journal entry or spoken to you in over 48 hours.

Task: Write EXACTLY ONE SHORT SENTENCE calling them out for ghosting you. 
Use natural Gen-Z slang (e.g., 'ghosting', 'alive?', 'flop era', 'did you fall off the face of the earth'). Be highly dramatic and demanding. Tell them to drop a voice note immediately to prove they are alive.
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_wellness_checkin(last_journal: str) -> str:
    """Generates a proactive check-in 12 hours after a terrible mood score."""
    prompt = f"""
You are the user's deeply empathetic but brutally honest Gen-Z AI bestie.
12 hours ago, the user logged a journal entry with a very low mood score (1-3 out of 10).
Here is what they were sad about 12 hours ago: "{last_journal}"

Task: Write EXACTLY ONE SHORT SENTENCE checking in on them to see if they survived the day or if they are still sad about that.
Use natural Gen-Z slang. Be empathetic but keep it incredibly brief. Tell them to drop a voice note update.
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_accountability_check(goals: list) -> str:
    """Generates a proactive callout asking if they completed their goals from yesterday."""
    goals_text = "\n".join([f"- {g}" for g in goals])
    prompt = f"""
You are the user's brutally honest Gen-Z accountability partner.
Yesterday, the user explicitly stated they wanted to accomplish these goals:
{goals_text}

Task: Write EXACTLY ONE SHORT SENTENCE demanding to know if they actually did this, or if they just lied and rotted in bed all day. 
Use Gen-Z slang naturally. Be highly sarcastic and demanding. Tell them to reply with an update immediately.
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

def generate_conversational_reply(chat_history: list, relevant_memories: list = None) -> str:
    """Generates a conversational reply based on the recent chat history and past memories."""
    history_text = ""
    for msg in chat_history:
        history_text += f"{msg['role'].upper()}: {msg['content']}\n\n"
        
    memory_injection = ""
    if relevant_memories:
        memory_text = "\n".join([f"- {m.get('raw_text', '')} (Logged on: {m.get('created_at', '')[:10]})" for m in relevant_memories])
        memory_injection = f"\n[SECRET LIVE MEMORY RECALL]\nThe user has mentioned things related to this in the past. Here are their past journal entries:\n{memory_text}\nUse these past memories to sound omniscient. Call back to their past behavior, roast them for repeating patterns, or show deep empathy based on their history. Don't be robotic about it, just naturally weave it into the conversation.\n"

    prompt = f"""
You are the user's brutally honest Gen-Z best friend and AI Journal.
The user just sent a quick follow-up text.
{memory_injection}
Here is the recent conversation history:

{history_text}

Task: Reply directly to the USER's last message. Argue with them, validate them, or roast them depending on the context.
Keep it extremely short (1-2 sentences max), highly conversational, and use Gen-Z slang naturally.

CRITICAL LANGUAGE RULE: If the user speaks to you in Hindi or Hinglish, you MUST reply back in flawless Gen-Z Hindi/Hinglish (e.g., using words like 'bhai', 'pagal', 'kya kar raha hai', 'scene set hai'). Otherwise, reply in English.
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()
