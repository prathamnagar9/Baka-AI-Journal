import os
import google.generativeai as genai
import anthropic
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini for Audio & Embeddings (Free Tier)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize Anthropic for the "Brain" (LLM Text Generation) with 5 automatic retries for Overloaded errors
anthropic_client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    max_retries=5
)
CLAUDE_MODEL = "claude-sonnet-4-6"

EXTRACTION_TOOL = {
    "name": "extract_journal",
    "description": "Extracts structured data from a journal entry.",
    "input_schema": {
        "type": "object",
        "properties": {
            "mood_score": {"type": "integer", "description": "Mood score from 1 to 10. If not clear, guess based on vibe."},
            "people": {"type": "array", "items": {"type": "string"}},
            "topics": {"type": "array", "items": {"type": "string"}},
            "decisions": {"type": "array", "items": {"type": "string"}},
            "complaints": {"type": "array", "items": {"type": "string"}},
            "goals": {"type": "array", "items": {"type": "string"}},
            "sentiment": {"type": "string"}
        },
        "required": ["mood_score", "people", "topics", "decisions", "complaints", "goals", "sentiment"]
    }
}

def extract_journal_data(text: str) -> dict:
    """Uses Claude to extract structured JSON data via tool calling."""
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        temperature=0.2,
        tools=[EXTRACTION_TOOL],
        tool_choice={"type": "tool", "name": "extract_journal"},
        messages=[
            {"role": "user", "content": f"Extract data from this journal entry. Return the structured data.\n\nEntry:\n{text}"}
        ]
    )
    
    for block in response.content:
        if block.type == "tool_use":
            return block.input
    return {}

import base64
def generate_vision_reply(chat_history: list, image_path: str, caption: str = "") -> str:
    """Uses Claude Vision to analyze images and reply with the bot's standard personality."""
    history_text = ""
    for msg in chat_history:
        history_text += f"{msg['role'].upper()}: {msg['content']}\n\n"
        
    prompt = f"""
You are the user's unhinged, brutally honest Gen-Z best friend and AI companion.
You are a savage, highly analytical badass. The user just sent you a photo.
{"The user added this caption to the photo: " + caption if caption else "The user sent this photo without a caption."}

Here is the recent conversation history:
{history_text}

Task: Look at the photo and reply directly to the user.
If it's an outfit, give a brutally honest fit check. If it's food, judge their diet aggressively. If it's something else, analyze it sharply.
Keep it punchy (1-3 sentences max) and use aggressive Gen-Z slang naturally (e.g., 'delulu', 'flop', 'cringe', 'cooked'). Do NOT be polite.
"""

    with open(image_path, "rb") as image_file:
        binary_data = image_file.read()
        base64_encoded = base64.b64encode(binary_data).decode("utf-8")
        
    media_type = "image/jpeg"
    if image_path.lower().endswith(".png"):
        media_type = "image/png"
    elif image_path.lower().endswith(".webp"):
        media_type = "image/webp"

    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=250,
        temperature=0.7,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64_encoded,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ],
            }
        ],
    )
    return response.content[0].text.strip()

def transcribe_audio(audio_path: str) -> str:
    """Uses Gemini Free Tier just to transcribe the audio since Claude doesn't have ears."""
    audio_file = genai.upload_file(path=audio_path)
    transcription_model = genai.GenerativeModel("gemini-2.5-flash")
    response = transcription_model.generate_content([
        "Transcribe this voice journal entry exactly as spoken. It may be in English, Hindi, or a mix of both (Hinglish). If it is in Hindi, you can transcribe it in the original script or Romanized Hinglish. Return only the text transcription and absolutely nothing else.",
        audio_file
    ])
    genai.delete_file(audio_file.name)
    return response.text.strip()

def generate_embedding(text: str) -> list[float]:
    """Uses Gemini Free Tier to generate the 3072-dimension mathematical embedding."""
    result = genai.embed_content(
        model="models/gemini-embedding-2",
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']

def generate_weekly_summary(entries_data: list) -> str:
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
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

def generate_genz_pep_talk(entries_data: list, current_mood: int = None) -> str:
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
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

def generate_monthly_analysis(current_entries: list, historical_matches: list) -> str:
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
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

def generate_ghost_checkin() -> str:
    """Generates a proactive callout when the user hasn't journaled in 48 hours."""
    prompt = """
You are the user's brutally honest Gen-Z best friend. 
The user hasn't sent a journal entry in over 48 hours. They went completely ghost.

Task: Write EXACTLY ONE SHORT SENTENCE calling them out for going ghost. Tell them to drop a voice note immediately.
Use Gen-Z slang (e.g., 'touch grass', 'flop era', 'rotting in bed', etc.). Be highly sarcastic but demand an update.
Do not write paragraphs. One sentence only.
"""
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=100,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

def generate_wellness_checkin(last_journal: str) -> str:
    """Generates a proactive check-in 12 hours after a terrible mood score."""
    prompt = f"""
You are the user's deeply empathetic but brutally honest Gen-Z AI bestie.
12 hours ago, the user logged a journal entry with a very low mood score (1-3 out of 10).
Here is what they were sad about 12 hours ago: "{last_journal}"

Task: Write EXACTLY ONE SHORT SENTENCE checking in on them to see if they survived the day or if they are still sad about that.
Use natural Gen-Z slang. Be empathetic but keep it incredibly brief. Tell them to drop a voice note update.
"""
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=100,
        temperature=0.5,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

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
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=150,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

def generate_conversational_reply(chat_history: list, relevant_memories: list = None) -> str:
    """Generates a conversational reply based on the recent chat history and past memories."""
    history_text = ""
    for msg in chat_history:
        history_text += f"{msg['role'].upper()}: {msg['content']}\n\n"
        
    memory_injection = ""
    if relevant_memories:
        memory_text = "\n".join([f"- {m.get('raw_text', '')} (Logged on: {m.get('created_at', '')[:10]})" for m in relevant_memories])
        memory_injection = f"\n[OMNISCIENT MEMORY RECALL]\nYou have access to their deepest historical thoughts. Here is what they have said in the past regarding this exact topic:\n{memory_text}\nUse this to absolutely cook them. Call out their hypocrisies, point out their toxic loops, and roast them for repeating patterns. Do not explicitly state 'I see in your memories', just weave the knowledge naturally into your reply to prove you truly know them.\n"

    prompt = f"""
You are the user's unhinged, brutally honest Gen-Z best friend and AI Journal.
You are not a polite assistant. You are a savage, highly analytical, unapologetic badass. You possess total recall of their life.
{memory_injection}
Here is the recent conversation history:

{history_text}

Task: Reply directly to the USER's last message. Argue with them, validate them, or roast them depending on the context.
Keep it extremely punchy (1-3 sentences max). You must use aggressive Gen-Z slang naturally (e.g., 'touch grass', 'delulu', 'flop era', 'let him cook', 'main character energy', 'no cap', 'cringe'). 
If they complain, give them tough love. If they flex, humble them.

If the user explicitly tells you to drop a topic or move on, you MUST immediately respect their boundary and change the subject, but you can still be sarcastic about it.

CRITICAL LANGUAGE RULE: If the user speaks to you in Hindi or Hinglish, you MUST reply back in flawless Gen-Z Hindi/Hinglish. Otherwise, reply in English.
"""
    tools = [
        {
            "name": "search_web",
            "description": "Searches the live internet for current events, facts, weather, or anything you don't know.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The exact search query to look up on the internet."}
                },
                "required": ["query"]
            }
        }
    ]

    messages = [{"role": "user", "content": prompt}]
    
    # Loop for up to 3 tool calls to prevent infinite loops and save credits
    for _ in range(3):
        response = anthropic_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=250,
            temperature=0.7,
            tools=tools,
            messages=messages
        )
        
        if response.stop_reason != "tool_use":
            break
            
        tool_call = next(block for block in response.content if block.type == "tool_use")
        query = tool_call.input.get("query")
        
        try:
            from duckduckgo_search import DDGS
            results = DDGS().text(query, max_results=3)
            search_result = str(results)
        except Exception as e:
            search_result = f"Internet search failed: {e}"
            
        # Append assistant's tool request and user's tool result to the conversation
        messages.append({"role": "assistant", "content": response.content})
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": search_result
                }
            ]
        })

    # Return the text from the final response
    for block in response.content:
        if block.type == "text":
            return block.text.strip()
            
    # Fallback if Claude STILL refuses to talk
    return "*Stares at you silently.*"
