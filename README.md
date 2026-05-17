# Baka-AI-Journal: The Stealth Vault 💀

An autonomous, hyper-intelligent, brutally honest Gen-Z AI Companion and Journaling Vault built for Telegram. 

Unlike traditional AI assistants that are overly polite and generic, this bot acts as your "external brain." It possesses total recall of your life, psychoanalyzes your toxic loops, aggressively roasts your outfits, and holds you accountable.

## 🚀 Features

*   **Omniscient Memory (RAG):** Powered by Supabase (pgvector). The bot semantically searches your entire journal history in real-time to call out your hypocrisies and repeating patterns.
*   **Vision Mode:** Powered by Claude 4.6 Sonnet. Send a photo of your outfit, food, or homework, and get brutally roasted or analyzed instantly.
*   **Live Web Access:** Automatically triggers DuckDuckGo internet searches if you ask questions it doesn't know the answer to.
*   **Zero-Cost Background Processing:** Uses Google Gemini Flash to invisibly transcribe voice notes and extract structured JSON data (moods, goals, people) for $0.
*   **Background Cron Jobs:** Ghost protocol (texts you if you disappear for 48 hours), wellness checks (texts you if your mood score is extremely low), and daily goal accountability.
*   **Admin Broadcasts:** A hardcoded `/broadcast` command that lets the admin push mass messages to all users globally.

## 🛠️ Architecture

*   **Telegram Bot API:** Python `python-telegram-bot`
*   **AI Engine (Conversation & Vision):** Anthropic Claude 4.6 Sonnet
*   **AI Engine (Transcription & Processing):** Google Gemini 2.5 Flash
*   **Database & Vector Search:** Supabase (PostgreSQL + pgvector 3072-dim)
*   **Hosting:** AWS EC2 (Ubuntu) running in `tmux`

## ⚙️ Setup & Deployment

1. Clone this repository.
2. Create a `venv` and run `pip install -r requirements.txt`.
3. Create a `.env` file with the following keys:
   ```env
   TELEGRAM_BOT_TOKEN=your_token
   GOOGLE_API_KEY=your_key
   ANTHROPIC_API_KEY=your_key
   SUPABASE_URL=your_url
   SUPABASE_KEY=your_anon_key
   ```
4. Run `schema.sql` and `add_user_id_schema.sql` in your Supabase SQL editor to create the necessary tables and vector matching RPC functions.
5. Run `python bot.py` to boot up the vault.

## 🔒 Privacy & Data
This bot supports multi-tenancy. Every entry is securely locked to a specific Telegram `user_id`. The bot's short-term conversational cache is stored locally on the server in `bot_config.json`.
