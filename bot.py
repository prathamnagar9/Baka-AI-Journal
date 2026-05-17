import os
import json
import logging
import pytz
import io
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, BotCommand
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, filters, ContextTypes

from database import save_entry, save_extraction, get_recent_entries, semantic_search, reset_database
from anthropic_client import generate_weekly_summary, generate_genz_pep_talk, generate_monthly_analysis, generate_ghost_checkin, generate_wellness_checkin, generate_accountability_check, generate_conversational_reply, generate_vision_reply
from gemini_client import extract_journal_data, transcribe_audio, generate_embedding

# Enable logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

load_dotenv()

CONFIG_FILE = "bot_config.json"

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return {}

def save_config(config):
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f)

def update_chat_id(user_id: int, chat_id: int):
    config = load_config()
    if "users" not in config:
        config["users"] = {}
    config["users"][str(user_id)] = chat_id
    save_config(config)

def append_to_history(user_id: int, role: str, content: str):
    config = load_config()
    if "history" not in config:
        config["history"] = {}
    user_str = str(user_id)
    history = config["history"].get(user_str, [])
    history.append({"role": role, "content": content})
    if len(history) > 15:
        history = history[-15:]
    config["history"][user_str] = history
    save_config(config)

def get_history(user_id: int):
    return load_config().get("history", {}).get(str(user_id), [])

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a message when the command /start is issued."""
    user = update.effective_user
    
    welcome_message = (
        f"Hey {user.mention_html()}! ✨ Welcome to your **Live Gen-Z AI Companion & Stealth Vault**! 🔒\n\n"
        "I'm here to chat, roast you, keep you accountable, and track your vibes over time.\n\n"
        "**How to use me:**\n"
        "💬 **Chat with me**: Just text me or send a voice note about your day. I'll reply instantly like a real friend.\n"
        "🕵️ **The Stealth Vault**: While we chat, I will secretly extract your mood, goals, and topics and save them to the cloud so we can analyze your life later.\n\n"
        "**Commands you can use:**\n"
        "🔹 /summary - Gets a brutally honest weekly 'Vibe Check' report of your last 7 days.\n"
        "🔹 /monthly - Uses Deep Vector Search to find historical loops (stuff you've been complaining about for months).\n"
        "🔹 /stats - Generate a neon graph of your mood trajectory.\n"
        "🔹 /reset - Open the interactive menu to delete your history.\n\n"
        "Send your first text or voice note to get started!\n\n"
        "✨ _Made by @ezio_revelations_"
    )
    
    await update.message.reply_html(welcome_message)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text messages (Stealth Vault)."""
    user_id = update.effective_user.id
    update_chat_id(user_id, update.effective_chat.id)
    text = update.message.text
    
    append_to_history(user_id, "user", text)
    msg = await update.message.reply_text("💬 *Typing...*", parse_mode='Markdown')
    
    # 1. RAG & Conversational Reply
    try:
        # Generate embedding instantly for live memory search
        embedding = generate_embedding(text)
        historical_matches = semantic_search(user_id, embedding, past_days=0, limit=5)
        
        reply = generate_conversational_reply(get_history(user_id), historical_matches)
        await msg.edit_text(reply)
        append_to_history(user_id, "assistant", reply)
    except Exception as e:
        logger.error(f"Error in conversation: {e}")
        await msg.edit_text("Wait, I lost my train of thought. Error!")
        return

    # 2. Stealth Vault Extraction (Runs in background secretly)
    try:
        entry_id = save_entry(user_id=user_id, raw_text=text, entry_type="text", embedding=embedding)
        extracted_data = extract_journal_data(text)
        save_extraction(entry_id, extracted_data)
    except Exception as e:
        logger.error(f"Error in stealth vault extraction: {e}")

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming voice messages."""
    user_id = update.effective_user.id
    update_chat_id(user_id, update.effective_chat.id)
    msg = await update.message.reply_text("🎧 *Listening...*", parse_mode='Markdown')
    try:
        # Download the voice note
        voice_file = await update.message.voice.get_file()
        file_path = f"temp_voice_{update.message.message_id}.ogg"
        await voice_file.download_to_drive(file_path)
        
        # Transcribe
        transcription = transcribe_audio(file_path)
        if os.path.exists(file_path):
            os.remove(file_path)
            
        await msg.edit_text(f"✍️ *Transcribed! Checking vibes...*", parse_mode='Markdown')
        append_to_history(user_id, "user", transcription)
        
        # Live RAG Memory Search
        embedding = generate_embedding(transcription)
        historical_matches = semantic_search(user_id, embedding, past_days=0, limit=5)
        
        # Conversational Reply
        reply = generate_conversational_reply(get_history(user_id), historical_matches)
        append_to_history(user_id, "assistant", reply)
        
        # Stealth Vault Data Extraction & Save
        entry_id = save_entry(user_id=user_id, raw_text=transcription, entry_type="voice", embedding=embedding)
        extracted_data = extract_journal_data(transcription)
        save_extraction(entry_id, extracted_data)
        
        mood = extracted_data.get('mood_score', 'N/A')
        
        final_message = f"🧠 **Vibes: {mood}/10**\n\n{reply}"
        await msg.edit_text(final_message, parse_mode='Markdown')
            
        # Delete the original voice note from the chat for maximum security
        try:
            await update.message.delete()
        except Exception as e:
            logger.error(f"Failed to delete voice note message: {e}")
        
    except Exception as e:
        logger.error(f"Error processing voice entry: {e}")
        await msg.edit_text("There was an error processing your voice note.")

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming photos for Vision Mode fit checks and food roasts."""
    user_id = update.effective_user.id
    msg = await update.message.reply_text("👀 Analyzing image...", parse_mode='Markdown')
    
    try:
        photo_file = await update.message.photo[-1].get_file()
        file_path = f"temp_photo_{user_id}.jpg"
        await photo_file.download_to_drive(file_path)
        
        caption = update.message.caption or ""
        
        reply = generate_vision_reply(get_history(user_id), file_path, caption)
        await msg.edit_text(reply)
        append_to_history(user_id, "assistant", reply)
        
        import os
        if os.path.exists(file_path):
            os.remove(file_path)
            
    except Exception as e:
        logger.error(f"Error processing photo: {e}")
        await msg.edit_text("Wait, my vision is blurry. Something went wrong.")

async def handle_summary(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /summary command to generate a weekly report."""
    user_id = update.effective_user.id
    msg = await update.message.reply_text("🔍 Digging through your journals for the past 7 days. Analyzing patterns...")
    try:
        entries = get_recent_entries(user_id, days=7)
        if not entries:
            await msg.edit_text("You haven't logged any entries in the past 7 days!")
            return
            
        summary = generate_weekly_summary(entries)
        await msg.edit_text(f"🌟 **Your Weekly AI Insight Report** 🌟\n\n{summary}", parse_mode='Markdown')
    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        await msg.edit_text("There was an error generating your weekly summary.")

ADMIN_ID = 719924684

async def handle_broadcast(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Admin command to broadcast a message to all users."""
    user_id = update.effective_user.id
    if user_id != ADMIN_ID:
        await update.message.reply_text("⛔ You are not authorized to use this command.")
        return
        
    text = update.message.text.replace("/broadcast", "").strip()
    if not text:
        await update.message.reply_text("Usage: `/broadcast Your message here`", parse_mode='Markdown')
        return
        
    config = load_config()
    users = config.get("users", {})
    
    count = 0
    await update.message.reply_text(f"⏳ Broadcasting to {len(users)} users...")
    
    for u_id_str, chat_id in users.items():
        try:
            await context.bot.send_message(chat_id=chat_id, text=f"🚀 **UPDATE ALREADY LIVE** 🚀\n\n{text}", parse_mode='Markdown')
            count += 1
        except Exception as e:
            logger.error(f"Failed to broadcast to {u_id_str}: {e}")
            
    await update.message.reply_text(f"✅ Successfully broadcasted message to {count} users.")

async def handle_monthly(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /monthly command to generate a deep analysis using vector search."""
    user_id = update.effective_user.id
    msg = await update.message.reply_text("🧠 Booting up vector search. Comparing this month to your entire history...")
    try:
        # Get entries from the last 30 days
        current_entries = get_recent_entries(user_id, days=30)
        if not current_entries:
            await msg.edit_text("You haven't logged any entries this month!")
            return
            
        # Combine the text of all current entries to create a master "theme" embedding
        combined_text = " ".join([e.get('raw_text', '') for e in current_entries])
        query_embedding = generate_embedding(combined_text)
        
        # Search for similar entries older than 30 days
        historical_matches = semantic_search(user_id, query_embedding, past_days=30, limit=10)
        
        if not historical_matches:
            await msg.edit_text("You don't have enough older entries in the database to find historical loops yet! Keep journaling.")
            return
            
        # Generate the analysis
        analysis = generate_monthly_analysis(current_entries, historical_matches)
        await msg.edit_text(f"🔮 **Monthly Deep Analysis (Pattern Detection)** 🔮\n\n{analysis}", parse_mode='Markdown')
    except Exception as e:
        logger.error(f"Error generating monthly analysis: {e}")
        await msg.edit_text("There was an error generating your monthly analysis. Make sure you updated the database schema.")

async def handle_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /stats command to generate a mood trajectory graph."""
    user_id = update.effective_user.id
    msg = await update.message.reply_text("📊 *Booting up the analytics engine...*", parse_mode='Markdown')
    try:
        entries = get_recent_entries(user_id, days=30)
        dates = []
        moods = []
        for entry in entries:
            ext = entry.get('extractions', [])
            if ext:
                mood = ext[0].get('mood_score')
                if mood and isinstance(mood, int):
                    date_str = entry.get('created_at', '')[5:10] # MM-DD
                    dates.append(date_str)
                    moods.append(mood)
                    
        if len(moods) < 2:
            await msg.edit_text("You need at least 2 journal entries with a mood score to generate a chart!")
            return
            
        # Create dark neon styled plot
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Plot glowing line
        sns.lineplot(x=dates, y=moods, color="#00ffcc", linewidth=3, marker="o", markersize=8, ax=ax)
        
        ax.set_title("Vibe Trajectory (Last 30 Days)", color="#ff00ff", fontsize=16, fontweight="bold", pad=20)
        ax.set_ylim(0, 10)
        ax.set_ylabel("Mood Score (0-10)", color="#ffffff", fontsize=12)
        ax.tick_params(colors="#aaaaaa", rotation=45)
        
        # Add faint grid
        ax.grid(color='#333333', linestyle='--', linewidth=1, alpha=0.5)
        
        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', facecolor='#111111')
        buf.seek(0)
        
        await update.message.reply_photo(photo=buf, caption="📈 **Here is your official Vibe Trajectory!**")
        await msg.delete()
        plt.close(fig)
        
    except Exception as e:
        logger.error(f"Error generating stats: {e}")
        await msg.edit_text("Failed to generate your vibe chart. Sorry bestie.")

async def handle_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /reset command to show options."""
    keyboard = [
        [InlineKeyboardButton("Last 24 Hours", callback_data="reset_1")],
        [InlineKeyboardButton("Last 7 Days", callback_data="reset_7")],
        [InlineKeyboardButton("Last 30 Days", callback_data="reset_30")],
        [InlineKeyboardButton("Nuke Everything 🔥", callback_data="reset_all")],
        [InlineKeyboardButton("Cancel", callback_data="reset_cancel")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(
        "🚨 **Initiating Protocol: Burn Memory** 🚨\n\nHow much history do you want to wipe from the vault?",
        reply_markup=reply_markup,
        parse_mode='Markdown'
    )

async def reset_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles button clicks for the reset command."""
    query = update.callback_query
    user_id = update.effective_user.id
    await query.answer()
    
    data = query.data
    if data == "reset_cancel":
        await query.edit_message_text("✅ Reset cancelled. Your vault is safe.")
        return
        
    try:
        if data == "reset_all":
            reset_database(user_id, days=None)
            
            # Wipe short-term memory cache
            config = load_config()
            if "history" in config and str(user_id) in config["history"]:
                config["history"][str(user_id)] = []
                save_config(config)
                
            await query.edit_message_text("✨ **Vault Cleared!** ✨\n\nAll your entries and recent chat history have been permanently deleted.", parse_mode='Markdown')
        elif data.startswith("reset_"):
            days = int(data.split("_")[1])
            reset_database(user_id, days=days)
            await query.edit_message_text(f"✨ **Memory Wiped!** ✨\n\nYour entries from the last {days} days have been permanently deleted.", parse_mode='Markdown')
    except Exception as e:
        logger.error(f"Error resetting database: {e}")
        await query.edit_message_text("Failed to reset the database. Please check server logs.")

async def ghost_protocol_job(context: ContextTypes.DEFAULT_TYPE):
    """Background job to text the user if they ghost or have low mood."""
    config = load_config()
    users = config.get("users", {})
    if not users:
        return
        
    now_utc = datetime.now(pytz.utc)
    
    for user_id_str, chat_id in users.items():
        user_id = int(user_id_str)
        recent_entries = get_recent_entries(user_id, days=3)
        
        last_notif_dict = config.setdefault("last_notification_sent", {})
        last_notif = last_notif_dict.get(user_id_str)
        
        if not recent_entries:
            # Check if we already notified them recently to avoid spam
            if last_notif and (now_utc - datetime.fromisoformat(last_notif)).total_seconds() < 86400:
                continue # Already annoyed them today
                    
            # Generate custom ghost message
            try:
                message = generate_ghost_checkin()
                await context.bot.send_message(chat_id=chat_id, text=f"👻 **Ghost Protocol Activated** 👻\n\n{message}", parse_mode='Markdown')
                last_notif_dict[user_id_str] = now_utc.isoformat()
                save_config(config)
            except Exception as e:
                logger.error(f"Ghost checkin failed for user {user_id}: {e}")
            continue

        latest_entry = recent_entries[-1]
        last_time = datetime.fromisoformat(latest_entry['created_at'])
        hours_since = (now_utc - last_time).total_seconds() / 3600
        
        # Ghost check (48 hours)
        if hours_since > 48:
            if last_notif and (now_utc - datetime.fromisoformat(last_notif)).total_seconds() < 86400:
                continue
                
            try:
                message = generate_ghost_checkin()
                await context.bot.send_message(chat_id=chat_id, text=f"👻 **Ghost Protocol Activated** 👻\n\n{message}", parse_mode='Markdown')
                last_notif_dict[user_id_str] = now_utc.isoformat()
                save_config(config)
            except Exception as e:
                logger.error(f"Ghost checkin failed for user {user_id}: {e}")
            continue
            
        # Low mood check (12 hours later)
        extractions = latest_entry.get('extractions', [])
        ext = extractions[0] if extractions else {}
        mood = ext.get('mood_score')
        
        if mood is not None and isinstance(mood, int) and mood <= 3 and hours_since > 12:
            if last_notif and (now_utc - datetime.fromisoformat(last_notif)).total_seconds() < 43200: # Wait 12h between notifs
                continue
                
            try:
                message = generate_wellness_checkin(latest_entry['raw_text'])
                await context.bot.send_message(chat_id=chat_id, text=f"🩺 **Wellness Check** 🩺\n\n{message}", parse_mode='Markdown')
                last_notif_dict[user_id_str] = now_utc.isoformat()
                save_config(config)
            except Exception as e:
                logger.error(f"Wellness checkin failed for user {user_id}: {e}")

async def accountability_job(context: ContextTypes.DEFAULT_TYPE):
    """Background job to text the user and ask if they completed their goals from yesterday."""
    config = load_config()
    users = config.get("users", {})
    if not users:
        return
        
    now_utc = datetime.now(pytz.utc)
    
    for user_id_str, chat_id in users.items():
        user_id = int(user_id_str)
        recent_entries = get_recent_entries(user_id, days=2)
        if not recent_entries:
            continue
            
        # We want to find goals from entries that are roughly 24 hours old (between 18 and 30 hours ago)
        goals_to_check = []
        for entry in recent_entries:
            entry_time = datetime.fromisoformat(entry['created_at'])
            hours_since = (now_utc - entry_time).total_seconds() / 3600
            
            if 18 <= hours_since <= 30:
                extractions = entry.get('extractions', [])
                ext = extractions[0] if extractions else {}
                goals = ext.get('goals', [])
                if goals:
                    goals_to_check.extend(goals)
                    
        if goals_to_check:
            last_notif_dict = config.setdefault("last_accountability_sent", {})
            last_notif = last_notif_dict.get(user_id_str)
            
            if last_notif and (now_utc - datetime.fromisoformat(last_notif)).total_seconds() < 72000: # Wait 20h between notifs
                continue 
                
            try:
                message = generate_accountability_check(goals_to_check)
                await context.bot.send_message(chat_id=chat_id, text=f"🎯 **Accountability Check** 🎯\n\n{message}", parse_mode='Markdown')
                last_notif_dict[user_id_str] = now_utc.isoformat()
                save_config(config)
            except Exception as e:
                logger.error(f"Accountability check failed for user {user_id}: {e}")

async def post_init(application: Application) -> None:
    """Syncs the bot commands with the Telegram UI menu."""
    await application.bot.set_my_commands([
        BotCommand("start", "Boot up the vault and see instructions"),
        BotCommand("summary", "Get a brutally honest weekly Vibe Check report"),
        BotCommand("monthly", "Deep vector search for historical loops"),
        BotCommand("stats", "Generate a neon graph of your mood trajectory"),
        BotCommand("reset", "Permanently delete your history from the vault")
    ])
    
    try:
        await application.bot.set_my_short_description("Your brutally honest Gen-Z AI Companion & Stealth Vault. 🔒 Made by @ezio_revelations")
        await application.bot.set_my_description("A live conversational Gen-Z bot that tracks your vibes, argues with you, and keeps you accountable while secretly building a journal vault in the background.\n\nMade by @ezio_revelations")
    except Exception as e:
        logger.error(f"Could not set bot bio: {e}")

def main() -> None:
    """Start the bot."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    application = Application.builder().token(token).post_init(post_init).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("summary", handle_summary))
    application.add_handler(CommandHandler("monthly", handle_monthly))
    application.add_handler(CommandHandler("stats", handle_stats))
    application.add_handler(CommandHandler("reset", handle_reset))
    application.add_handler(CommandHandler("broadcast", handle_broadcast))
    application.add_handler(CallbackQueryHandler(reset_callback, pattern="^reset_"))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(MessageHandler(filters.VOICE, handle_voice))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    # Run the ghost protocol every 2 hours
    job_queue = application.job_queue
    job_queue.run_repeating(ghost_protocol_job, interval=7200, first=10)
    
    # Run the accountability tracker every 4 hours
    job_queue.run_repeating(accountability_job, interval=14400, first=30)

    # Run the bot until the user presses Ctrl-C
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
