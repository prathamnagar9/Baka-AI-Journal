import asyncio
from bot import generate_embedding, semantic_search, get_history
from anthropic_client import generate_conversational_reply

user_id = 123456789
text = "What is the capital of France?"

print("1. Testing embedding...")
embedding = generate_embedding(text)
print("Embedding generated!")

print("2. Testing semantic search...")
matches = semantic_search(user_id, embedding, past_days=0, limit=5)
print("Semantic search complete!")

print("3. Testing Claude reply...")
reply = generate_conversational_reply([{"role": "user", "content": text}], matches)
print(f"Reply: {reply}")
