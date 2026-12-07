import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# 1. Verify the key is actually loaded
api_key = os.getenv("GOOGLE_API_KEY")
print("API key loaded:", bool(api_key))

# 2. Use REST transport and a timeout so it never hangs silently
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    timeout=15,
    max_retries=0
)

print("Calling Gemini...")
response = llm.invoke("Reply with 'Gemini is connected!' if you can read this.")
print(response.content)
