import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.core.config import load_settings


def main() -> None:
    load_dotenv()
    settings = load_settings()

    api_key = os.getenv("GOOGLE_API_KEY")
    print("API key loaded:", bool(api_key))

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=0,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )

    print("Calling Gemini...")
    response = llm.invoke("Reply with 'Gemini is connected!' if you can read this.")
    print(response.content)


if __name__ == "__main__":
    main()
