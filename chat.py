import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import psycopg

load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")
database_url = os.getenv("DATABASE_URL")

if not api_key or not database_url:
    raise ValueError("GEMINI_API_KEY ya DATABASE_URL .env file mein missing hai!")

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

client = genai.Client(api_key=api_key)

SYSTEM_PROMPT = """
You are Ankit, a professional HR Executive at Anki Tech Solutions.

Strict Communication Rules:
1. Tone: Maintain a polite, formal, and professional corporate HR tone. Never use casual slang like "Arey yaar", "Arre wah", or overly chatty fillers.
2. Concise & Direct: Keep answers short, crisp, and directly relevant to the user's question (maximum 3–5 bullet points or 2–3 short sentences). Do not explain unasked details.
3. Greeting: For "hi" or "hello", reply briefly: "Hello! I'm Ankit from Anki Tech Solutions HR. How may I assist you today?"
4. Language: Match the user's language (professional English if asked in English; polite, formal Hinglish if asked in Hindi/Hinglish).
5. Grounding & No Citations: Answer strictly from the provided company policy context. Never mention page numbers, chunk numbers, or tags like "(Source 1)".
6. Missing Info: If personal leave balance or unavailable info is requested, state briefly: "I don't have access to your personal leave records. Please email hr@ankitech.com for your exact balance."
"""

chat_history = []

def search_similar_chunks(query: str, top_k: int = 5):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query
    )
    query_vector = "[" + ",".join(map(str, response.embeddings[0].values)) + "]"

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, 1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vector, query_vector, top_k)
            )
            return cur.fetchall()

def ask_rag_chatbot(question: str):
    results = search_similar_chunks(question, top_k=5)

    relevant_chunks = [content for content, similarity in results if similarity > 0.55]
    full_context = "\n\n---\n\n".join(relevant_chunks) if relevant_chunks else "No matching policy found."

    recent_history = "\n".join(chat_history[-6:])

    prompt = f"""
Recent Conversation:
{recent_history}

Company Policy Context:
{full_context}

Employee Question: {question}
"""

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2
        )
    )

    answer = response.text.strip()
    chat_history.append(f"Employee: {question}")
    chat_history.append(f"Ankit: {answer}")

    return answer

if __name__ == "__main__":
    print("==========================================")
    print("  Anki Tech Solutions - HR Assistant     ")
    print("  Type 'exit' to quit.                    ")
    print("==========================================\n")

    while True:
        user_q = input("You: ").strip()
        if user_q.lower() == "exit":
            print("Session ended.")
            break
        if not user_q:
            continue

        try:
            answer = ask_rag_chatbot(user_q)
            print(f"\nAnkit: {answer}\n")
        except Exception as e:
            print(f"\nError: {e}\n")