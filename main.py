import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
import psycopg

# .env file se keys load karein
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")
database_url = os.getenv("DATABASE_URL")

if not api_key or not database_url:
    raise ValueError("GEMINI_API_KEY ya DATABASE_URL .env file mein missing hai!")

EMBEDDING_MODEL = "gemini-embedding-001"
client = genai.Client(api_key=api_key)

# 1. PDF read karein aur page number ke saath chunks banayein
reader = PdfReader("Leave_Rules.pdf")
chunk_size = 500
overlap = 50
chunk_records = []  # (text, page_number) store karne ke liye

for page_num, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    start = 0
    while start < len(page_text):
        end = start + chunk_size
        chunk_text = page_text[start:end].strip()
        if chunk_text:
            chunk_records.append((chunk_text, page_num))
        start += chunk_size - overlap

print(f"Total {len(chunk_records)} chunks taiyar hain. Embeddings generate ho rahe hain...")

# 2. Saare chunks ke embeddings ek saath generate karein
texts_only = [record[0] for record in chunk_records]
response = client.models.embed_content(
    model=EMBEDDING_MODEL,
    contents=texts_only
)

# 3. Neon PostgreSQL + pgvector mein insert karein
with psycopg.connect(database_url) as conn:
    with conn.cursor() as cur:
        # Purana duplicate data saaf karne ke liye (optional)
        cur.execute("TRUNCATE TABLE document_chunks RESTART IDENTITY;")

        for (text, page_num), embedding in zip(chunk_records, response.embeddings):
            vector_str = "[" + ",".join(map(str, embedding.values)) + "]"
            cur.execute(
                """
                INSERT INTO document_chunks (content, embedding, page_number)
                VALUES (%s, %s::vector, %s)
                """,
                (text, vector_str, page_num)
            )
    conn.commit()

print(f"Success! Saare {len(chunk_records)} chunks aur unke embeddings Neon database mein save ho gaye hain.")