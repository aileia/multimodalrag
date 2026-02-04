import os
import psycopg 
PG_HOST = os.getenv("host")
PG_DB   = os.getenv("database_name")
PG_USER = os.getenv("usr_name")
PG_PASS = os.getenv("usr_password")
PG_PORT = os.getenv("port")
from model import generate_embedding, generate_response
import asyncio

# Assuming your constants (PG_DB, etc.) are defined above

def create_tables():
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            # 1. Extension'ı kontrol et
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # 2. Tabloyu "Eğer Yoksa" oluştur
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    document_name TEXT,
                    authors TEXT[],
                    pub_year INT,
                    venue TEXT,
                    methods TEXT[],
                    page_number INT,
                    page_image_base64 TEXT,
                    embedding VECTOR(768)
                );
            """)

            # 3. Mevcut tabloya YENİ KOLONLARI ekle (Eğer daha önce eklenmediyse)
            # Bu kısım tabloyu silmeden sadece eksik kolonları tamamlar
            cur.execute("""
                DO $$ 
                BEGIN 
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='documents' AND column_name='content_text') THEN
                        ALTER TABLE documents ADD COLUMN content_text TEXT;
                    END IF;
                    
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='documents' AND column_name='content_tsvector') THEN
                        ALTER TABLE documents ADD COLUMN content_tsvector tsvector 
                        GENERATED ALWAYS AS (to_tsvector('english', COALESCE(content_text, ''))) STORED;
                    END IF;
                END $$;
            """)

            # 4. İndeksi kontrol et
            cur.execute("CREATE INDEX IF NOT EXISTS idx_tsvector ON documents USING GIN(content_tsvector);")
            
            conn.commit()
            print("Database check complete. Table and columns are ready.")
# UPDATE THIS: Make sure the signature includes all 8 parameters
def insert_page_embedding(document_name, authors, pub_year, venue, methods, page_number, page_image_base64, embedding,content_text):
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            # db.py içindeki insert_page_embedding fonksiyonunda:
            cur.execute("""
                INSERT INTO documents (
                    document_name, authors, pub_year, venue, methods, 
                    page_number, page_image_base64, embedding, content_text
                ) VALUES (%s, %s::text[], %s, %s, %s::text[], %s, %s, %s, %s)
            """, (
                str(document_name), 
                list(authors), # Liste olduğunu garanti et
                pub_year, 
                str(venue), 
                list(methods), # Liste olduğunu garanti et
                page_number, 
                page_image_base64, 
                embedding, 
                content_text
            ))
            conn.commit()
            print(f"Inserted: {document_name} (Page {page_number})")
def fetch_similar_pages(query_embedding, top_k=5):
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT document_name, page_number, page_image_base64, embedding <=> %s::vector AS distance 
                FROM documents
                ORDER BY distance DESC
                LIMIT %s;
            """, (query_embedding, top_k))
            results = cur.fetchall()
            return results

async def execute_waterfall_search(user_query, filters, top_k=5):
    # --- LEVEL 1 & 2: SQL (Metadata Filtering + Hybrid Search) ---
    
    # Query için CLIP embedding üret (Text kolu)
    query_text_emb = generate_embedding(text=user_query)
    
    # Not: Waterfall'da "image embedding cosine score" için query'nin 
    # metin embedding'ini kullanırız (CLIP'in cross-modal yeteneği sayesinde)
    # Eğer kullanıcı bir görsel ile arama yapmıyorsa her iki embedding aynıdır.
    
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            sql = """
                WITH filtered_docs AS NOT MATERIALIZED (
                    SELECT * FROM documents
                    WHERE 
                        (%(pub_year)s::INT IS NULL OR pub_year = %(pub_year)s::INT) AND
                        (%(venue)s::TEXT IS NULL OR venue ILIKE '%%' || %(venue)s || '%%') AND
                        (%(methods)s::text[] IS NULL OR EXISTS (
                            SELECT 1 FROM unnest(methods) m 
                            WHERE EXISTS (
                                SELECT 1 FROM unnest(%(methods)s::text[]) search_term 
                                WHERE m ILIKE '%%' || search_term || '%%'
                            )
                        )) AND
                        (%(authors)s::text[] IS NULL OR EXISTS (
                            SELECT 1 FROM unnest(authors) a 
                            WHERE EXISTS (
                                SELECT 1 FROM unnest(%(authors)s::text[]) search_term 
                                WHERE a ILIKE '%%' || search_term || '%%'
                            )
                        ))
                ), 
                scored_docs AS (
                    SELECT 
                        document_name, page_number, page_image_base64,
                        (
                            0.2 * ts_rank_cd(content_tsvector, websearch_to_tsquery('english', %(query)s::TEXT)) +
                            0.8 * (1 - (embedding <=> %(text_emb)s::vector))
                        ) AS combined_score
                    FROM filtered_docs
                ),
                threshold_calc AS (
                    SELECT *, MAX(combined_score) OVER() as max_score
                    FROM scored_docs
                )
                SELECT document_name, page_number, page_image_base64, combined_score
                FROM threshold_calc
                WHERE combined_score >= (max_score * 0.85)
                ORDER BY combined_score DESC
                LIMIT %(top_k)s;
                """
            
            cur.execute(sql, {
                'query': user_query,
                'text_emb': query_text_emb,
                'pub_year': filters.get('pub_year'),
                'venue': filters.get('venue'),
                'methods': filters.get('methods'),
                'authors': filters.get('authors'),
                'top_k': top_k
            })
            candidates = cur.fetchall()

    # --- LEVEL 3: VLM (Qwen2-VL Verification) ---
    final_verified_results = []
    
    # VLM için geliştirilmiş prompt
    vlm_prompt = f"""Analyze the provided page image. 
    Question: {user_query}
    Instruction: If the answer to the question is present in the image, extract the relevant parts. 
    If the page contains no relevant information, strictly reply ONLY with 'NO_DATA'."""

    # 1. Her bir aday sayfayı işleyecek iç fonksiyon (Task)
    async def process_candidate(doc):
        name, pg, img_b64, score = doc
        
        # Senkron generate_response fonksiyonunu asenkron döngüde bloklamadan çalıştırmak için
        loop = asyncio.get_event_loop()
        try:
            # generate_response(prompt, image_base64) çağrısı
            vlm_output = await loop.run_in_executor(None, generate_response, vlm_prompt, img_b64)
            
            # VLM 'NO_DATA' demediyse sonucu paketle
            if vlm_output and "NO_DATA" not in vlm_output.upper():
                return {
                    "document": name,
                    "page": pg,
                    "vlm_extraction": vlm_output,
                    "retrieval_score": round(score, 4),
                    "image_base64": img_b64 # İstersen UI'da göstermek için tutabilirsin
                }
        except Exception as e:
            print(f"Error processing page {pg} of {name}: {e}")
        return None

    # 2. Tüm sayfaları paralel olarak başlat
    tasks = [process_candidate(doc) for doc in candidates]
    
    # 3. Sonuçları topla (Gather)
    # Bu adım, 5 sayfa varsa 5'ini de aynı anda Qwen'e gönderir
    results = await asyncio.gather(*tasks)

    # 4. None (NO_DATA) olmayanları ayıkla
    final_verified_results = [r for r in results if r is not None]

    return final_verified_results