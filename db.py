import os
import psycopg 
PG_HOST = os.getenv("host")
PG_DB   = os.getenv("database_name")
PG_USER = os.getenv("usr_name")
PG_PASS = os.getenv("usr_password")
PG_PORT = os.getenv("port")

def create_tables():
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    document_name TEXT,
                    page_number INT,
                    page_image_base64 TEXT,
                    embedding VECTOR(1280)
                );
            """)
            conn.commit()
            print("Tables created successfully")    

def insert_page_embedding(document_name, page_number, page_image_base64, embedding):
    with psycopg.connect(dbname=PG_DB, user=PG_USER, password=PG_PASS, host=PG_HOST, port=PG_PORT) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO documents (document_name, page_number, page_image_base64, embedding)
                VALUES (%s, %s, %s, %s);
            """, (document_name, page_number, page_image_base64, embedding))
            conn.commit()
            print(f"Inserted embedding for {document_name} page {page_number}")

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
        
