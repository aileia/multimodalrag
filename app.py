
from dotenv import load_dotenv
load_dotenv()           
import streamlit as st
from model import generate_embedding, generate_response
from file_processing import process_pdf_with_docling, extract_paper_metadata
from db import fetch_similar_pages,create_tables, execute_waterfall_search,insert_page_embedding
from PIL import Image
import io
import base64
import os
import asyncio
import json
from pdf2image import convert_from_path

from PIL import Image as PILImage
import json
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional

# 1. Define the schema OUTSIDE the function for better performance
import json
import re
import os
import json
import google.generativeai as genai
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from dotenv import load_dotenv
load_dotenv()
# Setup API Key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
# Initialize the specific 8B model (Cheapest & Fast)

model = genai.GenerativeModel(

    model_name="gemini-2.5-flash",

    system_instruction="You are a research metadata extractor. Output valid JSON based on the user query."

)
import json

# 1. Define your schema (Keep this as is)
class PaperFilters(BaseModel):
    pub_year: Optional[int] = Field(None, description="The 4-digit publication year")
    venue: Optional[str] = Field(None, description="The journal or conference name")
    methods: Optional[List[str]] = Field(None, description="Technical terms")
    authors: Optional[List[str]] = Field(None, description="Author surnames")

# 2. Create a "Clean" schema for the Gemini API
# This removes the 'default' key that triggers the error
def clean_schema(schema):
    if not isinstance(schema, dict):
        return schema
    
    # 1. Handle anyOf (specifically for nullability)
    if "anyOf" in schema:
        # Find the type that isn't 'null'
        types = [item for item in schema["anyOf"] if item.get("type") != "null"]
        if types:
            # Take the first real type and merge it into the current schema
            new_schema = clean_schema(types[0])
            new_schema["nullable"] = True
            return new_schema

    # 2. Standard cleaning for 'default' and 'title'
    cleaned = {}
    for k, v in schema.items():
        if k in ["default", "title", "anyOf"]:
            continue
        cleaned[k] = clean_schema(v)
    
    return cleaned
# Generate and clean the schema
raw_schema = PaperFilters.model_json_schema()
gemini_safe_schema = clean_schema(raw_schema)
# 3. Use the safe schema in your call
def extract_filters_from_query(user_query):
    try:
        response = model.generate_content(
            user_query,
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": gemini_safe_schema, # Use the cleaned dict here
            }
        )
        
        filter_data = json.loads(response.text)
        return PaperFilters(**filter_data).model_dump()
        
    except Exception as e:
        print(f"Error in Flash-8B Extraction: {e}")
        return {"pub_year": None, "venue": None, "methods": None, "authors": None} 
import fitz  # PyMuPDF

def fix_pdf_structure(input_path):
    """Bozuk PDF yapısını yeniden inşa eder."""
    output_path = f"fixed_{os.path.basename(input_path)}"
    try:
        doc = fitz.open(input_path)
        # Yapıyı temizle ve yeni dosya olarak kaydet
        doc.save(output_path, garbage=4, deflate=True, clean=True)
        doc.close()
        return output_path
    except Exception as e:
        print(f"Fix failed: {e}")
        return None
    
# Streamlit App Başlangıcı
st.set_page_config(layout="wide")
create_tables()
# Sidebar for folder selection
st.sidebar.title("📁 Data Source")
if "data_folder" not in st.session_state:
    st.session_state.data_folder = None
# Get the home directory as a starting point
home_dir = os.path.expanduser("~")

# Create a folder path input
selected_folder = st.sidebar.text_input(
    "Enter folder path:",
    value=home_dir,
    help="Select a local folder containing PDF files"
)

# Validate folder path
if os.path.isdir(selected_folder):
    # List PDF files in the selected folder
    pdf_files = [f for f in os.listdir(selected_folder) if f.endswith('.pdf')]
    
    st.sidebar.success(f"✓ Folder loaded: {len(pdf_files)} PDF(s) found")
    
    if pdf_files:
        st.sidebar.write("**PDFs in folder:**")
        for pdf in pdf_files:
            st.sidebar.text(f"• {pdf}")
    
    # Store the selected folder in session state
    st.session_state.data_folder = selected_folder
else:
    st.sidebar.warning("⚠️ Please enter a valid folder path")
    st.session_state.data_folder = None
st.header("Search Filters")
# Yıl seçimi
manual_year = st.number_input("Publication Year", min_value=1900, max_value=2026, value=None)
# Venue seçimi
manual_venue = st.text_input("Venue (Journal/Conf)")
# Metot seçimi
manual_methods = st.text_input("Specific Methods (comma separated)")
manual_authors = st.text_input("Authors (comma separated)")

# Add a divider
st.sidebar.divider()

# Button to extract and save embeddings
if st.sidebar.button("🔄 Extract & Index PDFs", use_container_width=True):
    if st.session_state.data_folder and os.path.isdir(st.session_state.data_folder):
        
        # Klasördeki PDF listesini al
        pdf_files = [f for f in os.listdir(st.session_state.data_folder) if f.endswith('.pdf')]
        
        if not pdf_files:
            st.sidebar.warning("No PDFs found in the folder.")
        else:
            status_text = st.empty()
            progress_bar = st.progress(0)
            
            # --- ANA DÖNGÜ: Her bir PDF dosyası için ---
            for file_idx, pdf_name in enumerate(pdf_files):
                full_pdf_path = os.path.join(st.session_state.data_folder, pdf_name)
                
                status_text.text(f"🚀 Processing: {pdf_name} ({file_idx+1}/{len(pdf_files)})")
                
                try:
                    # 1. Deneme: Docling
                    try:
                        pages_data = process_pdf_with_docling(full_pdf_path)
                    except Exception:
                        # 2. Deneme: PDF Tamiri + Docling
                        fixed_path = fix_pdf_structure(full_pdf_path)
                        try:
                            pages_data = process_pdf_with_docling(fixed_path)
                        except Exception:
                            # 3. Deneme: NİHAİ ÇÖZÜM - PDF'i Resme Dönüştür (Rasterize)
                            st.warning(f"Structural fix failed for {pdf_name}. Using Image Rasterization fallback...")
                            
                            try:
                                st.warning(f"Using PyMuPDF fallback for {pdf_name}...")
                                doc = fitz.open(full_pdf_path)
                                pages_data = []
                                
                                for i in range(len(doc)):
                                    page = doc.load_page(i)
                                    # Sayfayı resme çevir (Matrix(2,2) = 200 DPI kalite sağlar)
                                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                                    
                                    pages_data.append({
                                        "page_number": i + 1,
                                        "image": img,
                                        "text": page.get_text() # Poppler olmadan metni de alabiliriz!
                                    })
                                doc.close()
                                # Buradan sonra kayıt işlemleri normal devam eder...
                            except Exception as e:
                                st.error(f"Even PyMuPDF fallback failed for {pdf_name}: {e}")
                                                    
                    # 2. Metadata Çıkar (İlk sayfa üzerinden)
                    first_page_img = pages_data[0]["image"]
                    temp_bytes = io.BytesIO()
                    first_page_img.save(temp_bytes, format='PNG')
                    image_base64 = base64.b64encode(temp_bytes.getvalue()).decode()
                    metadata_json = extract_paper_metadata(image_base64, pdf_name)
                    # İlerleme çubuğunu güncelle
                    progress_bar.progress((file_idx + 1) / len(pdf_files))
                    # 3. Sayfaları Veritabanına Kaydet
                    for p_idx, data in enumerate(pages_data):
                        # Görsel işlemleri
                        img_byte_arr = io.BytesIO()
                        data["image"].save(img_byte_arr, format='PNG')
                        img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode()
                        
                        # Embedding ve DB Kayıt
                        embedding = generate_embedding(image=data["image"])
                        
                        # Metadata içinden gelen verileri güvenli hale getirelim
                        # metadata_json'ın bir sözlük olduğunu varsayıyoruz

                        # Veriyi güvenli hale getiren yardımcı fonksiyonlar


                        # Metadata temizleme (Hata önleyici)
                        if isinstance(metadata_json.get("authors"), list):
                            cleaned_authors = []
                            for author in metadata_json["authors"]:
                                if isinstance(author, dict):
                                    # Eğer {'name': 'Sven Axster'} gelirse sadece 'Sven Axster' kısmını al
                                    cleaned_authors.append(author.get("name", str(author)))
                                else:
                                    cleaned_authors.append(str(author))
                            metadata_json["authors"] = cleaned_authors

                        # Aynı işlemi methods için de yapalım (gelecekte dolarsa hata vermemesi için)
                        if isinstance(metadata_json.get("methods"), list):
                            metadata_json["methods"] = [m.get("name", str(m)) if isinstance(m, dict) else str(m) for m in metadata_json["methods"]]
                        insert_page_embedding(
                            document_name=metadata_json.get("title", "Unknown"),
                            authors=metadata_json["authors"], # Artık temizlenmiş string listesi
                            pub_year=metadata_json.get("year"),
                            venue=metadata_json.get("venue", "Unknown"),
                            methods=metadata_json["methods"], # Artık temizlenmiş string listesi
                            page_number=data["page_number"],
                            page_image_base64=img_base64,
                            embedding=embedding,
                            content_text=data["text"]
                        )
                    
                    st.sidebar.success(f"✓ Indexed: {pdf_name}")
                    
                except Exception as e:
                    st.error(f"Error processing {pdf_name}: {e}")
            
            status_text.text("✅ All PDFs have been processed and indexed!")
           
            progress_bar.empty()
            status_text.empty()
            

st.title("RAG Chatbot with Source Images")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "images" in message:
            st.image(message["images"], width=200)

if prompt := st.chat_input("What is up?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing query and searching documents..."):
            # --- LEVEL 0: Intent Extraction ---
            # Sorudan filtreleri çekiyoruz (Örn: "2023 yılındaki makaleler" -> {pub_year: 2023})
           # 1. Get AI's best guess
            extracted_filters = extract_filters_from_query(prompt)

            # 2. Apply Manual Overrides
            # Note: Pydantic already ensured pub_year is an int or None
            if manual_year: 
                extracted_filters["pub_year"] = int(manual_year)
                
            if manual_venue: 
                extracted_filters["venue"] = manual_venue
                
            if manual_methods: 
                # Overwrite with manual list
                extracted_filters["methods"] = [m.strip() for m in manual_methods.split(",")]
            if manual_authors:
                extracted_filters["authors"] = [a.strip() for a in manual_authors.split(",")]

            # 3. No need for the "for key in authors/methods" loop anymore!
            # The Pydantic validator handled that inside extract_filters_from_query.

            # 4. Display for transparency
            if any(v is not None for v in extracted_filters.values()):
                st.caption(f"Applied Filters: `{extracted_filters}`")
                        
            # --- LEVEL 1, 2 & 3: Waterfall Search ---
            try:
                similar_pages = asyncio.run(execute_waterfall_search(
                    user_query=prompt, 
                    filters=extracted_filters, 
                    top_k=5
                ))
            except Exception as e:
                st.error(f"Search failed: {e}")
                similar_pages = []

            if similar_pages:
                # 1. Base64 resimleri çek ve PIL objelerine dönüştür
                source_images_base64 = [page["image_base64"] for page in similar_pages]
                source_images = [
                    Image.open(io.BytesIO(base64.b64decode(img))) 
                    for img in source_images_base64
                ]

                # 2. Yanıtı Oluştur
                # NOT: execute_waterfall_search zaten Level 3 (VLM) cevabını 'vlm_extraction' olarak döndürüyor.
                # Tekrar generate_response çağırmana gerek yok, bu işlemi hızlandırır.
                combined_response = f"### 🧠 Analysis based on {len(similar_pages)} relevant pages:\n\n"
                
                for idx, page in enumerate(similar_pages, 1):
                    # Sözlük anahtarlarını (key) kullanıyoruz: page['document'], page['page'], page['vlm_extraction']
                    combined_response += f"**📄 {page['document']} (Page {page['page']}):**\n"
                    combined_response += f"{page['vlm_extraction']}\n\n"
                    combined_response += "---\n"

                # 3. Arayüzde Göster
                st.markdown(combined_response)
                
                # Görselleri yan yana göster
                st.image(
                    source_images, 
                    width=300, 
                    caption=[f"{p['document']} - p.{p['page']}" for p in similar_pages]
                )
                
                # Session state'e kaydet
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": combined_response, 
                    "images": source_images
                })
            else:
                st.warning("No relevant information found in the documents.")

