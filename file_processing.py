import os
from PIL import Image      
from model import generate_response
#we are creating pipeline 
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption

def get_docling_converter():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_page_images = True
    pipeline_options.do_ocr = True # Metin katmanı yoksa OCR devreye girer
    
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
doc_converter = get_docling_converter()
def process_pdf_with_docling(pdf_path):
    converter = get_docling_converter()
    result = converter.convert(pdf_path)
    doc = result.document
    
    processed_pages = []
    
    for page_no, page in doc.pages.items():
        # Markdown formatında metni al
        text = doc.export_to_markdown(page_no=page_no)
        
        # Sayfa resmini al
        pil_img = page.image.pil_image if page.image else None
        
        processed_pages.append({
            "page_number": page_no,
            "text": text,
            "image": pil_img
        })
        
    return processed_pages
def load_page_images(data_folder):
    # Ensure folder path ends with separator
    if not data_folder.endswith(os.sep):
        data_folder = data_folder + os.sep
    
    # Get only PDF files
    pdf_files = [f for f in os.listdir(data_folder) if f.endswith('.pdf')]
    input_doc_paths = [data_folder + pdf_file_name for pdf_file_name in pdf_files]
    page_images=[]
    for input_doc_path in input_doc_paths:           
        conv_res = doc_converter.convert(input_doc_path)
        for page_no, page in conv_res.document.pages.items():
            page_dict = {}
            page_no = page.page_no
            page_dict["page_number"] = page.page_no
            page_dict["page_image"] = page.image.pil_image
            page_dict["document_name"] = conv_res.input.file.stem
            page_images.append(page_dict)
    return page_images      

def load_page_images_test(data_folder):
    input_doc_paths = [data_folder + pdf_file_name for pdf_file_name in os.listdir(data_folder)]
    file_path = input_doc_paths[0]  
    conv_res = doc_converter.convert(file_path)
    page_images=[]
    for page_no, page in conv_res.document.pages.items():
        page_dict = {}
        page_no = page.page_no
        page_dict["page_number"] = page.page_no
        page_dict["page_image"] = page.image.pil_image
        page_dict["document_name"] = conv_res.input.file.stem
        page_images.append(page_dict)
    return page_images

import re
import json

def clean_and_parse_json(raw_response):
    # 1. Use Regex to find the JSON block
    match = re.search(r'(\{.*\}|\[.*\])', raw_response, re.DOTALL)
    if not match:
        print("No JSON block found in response")
        return None
        
    json_str = match.group(0)

    # 2. Basic Cleaning: Remove markdown code blocks
    json_str = json_str.replace("```json", "").replace("```", "").strip()

    # --- YENİ EKLEME: Unicode & Karakter Zırhlama ---
    # Qwen'in hatalı ürettiği \u{S} veya \u{Ş} gibi yapıları temizler.
    # Bu regex \u{X} kalıbını bulur ve sadece X kısmını bırakır.
    json_str = re.sub(r'\\u\{([^{}]+)\}', r'\1', json_str)
    
    # Bazen model "Ş" harfini direkt kaçışsız basar, json.loads bunu sevmezse 
    # latin-1 veya ascii yerine utf-8 zorlaması yapmadan önce metni temiz tutuyoruz.
    # -----------------------------------------------

    # 3. Handle problematic characters
    # Literal newlines JSON'u bozar, bunları boşlukla değiştiriyoruz.
    json_str = json_str.replace('\n', ' ').replace('\r', '')

    try:
        # JSON'u parse etmeyi dene
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON. Error: {e}")
        print(f"Raw String attempted: {json_str}")
        return None

def extract_paper_metadata(image_base64, pdf_name):
    prompt = """Extract metadata. Return ONLY JSON:
        {
        "title": "exact title",
        "authors": ["Name 1", "Name 2"],
        "year": 2003,
        "venue": "journal name",
        "methods": [like markov chains, inventory model, dynamic programming, etc]
        }"""

    
    raw_response = generate_response(prompt, image_base64)
    
    try:
        # 1. Önce senin temizleme fonksiyonunu çağırıyoruz
        # Bu fonksiyon zaten json.loads yapıp dict döndürüyor
        metadata_json = clean_and_parse_json(raw_response)

        # 2. Eğer metadata_json bir sözlükse, içindeki verileri kontrol et
        if isinstance(metadata_json, dict) and metadata_json.get("title"):
            # Her şey yolunda, VLM başarılı bir JSON üretti
            return metadata_json
        
        # 3. Fallback (Yedek Plan): JSON bozuksa veya title yoksa
        print(f"⚠️ JSON extraction failed for {pdf_name}, using fallback.")
        return {
            "title": pdf_name,  # "Unknown Title" yerine gerçek dosya adı
            "authors": [],
            "year": None,
            "venue": "Unknown",
            "methods": []
        }

    except Exception as e:
        # Beklenmedik bir hata oluşursa ana döngü kırılmasın
        print(f"🚨 Critical error in metadata extraction: {e}")
        return {
            "title": f"Error_{pdf_name}",
            "authors": [],
            "year": None,
            "venue": "Unknown",
            "methods": []
        }