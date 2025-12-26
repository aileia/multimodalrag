import os
from PIL import Image      

#we are creating pipeline 
from docling.datamodel.pipeline_options  import PdfPipelineOptions #document parser
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
pipeline_options = PdfPipelineOptions()
pipeline_options.images_scale = 2.0
pipeline_options.generate_page_images = True
pipeline_options.generate_picture_images = False
pipeline_options.do_table_structure = False 
pipeline_options.do_ocr = False

doc_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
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