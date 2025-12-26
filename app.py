
from dotenv import load_dotenv
load_dotenv()           
import streamlit as st
from model import generate_embedding, generate_response
from db import fetch_similar_pages,create_tables
from PIL import Image
import io
import base64
import os

st.set_page_config(layout="wide")
create_tables()
# Sidebar for folder selection
st.sidebar.title("📁 Data Source")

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

# Add a divider
st.sidebar.divider()

# Button to extract and save embeddings
if st.sidebar.button("🔄 Extract & Index PDFs", use_container_width=True):
    if st.session_state.data_folder and os.path.isdir(st.session_state.data_folder):
        st.sidebar.info("Processing PDFs and extracting embeddings...")
        
        try:
            from file_processing import load_page_images
            from model import generate_embedding
            from db import insert_page_embedding
            
            # Load page images from the selected folder
            page_images = load_page_images(st.session_state.data_folder)
            
            # Create progress bar
            progress_bar = st.sidebar.progress(0)
            status_text = st.sidebar.empty()
            
            total_pages = len(page_images)
            
            # Process each page
            for idx, page_data in enumerate(page_images):
                # Generate embedding for the page image
                embedding = generate_embedding(image=page_data["page_image"])
                
                # Convert image to base64
                import base64
                import io
                from PIL import Image as PILImage
                
                img_byte_arr = io.BytesIO()
                page_data["page_image"].save(img_byte_arr, format='PNG')
                img_byte_arr.seek(0)
                img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode()
                
                # Insert into database
                insert_page_embedding(
                    document_name=page_data["document_name"],
                    page_number=page_data["page_number"],
                    page_image_base64=img_base64,
                    embedding=embedding.tolist()
                )
                
                # Update progress
                progress = (idx + 1) / total_pages
                progress_bar.progress(progress)
                status_text.text(f"Processing: {idx + 1}/{total_pages} pages")
            
            st.sidebar.success(f"✓ Successfully indexed {total_pages} pages!")
            progress_bar.empty()
            status_text.empty()
        except Exception as e:
            st.sidebar.error(f"Error processing PDFs: {str(e)}")
    else:
        st.sidebar.error("Please select a valid folder first")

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
        with st.spinner("Thinking..."):
            # Generate a query embedding for the user's question
            query_embedding = generate_embedding(prompt)
            
            # Fetch similar pages from the database
            similar_pages = fetch_similar_pages(query_embedding)
            
            # Get the base64 encoded images from the database results
            source_images_base64 = [page[2] for page in similar_pages]
            
            # Decode the base64 strings into PIL Images
            source_images = [Image.open(io.BytesIO(base64.b64decode(img))) for img in source_images_base64]

            # Generate a response from the VLM for each image and combine interpretations
            image_responses = []
            
            for idx, image in enumerate(source_images_base64):
                # Generate response for each image individually
                single_image_response = generate_response(prompt, image)
                image_responses.append(single_image_response)
            
        # Combine all interpretations
        combined_response = f"Based on {len(source_images_base64)} relevant pages:\n\n"
        for idx, (img_resp, page) in enumerate(zip(image_responses, similar_pages), 1):
            combined_response += f"**Page {page[1]} from '{page[0]}':**\n{img_resp}\n\n"
        
        st.markdown(combined_response)
        st.image(source_images, width=200, caption=[f"Source: {page[0]} p.{page[1]}" for page in similar_pages])
            
    st.session_state.messages.append({"role": "assistant", "content": combined_response, "images": source_images})


