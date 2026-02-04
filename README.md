# Multi-Modal RAG

A Streamlit-based application for multi-modal retrieval-augmented generation (RAG) that processes research papers (PDFs), extracts metadata, generates embeddings, and enables intelligent querying using generative AI models.

## Features

- **PDF Processing**: Upload and process PDF documents using Docling and PyMuPDF for text and image extraction.
- **Metadata Extraction**: Automatically extract publication year, venue, methods, and authors from research papers using Google Gemini AI.
- **Embedding Generation**: Generate vector embeddings for document pages using advanced transformer models.
- **Database Integration**: Store embeddings and metadata in a PostgreSQL database for efficient retrieval.
- **Query Answering**: Perform similarity searches and generate responses using retrieval-augmented generation.
- **Multi-Modal Support**: Handle both text and image content from documents.
- **Streamlit Interface**: User-friendly web interface for uploading documents and querying the system.

## Installation

### Prerequisites

- Python 3.12 or higher
- PostgreSQL database
- Google API Key for Gemini AI
- AWS S3 credentials (if using S3 for storage)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd multi-modal-rag
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   Create a `.env` file in the root directory with the following variables:
   ```
   GOOGLE_API_KEY=your_google_api_key
   DATABASE_URL=your_postgresql_connection_string
   AWS_ACCESS_KEY_ID=your_aws_access_key
   AWS_SECRET_ACCESS_KEY=your_aws_secret_key
   S3_BUCKET_NAME=your_s3_bucket_name
   ```

4. Initialize the database:
   ```bash
   python -c "from db import create_tables; create_tables()"
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. Open your browser and navigate to the provided URL (usually `http://localhost:8501`).

3. Upload PDF documents through the interface.

4. Query the system with natural language questions about the uploaded documents.

## Project Structure

- `app.py`: Main Streamlit application
- `model.py`: Embedding generation and response generation logic
- `file_processing.py`: PDF processing and metadata extraction
- `db.py`: Database operations and similarity search
- `connects3.py`: AWS S3 integration
- `updatetable.py`: Database table update utilities
- `chatgptpromptcheck.py`: Prompt validation utilities

## Dependencies

- bitsandbytes: For efficient model loading
- docling: Document processing
- google-generativeai: Gemini AI integration
- pdf2image: PDF to image conversion
- pillow: Image processing
- psycopg2: PostgreSQL database adapter
- pydantic: Data validation
- pymupdf: PDF manipulation
- qwen-vl-utils: Multi-modal utilities
- streamlit: Web interface
- transformers: Hugging Face models

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.