# AI-PDF-Summarizer

A Streamlit application for asking questions about uploaded PDF documents using retrieval-augmented generation (RAG).

The application extracts text from PDFs, splits it into chunks, creates vector embeddings, retrieves relevant passages with FAISS, and sends the retrieved context to a Google Gemini model to generate an answer.

## How it works

```mermaid
flowchart TD
    A[Upload PDF documents] --> B[Extract text with PyPDF2]
    B --> C[Split text into chunks]
    C --> D[Create Google Generative AI embeddings]
    D --> E[Build FAISS vector index]
    E --> F[Enter a question]
    F --> G[Retrieve similar chunks]
    G --> H[Gemini question-answering chain]
    H --> I[Display answer in Streamlit]
```

## Features

- **Multiple PDF upload:** Upload more than one PDF in a single processing session.
- **Text extraction:** Extracts page text from uploaded PDF files.
- **Text chunking:** Uses LangChain's recursive character text splitter to prepare content for retrieval.
- **Vector search:** Generates embeddings and stores them in a local FAISS index.
- **Context-based Q&A:** Retrieves relevant document chunks and uses a Gemini model to answer questions.
- **Simple interface:** Provides a Streamlit interface for document upload, processing and questions.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| User interface | Streamlit |
| PDF extraction | PyPDF2 |
| LLM integration | Google Generative AI |
| Orchestration | LangChain |
| Embeddings | Google Generative AI embeddings |
| Vector store | FAISS |
| Configuration | python-dotenv |

## Project structure

```text
AI-PDF-Summarizer/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Saad1210/AI-PDF-Summarizer.git
cd AI-PDF-Summarizer
```

### 2. Create and activate a virtual environment

Python 3.10 was used in the original project.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure your API key

Create a local `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key
```

Obtain an API key through Google AI Studio. Keep the key private and never commit your `.env` file.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## Implementation notes and limitations

- The current implementation uses the model identifiers `gemini-pro` and `models/embedding-001`. These are legacy identifiers; availability and compatibility with current Google AI APIs must be checked before running the application.
- The application uses LangChain's question-answering chain API, which may require migration when using newer LangChain releases.
- The FAISS index is saved locally in `faiss_index/`. The current implementation does not provide persistent multi-user document storage or user-specific index management.
- PDF extraction depends on selectable text. Scanned PDFs may require an OCR pipeline, which is not currently implemented.
- Answers are generated from retrieved document passages and should be checked against the original source.
- Dependency versions are not pinned in the current requirements file, so a reproducible environment has not yet been established.

## Potential improvements

- Migrate to currently supported Gemini models and embedding APIs.
- Pin and test compatible dependency versions.
- Add source-page references to answers.
- Add OCR support for scanned PDFs.
- Add document-level index management and session isolation.
- Add automated tests and deployment instructions.

## License

No license has been specified yet. All rights remain with the respective rights holders until a license is added.
