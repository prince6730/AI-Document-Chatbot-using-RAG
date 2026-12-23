# AI Document Chatbot using RAG

Upload PDF documents, ask questions in plain English and get answers with file and page citations.

**Live demo:** <your Streamlit link> https://ai-document-chatbot-using-rag.streamlit.app/

## Features
- Upload multiple PDFs
- Answers based on the uploaded documents
- Source file and page shown for retrieved text
- Separate document collection for each session
- Follow-up questions using recent chat history

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[PDF upload] --> B[PyPDFLoader]
        B --> C[Text splitter<br>1000 chars, 200 overlap]
        C --> D[MiniLM embeddings]
        D --> E[(ChromaDB)]
    end

    subgraph Answering
        F[User question + previous question] --> G[Similarity search<br>top 4 chunks]
        E --> G
        G --> H[Prompt: context + history + question]
        H --> I[Groq LLM<br>gpt-oss-120b]
        I --> J[Answer with sources]
    end
```

## Tech Stack
Python, Streamlit, LangChain, Hugging Face (all-MiniLM-L6-v2), ChromaDB, Groq

## Project Structure
```
├── app.py                 # Streamlit UI
├── requirements.txt
└── src/
    ├── pdf_processor.py   # Load and split PDFs
    ├── embeddings.py      # Embedding model
    ├── vector_store.py    # Store and search vectors
    └── rag_pipeline.py    # Retrieval and answer generation
```

## Run Locally
```bash
git clone https://github.com/prince6730/ai-document-chatbot-using-rag
cd ai-document-chatbot-using-rag
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Create a `.env` file containing `GROQ_API_KEY=your_key`.

## Limitations
- Scanned PDFs are not supported (no OCR)
- Uploaded files and vectors are not automatically deleted



