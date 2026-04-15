# RAG CHATBOT TECHNICAL TEST 
A Retrieval-Augmented Generation (RAG) chatbot that answers user questions based on a Japanese Textbook PDF.

The system processes a Japanese PDF, chunks the text, generates embeddings, stores them in a local FAISS index,
retrieves relevant evidence with a hybrid retriever, and uses an LLM to produce answers with citations.

## Implemented Main Functions

- PDF text extraction and normalization
- Rule-based chunking for Japanese document pages
- Embedding generation with a multilingual sentence-transformer
- Local vector database using FAISS
- Hybrid retrieval:
  - dense retrieval (FAISS + embeddings)
  - sparse BM25-like lexical retrieval
  - reciprocal-rank fusion (RRF)
  - optional reranking
  - context filtering / deduplication
- Conversation memory for short multi-turn chat
- End-to-end evaluation with retrieval and generation metrics
- Answer citations using chunk/page references

## Project Structure

```text
.
├── data/
│   └── whitepaper.pdf              # The textbook PDF
│   └── nijiriyou.pdf               # The fair-use reference PDF
├── artifact/
│   ├── extracted_pages.json        # Extracted raw and normalized PDF page
│   ├── chunks.json                 # Rule-based chunks
│   ├── embeddings.npy              # Chunk embeddings
│   ├── faiss.index                 # FAISS index file
│   ├── chunk_metadata.json         # Metadata for each chunk (page number, text, etc.)
│   ├── test_cases.json             # Test cases for evaluation (question, expected answer, relevant pages)
│   ├── evaluation_results.json     # Evaluation results for each test case
│   └── evaluation_summary.json     # Summary of evaluation metrics (retrieval and generation)
├── src/
│   ├── chunker.py                  # The chunking logic 
│   ├── embedder.py                 # The embedding generation logic
│   ├── evaluator.py                # The evaluation logic for retrieval and generation
│   ├── generator.py                # The LLM generation logic (prompt construction and API calls)
│   ├── memory.py                   # Conversation memory management for multi-turn chat
│   ├── prompts.py                  # Prompt construction for grounded generation
│   └── retriever.py                # The hybrid retrieval logic (dense + sparse + rerank)
├── ingest.py                       # Script to extract PDF and normalize text
├── chunk.py                        # Script to chunk the extracted text and build the FAISS index
├── build_index.py                  # Script to generate embeddings and build the FAISS index
├── chat.py                         # Script to run the interactive CLI chatbot
├── evaluate.py                     # Script to run end-to-end evaluation on test cases
├── chat.py                         # Script to run the interactive CLI chatbot
├── test_retrieval.py               # Script to test the retrieval component separately
├── README.md
└── requirements.txt
```

## Models and Tools

- **Embedding model**: `intfloat/multilingual-e5-base`
- **LLM**: `llama3.1` via Ollama
- **Vector DB**: FAISS
- **Optional Reranker**: `BAAI/bge-reranker-v2-m3`

## Environment Setup

This project requires Python 3.8+ and the following libraries:

```bash
pip install -r requirements.txt
```

`sentence-transformers` already includes `CrossEncoder` and `SentenceTransformer`.

## Setting up Ollama

Install Ollama, then pull the model:

```bash
ollama pull llama3.1
```

Make sure the Ollama server is running locally.

## Running the Project

### Using the Makefile

A Makefile is provided for convenience. You can run the full pipeline with:

Preparing the data and building the index:
```bash
make prepare
```
Running the interactive chatbot:
```bash
make chat
```
Running the evaluation:
```bash
make evaluate
```
Testing the retrieval component separately:
```bash
make test_retrieval
```

### Running Scripts Manually

Run these scripts in order:

```bash
python ingest.py
python chunk.py
python build_index.py
```

What each step does:

1. `ingest.py`
   - reads the PDF
   - extracts raw page text
   - normalizes formatting
   - saves `artifact/extracted_pages.json`

2. `chunk.py`
   - splits normalized page text into chunks
   - saves `artifact/chunks.json`

3. `build_index.py`
   - embeds all chunks
   - builds the FAISS index
   - saves:
     - `artifact/embeddings.npy`
     - `artifact/faiss.index`
     - `artifact/chunk_metadata.json`