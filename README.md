# Context Engineering Demo

This repository is a small Python demo that combines several context-engineering ideas into a single interactive retrieval-augmented chat loop:

- **RAPTOR-style hierarchical retrieval** for chunk clustering and summary generation
- **ColBERT-style late interaction reranking** using token-level similarity
- **Context memory** with working and episodic layers
- **TOON formatting** to compress retrieved context before sending it to the LLM
- **Azure OpenAI** for generation and summarization

The project is designed as a lightweight prototype for experimenting with retrieval, reranking, memory, and prompt assembly in one place.

## What the demo does

At startup, the app:

1. Builds a small in-memory document collection from hardcoded sample passages.
2. Embeds those passages using `sentence-transformers`.
3. Clusters them with KMeans to create a simple RAPTOR-like summary layer.
4. Starts an interactive CLI chat loop.

For each user query, the app:

1. Collects candidate context from both RAPTOR leaves and generated summaries.
2. Reranks the candidates using a ColBERT-inspired MaxSim approach.
3. Formats the top results into a compact TOON-style payload.
4. Assembles the final prompt with:
   - a system instruction,
   - retrieved context,
   - episodic memory summary,
   - and the latest user query.
5. Sends the prompt to Azure OpenAI.
6. Stores the conversation turn in memory and periodically compresses older turns into episodic memory.

## Project structure

```text
demo/
├── main.py
├── config.py
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── colbert.py
│   ├── memory.py
│   └── raptor.py
└── utils/
    ├── __init__.py
    ├── formatters.py
    └── llm.py
```

## File-by-file overview

### `main.py`

Application entrypoint.

- Initializes:
  - `RAPTOREngine`
  - `ColBERTReranker`
  - `ContextMemory`
- Defines a built-in demo corpus with topics like RAG, RAPTOR, ColBERT, TOON, LangGraph, ASR, vector databases, and Indian Railways.
- Builds the RAPTOR tree.
- Runs an infinite CLI loop until the user enters `exit` or `quit`.

### `config.py`

Holds configuration values for:

- Azure OpenAI endpoint
- deployment name
- API version
- embedding model
- token budgets
- retrieval settings such as rerank top-k

> Note: this file currently contains a hardcoded API key in the source code. That value is private and is intentionally **not reproduced in this README**. For real use, move secrets to environment variables or a `.env` file.

### `core/raptor.py`

Implements a simplified RAPTOR-like retrieval engine.

- Embeds all input chunks
- Stores them as leaf nodes
- Uses `KMeans` to cluster the leaf embeddings
- Summarizes each cluster with Azure OpenAI
- Stores cluster summaries and their embeddings

The internal tree structure is:

```python
{
    "leaves": [(chunk_text, embedding), ...],
    "summaries": [{"text": summary, "emb": embedding}, ...],
    "root": ""
}
```

### `core/colbert.py`

Implements a simplified ColBERT-style reranker.

- Splits the query and each document into tokens
- Embeds each token independently
- Computes a token-token similarity matrix using dot products
- Uses MaxSim: for each query token, find the best matching document token
- Sums those maximum similarities into a final score
- Returns the top `k` candidates

This is a conceptual implementation rather than a production ColBERT pipeline.

### `core/memory.py`

Implements a basic multi-layer memory concept.

- `working`: recent verbatim turns
- `episodic`: compressed summary of older turns
- `semantic`: placeholder dictionary for extracted facts

When the working window exceeds its limit, the oldest turn is summarized asynchronously and merged into episodic memory.

### `utils/llm.py`

LLM and embedding utilities.

- Creates synchronous and asynchronous Azure OpenAI clients
- Loads the sentence-transformer embedding model
- Exposes:
  - `embed(texts)`
  - `call_llm_async(...)`

### `utils/formatters.py`

Formatting and prompt-construction helpers.

- `toon_format(chunks)` converts retrieved chunks into a compact row-based representation
- `budget_enforcer(payload, component_name)` truncates content using per-component budgets
- `assemble_final_prompt(...)` builds the final prompt with XML-like sections

## Retrieval and prompting flow

The runtime flow is roughly:

```text
User Query
   ↓
RAPTOR leaves + RAPTOR summaries
   ↓
ColBERT-style reranking
   ↓
Top chunks
   ↓
TOON formatting
   ↓
Prompt assembly with episodic memory
   ↓
Azure OpenAI response
   ↓
Memory update
```

## Requirements

- Python 3.10+
- Access to Azure OpenAI
- Internet access for model/API usage

Python dependencies from `requirements.txt`:

- `openai>=1.0.0`
- `python-dotenv`
- `sentence-transformers`
- `numpy`
- `scikit-learn`
- `pandas`
- `asyncio`

## Installation

Create and activate a virtual environment, then install dependencies:

### Windows (cmd)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

The current project reads settings from `config.py`.

Important values used by the code include:

- `AZURE_OPENAI_ENDPOINT`
- `DEPLOYMENT_NAME`
- `API_VERSION`
- `API_KEY`
- `EMBED_MODEL`
- `TOKEN_BUDGET`
- `COLBERT_TOPK`
- `BUDGET`

### Recommended secret handling

Do **not** commit real secrets to source control. A safer pattern is:

1. Store the API key in a `.env` file or system environment variable.
2. Read it with `os.getenv(...)`.
3. Keep `.env` in `.gitignore`.

Example `.env` layout:

```env
AZURE_OPENAI_ENDPOINT=<your-endpoint>
DEPLOYMENT_NAME=<your-deployment>
API_VERSION=<your-api-version>
API_KEY=<your-api-key>
```

## Running the demo

```bat
python main.py
```

You should see:

```text
[System] Building RAPTOR tree...
```

Then enter questions in the terminal. Type `exit` or `quit` to stop.

## Example interaction

```text
User: What is RAPTOR?
AI: RAPTOR is a hierarchical retrieval approach that clusters document chunks and summarizes them so retrieval can happen at multiple levels of abstraction.
```

## Design notes

This project is intentionally small and educational. A few practical observations:

- The corpus is hardcoded in `main.py`, so there is no external indexing pipeline yet.
- RAPTOR is simplified to one clustering/summarization layer.
- ColBERT is approximated using whitespace tokenization and sentence-transformer embeddings.
- `budget_enforcer` exists but is not currently applied inside the main request flow.
- `semantic` memory is defined but not yet populated.
- `TOKEN_BUDGET` exists in config but is not fully enforced end-to-end.

## Potential improvements

- Move all secrets and deployment settings to environment variables
- Load documents from files or a dataset instead of hardcoding them
- Persist embeddings and tree state to disk
- Add semantic memory extraction
- Apply budget enforcement before every LLM call
- Add tests for reranking, formatting, and prompt assembly
- Add logging and error handling around API calls

## Ignored files

The `.gitignore` already excludes common Python artifacts and secret-friendly entries such as:

- `__pycache__/`
- virtual environments like `.venv/`
- `.env`
- build outputs
- IDE files

## Summary

This demo shows how to combine:

- hierarchical retrieval,
- reranking,
- memory compression,
- compact context formatting,
- and LLM prompting

into a single Python CLI prototype for context engineering experiments.