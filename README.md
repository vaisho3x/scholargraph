# ScholarGraph
**A source-grounded research workspace using RAG, LangChain and LangGraph.**

Upload academic papers, ask questions, compare methods, identify documented research gaps, inspect supporting passages and export a Markdown report. This is a portfolio MVP designed for zero paid API credits.

## Quick start (Windows PowerShell)
Install Python 3.11 or 3.12 first. From this folder:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. No API key needed for extractive mode.

On macOS/Linux, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`.

## Optional local generative RAG
Install Ollama from https://ollama.com and start the local service. Download models once (internet and disk space required):
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```
Select **Ollama · generative RAG** in the workspace. The backend uses LangChain's ChatOllama structured output and OllamaEmbeddings via localhost only. Defaults can be overridden using SCHOLAR_CHAT_MODEL and SCHOLAR_EMBED_MODEL. If either model fails, a visible fallback is used. Model performance depends on RAM/CPU/GPU.

## Free portfolio deployment on Netlify
For manual drag-and-drop, upload the **web folder itself** (its index.html must be at the root of the deployed folder). For Git-based deployment, the included netlify.toml sets web as the publish directory; no build command or dist folder is required. This deploys the static, browser-only demo. It supports sample documents, TXT/MD uploads, lexical searching, comparison/gap modes, evidence details and export. It explicitly labels itself Browser demo; it does NOT run the Python AI backend or parse PDFs. For the complete experience, run the local server as above. A separately hosted FastAPI backend and production security controls would be needed to offer the full AI pipeline publicly.

## Architecture
```mermaid
flowchart TD
    A[PDF or text documents] --> B[LangChain document splitting]
    Q[Research question] --> P[Plan]
    B --> P
    P --> R[Retrieve: TF-IDF + term overlap]
    R --> C[Assess coverage]
    C -->|Refine once| F[Expand query]
    F --> R
    C -->|Proceed| S[Synthesize excerpts or local LLM]
    S --> V[Validate source ID and exact quote]
    V --> O[Cited findings and trace]
```

- **LangChain:** Document objects, recursive splitting, optional Ollama embeddings and structured chat output.
- **RAG:** sparse vector retrieval with term-overlap reranking, optional dense cosine scoring; selected evidence is passed to the synthesis stage.
- **LangGraph:** typed state, explicit nodes, conditional edges and a bounded refinement loop.
- **FastAPI:** ingestion, research and health endpoints. No database; uploaded text is held in browser session memory and request memory. No application-level photo/document storage or analytics. Framework upload handling may use temporary files; host logs and local model behavior depend on deployment.
- **Frontend:** responsive vanilla HTML/CSS/JS, citation inspector, source selection, report export and process trace.

## Testing
```bash
python -m unittest discover -s tests -v
```
The evaluation tests cover source-reference integrity, insufficient-evidence abstention, comparative retrieval and API ingestion. They are functional checks, not a benchmark of factual accuracy or hallucinations. Add a labeled research question set and measure retrieval Recall@k, MRR and human-reviewed citation entailment before making quality claims.

## Scope and limitations
The bundled three papers are original **synthetic illustrations**, not scholarly publications. Replace them with your own legally accessible PDFs. There is no live arXiv/Semantic Scholar discovery yet. The default mode extracts passages rather than generating original prose. Research-gap and comparison modes use query facets and source diversity, not an exhaustive systematic review. Model quote matching validates exact provenance, not whether a paraphrase is fully supported. Numerical relevance is a ranking score, not calibrated confidence. PDF OCR, tables, charts and complex layouts are not supported. The demo supports English text most effectively. It binds to localhost by default and is not hardened for untrusted public traffic.

## Portfolio description
ScholarGraph — built a source-grounded research assistant with LangChain document processing, hybrid retrieval, and a LangGraph workflow with conditional query refinement and citation validation. FastAPI serves a responsive evidence workspace with optional local Ollama generation and a static Netlify demo.
