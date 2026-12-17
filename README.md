# Hybrid RAG

Hybrid RAG is a document question-answering project. It indexes PDFs, text files, and pasted text, then combines BM25 keyword search with Qdrant vector search. Answers include numbered citations, source excerpts, and a model-reported confidence score. Use the Next.js workspace to upload sources, ask questions and review citations. The original Streamlit dashboard remains available alongside it.

## How it works

1. **Load and normalize.** `pypdf` extracts text page by page, and the text loader splits UTF-8 `.txt` files into blocks. The loader records the source, page or block number, and any detected section heading.
2. **Chunk and index.** The pipeline combines recursive character chunks (1,000 characters with 200 characters of overlap) with Markdown header chunks (`#` and `##`). When the Qdrant collection already exists, ingestion skips chunks with cosine similarity above `0.95` against the closest stored chunk. New chunks receive deterministic IDs and are indexed in Qdrant and a local BM25 pickle. Gemini `gemini-embedding-2-preview` supplies the embeddings.
3. **Retrieve and rerank.** BM25 returns up to 20 positive-scoring keyword matches and Qdrant returns up to five vector matches. Reciprocal Rank Fusion (`k=60`) merges the rankings by chunk ID and keeps up to six candidates. Groq `openai/gpt-oss-120b` scores each candidate for relevance and keeps up to three.
4. **Generate and cite.** The same Groq model generates a structured answer from the numbered passages. The application resolves cited passage numbers to excerpts and source metadata. For scores below `0.5`, the response includes relevant fragments and missing information. The Streamlit dashboard’s confidence breakdown uses heuristics derived from the response. The evaluation tools score quality separately.

## Prerequisites

- Docker with the Compose plugin for the containerized stack. For a local Python run, install `uv` and have access to a running Qdrant instance. The project declares Python 3.11 or newer, `.python-version` selects 3.14 for local development, and the Docker image uses 3.11.
- For local frontend development, use Node.js 22 and npm. Docker Compose includes Node.js in the frontend image.
- A Google Gemini API key for embeddings and a Groq API key for reranking, answer generation, and evaluation. The models are hard-coded in the source, so the keys need access to those model IDs.
- Network access to the providers. Embedding calls send document chunks and questions to Google. Reranking and generation send questions and retrieved passages to Groq. Optional LangSmith tracing can also capture questions, excerpts, and answers.

## Configuration

Create a `.env` file in the project root using these placeholders. Start each shell block from the repository root. Keep provider credentials out of the frontend directory.

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini authentication. The code accepts `GEMINI_API_KEY` as a fallback. |
| `GROQ_API_KEY` | Groq authentication for answers, reranking, and DeepEval judges. |
| `QDRANT_URL` | Defaults to `http://localhost:6333`. Compose supplies `http://qdrant:6333` to the app services. |
| `BM25_INDEX_PATH` | Defaults to `bm25_index.pkl` in the working directory. Compose uses `/app/data/bm25_index.pkl` on a shared volume. |
| `LANGSMITH_TRACING` | Optional. Set to `true` to enable tracing. |
| `LANGSMITH_API_KEY` | Required when sending traces or evaluation feedback to LangSmith. |
| `LANGSMITH_PROJECT` | Optional project name for traces. The online evaluation worker uses a project ID configured in its source. |

Next.js proxies requests from `/api` to FastAPI. Its server-only `API_BASE_URL` defaults to `http://127.0.0.1:8000`. Compose sets `http://api:8000`. For a different local backend, set this variable in `frontend/.env.local`.

Ingestion and retrieval both use the `hybrid_rag` Qdrant collection.

## Run with Docker Compose

```sh
docker compose up --build -d
docker compose logs -f seed
docker compose ps -a
```

The one-shot `seed` service waits for Qdrant and indexes the bundled [sample PDF](backend/sample_docs/six_Projects-1-5.pdf). FastAPI starts after the seed job completes successfully. A seed container that shows `Exited (0)` is expected. Press `Ctrl+C` to leave the log view while the stack continues running.

| Service | Address |
| --- | --- |
| Next.js workspace | [http://localhost:3000](http://localhost:3000) |
| Streamlit dashboard | [http://localhost:8501](http://localhost:8501) |
| Interactive API reference | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Qdrant dashboard | [http://localhost:6333/dashboard](http://localhost:6333/dashboard) |
| Qdrant gRPC | `localhost:6334` |

Try asking **Which two projects does the guide recommend building if there is time for only two?** in either interface. In Next.js, choose **Add source** to upload a PDF, a TXT file or pasted text. **Knowledge base** lists sources from BM25. Click a citation to open its excerpt. The current tab keeps up to 30 answers in memory until reload. Questions are independent.

Streamlit uses the backend Python environment and calls the retriever directly. Compose mounts `frontend/streamlit` read-only in the Streamlit service.

Stop the stack with `docker compose down`. The `qdrant_data` and `bm25_data` volumes retain the indexes across container recreation. Uploaded originals are saved in `uploads/` inside the API container and can be lost when that container is removed. Citations still carry indexed excerpts and source metadata. Opening the original file from the dashboard depends on whether the dashboard process and browser can access its path.

## Run locally

Leave `QDRANT_URL` and `BM25_INDEX_PATH` unset for local defaults. Run the following in separate terminals, each starting in the repository root.

### FastAPI

```sh
docker compose up -d qdrant
cd backend
uv sync --locked
uv run python seed.py
uv run uvicorn main:app --reload --port 8000
```

### Next.js

```sh
cd frontend
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). Use `npm run typecheck` and `npm run build` in `frontend/` to verify production changes.

### Streamlit

```sh
cd backend
uv run streamlit run ../frontend/streamlit/dashboard.py --server.port 8501
```

The local Python processes share `backend/bm25_index.pkl`. Compose has its own BM25 volume. Use one setup at a time to avoid port conflicts and mismatched indexes.

## API reference

| Method | Path | Input and result |
| --- | --- | --- |
| `GET` | `/` | Returns `{"Hello":"World"}` as a basic reachability check. |
| `GET` | `/v1/documents` | Returns BM25 source names, pages, sections and chunk counts. |
| `POST` | `/v1/ingest` | Accepts a multipart `file` field with a PDF or `.txt` file. Returns `message`, `indexed` and `filename`. |
| `POST` | `/v1/ingest/text` | Accepts JSON with `text` and an optional `source_label` (defaults to `inline_text`). Returns `indexed` and `message`. Use a distinct label for each source. |
| `POST` | `/v1/ask` | Accepts `query` as a URL query parameter. Returns the answer, citations, confidence, and retrieved passages. |

These examples use PowerShell. On macOS or Linux, use `curl` in place of `curl.exe` for the file upload and query examples. Swagger UI supports all operations.

```powershell
curl.exe -fS -F 'file=@backend/sample_docs/six_Projects-1-5.pdf' 'http://localhost:8000/v1/ingest'
```

```powershell
$body = @{
    text = 'Reciprocal Rank Fusion combines ranked results from multiple retrieval systems.'
    source_label = 'retrieval-notes'
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/v1/ingest/text' -ContentType 'application/json' -Body $body
```

```powershell
curl.exe -fS -G -X POST --data-urlencode 'query=What does Reciprocal Rank Fusion combine?' 'http://localhost:8000/v1/ask'
```

For a regular answer, `content` is a list of claims with `text` and numeric `citations`. Each number corresponds to an entry in the top-level `citations` array, which includes the source `file` or label, `page`, `section`, `chunk_index`, and the excerpt. `relevant_chunks` contains the reranked passages and their metadata. A low-confidence response can use a string for `content` and adds `relevant_fragments` and `missing_information`.

## Evaluation and tracing

### Golden dataset

With the sample PDF indexed and the provider keys configured, run the batch evaluator from the backend directory. For a Compose-only setup, the second command runs the evaluator with the same index and environment as the API.

```sh
cd backend
uv run python evals/runner.py
```

```sh
docker compose exec api python evals/runner.py
```

The runner uses [the 10-question dataset](backend/evals/dataset/golden_dataset_10.json), prints a faithfulness score, pass status, and rationale for each case, and reports the mean score. The default faithfulness threshold is `0.7`. The [30-question dataset](backend/evals/dataset/golden_dataset_30.json) is available by changing the dataset path in the runner. Correctness, retrieval relevance, and citation accuracy evaluators are present in [evals/evaluators](backend/evals/evaluators) and can be enabled in [runner.py](backend/evals/runner.py). The runner currently expects a list of structured claims, so a low-confidence string response can interrupt evaluation.

### Trace evaluation

Enable tracing and set `LANGSMITH_PROJECT` in `.env`. Set `PROJECT_ID` in [eval_online.py](backend/evals/evaluators/eval_online.py) to the ID of that project, then start the worker separately.

```sh
cd backend
uv run python -m evals.evaluators.eval_online
```

The worker polls LangSmith every 60 seconds and writes DeepEval faithfulness, answer relevancy, and contextual relevancy scores back to traces. Its default sampling rate is 100% and its metric threshold is `0.7`. The judge uses Groq via its OpenAI-compatible API and shares `GROQ_API_KEY` with the main application.

## Troubleshooting and current limits

| Symptom | What to check |
| --- | --- |
| The API waits or exits during startup | Run `docker compose logs qdrant seed api`. The seed job needs a reachable Qdrant instance, the sample folder, and a working Gemini key. |
| A question fails because the collection is missing | Check the collection names in `backend/src/ingestion.py` and `backend/src/retriever.py`. Align them before indexing and rebuild the Compose images after source changes. |
| `bm25_index.pkl` is missing | Run ingestion or seeding and confirm the query process reads the path written by ingestion. Each process must see the same index file. If Qdrant already contains the documents, duplicate detection can skip the entire batch and leave the missing BM25 file unrepaired. A fresh Qdrant collection and BM25 path let you rebuild together while preserving existing data. |
| A source is missing from the knowledge base | The list reads BM25. Older Qdrant-only entries do not get backfilled. New uploads merge chunks by ID, so give different documents distinct filenames or source labels. |
| A scanned PDF yields little or no content | PDF processing uses text extraction. Run OCR first or upload an extracted `.txt` file. |
| The API or dashboard reports a provider error | Check the key, access to the model, connectivity, and rate limits. Each question may make several Groq calls because reranking scores candidates individually. |

The API and Qdrant service ship without application authentication in the provided Compose configuration. Keep the stack on a trusted network and use only trusted BM25 pickle files. Uploaded files and raw text can appear in excerpts and traces.

## Repository layout

```text
hybrid_RAG/
├── backend/
│   ├── main.py                # FastAPI app
│   ├── src/                   # Ingestion, retrieval and API routes
│   ├── seed.py                # Sample indexing
│   ├── sample_docs/           # Bundled project guide
│   ├── evals/                 # Datasets and evaluation tools
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── uv.lock
│   └── Dockerfile
├── frontend/
│   ├── app/                   # Next.js workspace and API proxy
│   ├── streamlit/dashboard.py # Original Python dashboard
│   ├── package.json
│   ├── package-lock.json
│   └── Dockerfile
└── docker-compose.yml
```

## Development and license

`backend/pyproject.toml` declares dependencies and `uv.lock` pins the environment used by Compose and `uv sync --locked`. `requirements.txt` is a generated dependency export. When changing retrieval or prompts, run the sample question and the golden dataset evaluation with the same indexed corpus so the results are comparable.

The author listed in `pyproject.toml` is [mohdhassaan07](https://github.com/mohdhassaan07). This repository currently has no license file.
