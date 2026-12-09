# PDF-Explain-RAG — Developer Documentation

> **Scope:** Covers both repositories that make up the application:
> - **Frontend:** `PDF-RAG-Front-end` (`kabir0407/PDF-RAG-Front-end` / `kabir0407/PDF-RAG`, branch `user-auth`)
> - **Backend:** `PDF-RAG-Back-end` (`kabir0407/PDF-RAG-Backend`, branch `user-auth`)

---

## 1. Overview

### Purpose
**PDF-Explain-RAG** is a multi-user, AI-powered PDF intelligence and conversational RAG (Retrieval-Augmented Generation) web application. Users sign in, upload PDF documents, and ask questions to receive grounded, streaming answers with page-level citations and optional Neural Text-to-Speech (TTS) audio playback.

### Key Features
- **Authenticated Multi-User Workspace:** Clerk authentication (`@clerk/nextjs`) on the frontend with backend RS256/ES256 JWKS JWT verification (`PyJWT[crypto]`). Every document, chat history, vector collection/payload, job, and usage quota is strictly scoped per `user_id`.
- **Async PDF Ingestion & Parsing:** PyMuPDF (`pymupdf`) extracts text per page, generates executive summaries, key takeaways, and sample prompts via Google Gemini, and tracks job progress via polling/SSE.
- **Hybrid RAG & Streaming Answers:** Combines vector similarity search (Qdrant Cloud in production, ChromaDB locally) with hybrid search and streams grounded responses with inline page citations (`/api/chat/stream`).
- **Dual Persistence (Local vs. Cloud):** Automatically runs on local SQLite + disk + ChromaDB when cloud variables are unset, or switches to **Supabase Postgres + Supabase Storage (`pdfs` private bucket) + Qdrant Cloud** in production.
- **Monthly Usage Quotas:** Built-in per-user monthly limits (`free`, `plus`, `pro`) for PDF uploads, max pages per PDF, questions, OCR pages, and TTS plays.
- **Neural TTS Playback:** Synthesizes WAV speech (`/api/tts`) and caches audio in Supabase Storage (`tts/<key>.wav`) or local disk.

### High-Level Architecture

```mermaid
flowchart TD
    User["User Browser"] -->|HTTPS| CF["Cloudflare Workers (Next.js 16 + OpenNext)"]
    User -->|Auth & Session JWT| Clerk["Clerk Auth (JWKS)"]
    CF -->|"REST + SSE (Bearer JWT)"| Render["Render Docker Service (FastAPI + Uvicorn :7860)"]
    Render -->|Verify JWT via JWKS| Clerk
    Render -->|SQL (psycopg)| SupaDB["Supabase Postgres (Session Pooler)"]
    Render -->|Private Object Storage| SupaStore["Supabase Storage (pdfs bucket)"]
    Render -->|Vector Search & Upsert| Qdrant["Qdrant Cloud (pdf_chunks)"]
    Render -->|Embeddings, Chat, TTS| Gemini["Google Gemini API"]
```

---

## 2. Tech Stack and Versions

| Layer | Technology / Service | Version / Spec | Notes |
| --- | --- | --- | --- |
| **Frontend Framework** | Next.js (App Router) | `^16.5.1` | Configured in `frontend/package.json` |
| **UI Library** | React / React DOM | `19.3.0` | TypeScript `^5`, Tailwind CSS `^4` |
| **3D / Icons** | `three`, `lucide-react` | `^0.186.1` / `^1.58.0` | Interactive hero canvas & UI icons |
| **Frontend Auth** | `@clerk/nextjs` | `^7.9.17` | Middleware route protection (`/pdf-discuss`) |
| **Edge Adapter** | `@opennextjs/cloudflare` | `^1.20.20` | Builds Next.js for Cloudflare Workers |
| **Edge CLI** | `wrangler` | `^4.171.1` | Configured via `frontend/wrangler.jsonc` |
| **Backend Language** | Python | `3.11-slim` (Docker) | `python:3.11-slim` in `backend/Dockerfile` |
| **Backend Framework** | FastAPI + Uvicorn | `>=0.115.0` / `>=0.30.0` | Served on port `7860` in Docker |
| **PDF Parsing** | PyMuPDF (`pymupdf`) | `>=1.24.0` | Page-by-page text extraction |
| **LLM & Embeddings** | `google-genai` | `>=0.1.0` | Gemini chat streaming, summaries, TTS |
| **JWT Verification** | `PyJWT[crypto]` | `>=2.8.0` | Verifies Clerk JWKS (`PyJWKClient`) |
| **HTTP Client** | `httpx` | `>=0.27.0` | Supabase Storage REST & health checks |
| **Database (Prod / Local)** | Supabase Postgres / SQLite | `psycopg[binary] >=3.2.0` | Auto-switches via `DATABASE_URL` |
| **Object Storage** | Supabase Storage / Local Disk | REST v1 (`pdfs` private bucket) | Falls back to `UPLOAD_DIR` locally |
| **Vector Store** | Qdrant Cloud / ChromaDB | `qdrant-client >=1.12.0` / `chromadb >=0.5.0` | Auto-switches via `QDRANT_URL` |
| **Frontend Hosting** | Cloudflare Workers | Workers Builds | `pdf-rag-front-end` |
| **Backend Hosting** | Render | Free Docker Web Service | `pdf-explain-rag-backend` |

---

## 3. Project Structure

### Frontend (`PDF-RAG-Front-end`)

```text
PDF-RAG-Front-end/
└── frontend/
    ├── app/
    │   ├── components/
    │   │   ├── ChatWindow.tsx        # Streaming chat UI, citations, TTS controls
    │   │   ├── FormattedMessage.tsx  # Markdown & citation pill renderer
    │   │   ├── ThreeCanvas.tsx       # Three.js background visual on landing page
    │   │   └── WorkspaceDemo.tsx     # Interactive product preview on landing page
    │   ├── pdf-discuss/
    │   │   └── page.tsx              # Protected PDF upload, viewer & chat workspace
    │   ├── privacy/page.tsx          # Privacy policy page
    │   ├── refund-policy/page.tsx    # Refund policy page
    │   ├── terms/page.tsx            # Terms of service page
    │   ├── globals.css               # Tailwind v4 styles & theme tokens
    │   ├── layout.tsx                # Root ClerkProvider, Google Fonts, metadata
    │   └── page.tsx                  # Public landing page
    ├── middleware.ts                 # Clerk auth middleware protecting /pdf-discuss
    ├── next.config.ts                # Next.js config (Turbopack CSS rule)
    ├── open-next.config.ts           # @opennextjs/cloudflare config
    ├── wrangler.jsonc                # Cloudflare Workers entry (.open-next/worker.js)
    ├── package.json                  # Scripts: dev, build, build:cf, deploy:cf
    └── .env / .env.local             # Frontend-only env vars (Clerk keys, backend URL)
```

### Backend (`PDF-RAG-Back-end`)

```text
PDF-RAG-Back-end/
└── backend/
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                   # FastAPI app, CORS, health, all /api/* routes
    │   ├── config.py                 # Env var loading & defaults
    │   ├── auth.py                   # Clerk JWKS verification & CurrentUser dependency
    │   ├── database.py               # Dual SQLite/Postgres schema & CRUD + quotas
    │   └── services/
    │       ├── parser.py             # PyMuPDF PDF text & metadata extraction
    │       ├── vector_store.py       # Qdrant Cloud / ChromaDB indexing & search
    │       ├── hybrid_search.py      # Keyword + semantic hybrid ranking
    │       ├── rag_engine.py         # Gemini summary generation & RAG streaming
    │       ├── storage.py            # Supabase Storage REST (pdfs/tts) + local disk
    │       ├── tts_engine.py         # Neural TTS WAV synthesis
    │       └── query.py              # Query preprocessing/helpers
    ├── tests/
    │   ├── conftest.py               # Pytest fixtures
    │   ├── test_api.py               # API endpoint integration tests
    │   ├── test_auth.py              # JWT verification & 401/isolation tests
    │   ├── test_database.py          # SQLite/schema & CRUD tests
    │   ├── test_hybrid_search.py     # Hybrid search scoring tests
    │   ├── test_parser.py            # PDF parsing tests
    │   ├── test_per_user_isolation.py# Cross-user data isolation tests
    │   ├── test_quotas_and_cloud.py  # Monthly quota & cloud fallback tests
    │   └── test_rag_engine.py        # RAG prompt & streaming tests
    ├── Dockerfile                    # Python 3.11-slim, exposes 7860, runs Uvicorn
    ├── requirements.txt              # Python dependencies
    ├── .env.example                  # Documented environment template
    └── .env                          # Local secrets (gitignored)
```

---

## 4. How the Application Works

### Request / Data Flow

1. **Authentication & Page Load:**
   - User visits `/` (public) or `/pdf-discuss` (protected by `frontend/middleware.ts`).
   - Unauthenticated requests to `/pdf-discuss` are redirected to Clerk sign-in.
   - Once signed in, the frontend obtains a Clerk session JWT and attaches `Authorization: Bearer <token>` to all `NEXT_PUBLIC_BACKEND_URL` API requests.

2. **PDF Upload & Async Ingestion (`POST /api/documents/upload-async`):**
   - FastAPI verifies the Clerk JWT (`get_current_user`), checks monthly upload/page quotas (`check_quota`), and validates file size (`MAX_UPLOAD_BYTES`) and page count (`MAX_PAGES`).
   - Raw PDF bytes are saved to Supabase Storage (`pdfs/<user_id>/<saved_file_name>`) or `UPLOAD_DIR` locally via `services/storage.py`.
   - A job record is created in `jobs` (`status='queued'`), and a background task runs:
     1. `services/parser.py` extracts page text.
     2. `services/rag_engine.py` generates executive summary, key takeaways, and sample prompts via Gemini.
     3. `services/vector_store.py` chunks and indexes vectors into Qdrant (`QDRANT_COLLECTION`) or ChromaDB (`CHROMA_DIR`), scoped by `user_id` and `doc_id`.
     4. `documents` and `jobs` rows are updated to `status='ready'`.
   - Frontend polls `/api/documents/{doc_id}/status` or subscribes to `/api/documents/{doc_id}/events` (SSE).

3. **Streaming RAG Chat (`POST /api/chat/stream`):**
   - Backend validates the user's question quota, retrieves top-k chunks via `vector_store.py` + `hybrid_search.py`, and streams Gemini's answer as SSE chunks with page citations.
   - User and assistant messages are persisted in `chat_messages` keyed by `(scope_key, id, user_id)`, and token usage is logged in `usage` and `monthly_usage`.

4. **Text-to-Speech (`POST /api/tts`):**
   - Backend checks TTS quota, checks `storage.py` (`tts/<cache_key>.wav`), and if not cached, synthesizes WAV audio via `services/tts_engine.py` and caches it.

### Main Modules & Responsibilities
- **`app/main.py`:** FastAPI application, CORS middleware, `/health`, `/health/ready`, `/health/live`, document endpoints (`/api/documents/*`), chat endpoints (`/api/chats`, `/api/chat/stream`, `/api/chat/cancel`, `/api/chat/feedback`), TTS (`/api/tts`), quota/usage (`/api/quota`, `/api/me`, `/api/usage`), and admin maintenance (`/api/admin/reconcile`, `/api/admin/migrate-user`, `/api/admin/cleanup`).
- **`app/auth.py`:** Validates Clerk JWTs using `PyJWKClient` against `CLERK_JWKS_URL` (accepting only asymmetric algorithms `RS*`, `ES*`, `PS*`). Rejects invalid tokens with `401`; never silently falls back to `local` when a token is provided.
- **`app/database.py`:** Thin `_PgConnection` wrapper translating `?` placeholders to `%s` for `psycopg` when `DATABASE_URL` starts with `postgres://` or `postgresql://`; otherwise uses `sqlite3` at `UPLOAD_DIR/chat_history.db`.
- **`app/services/storage.py`:** Reads/writes PDFs and TTS WAVs to Supabase Storage REST (`/storage/v1/object/<bucket>/<key>`) using `SUPABASE_SERVICE_KEY` when configured, with local disk fallback.

### Database Schema and Relationships

All 8 tables are created idempotently by `init_db()` in `backend/app/database.py` (and have RLS enabled in Supabase `public` schema so the Data API does not expose them to `anon`/`authenticated`):

| Table | Primary Key | Key Columns & Purpose | Indexes |
| --- | --- | --- | --- |
| `documents` | `id` | `user_id`, `name`, `saved_file_name`, `category`, `executive_summary`, `key_takeaways_json`, `sample_prompts_json`, `total_pages`, `rag_chunks`, `status`, `pages_json` | `idx_documents_user (user_id)` |
| `chat_messages` | `(scope_key, id, user_id)` | `sender`, `text`, `citations_json`, `timestamp_label`, `created_at` | `idx_chat_scope_created (scope_key, created_at)`, `idx_chat_user (user_id)` |
| `conversations` | `id` | `user_id`, `scope_key`, `title`, `created_at`, `updated_at` | `idx_conversations_user (user_id, scope_key)` |
| `jobs` | `id` | `user_id`, `doc_id`, `status`, `stage`, `progress`, `error` | `idx_jobs_doc (doc_id)` |
| `feedback` | `id` | `user_id`, `scope_key`, `message_id`, `rating`, `reason` | — |
| `usage` | `id` | `user_id`, `scope_key`, `model`, `input_tokens`, `output_tokens` | `idx_usage_user (user_id, created_at)` |
| `user_plans` | `user_id` | `plan` (`free`/`plus`/`pro`), `plan_expires_at`, `razorpay_sub_id` | — |
| `monthly_usage` | `(user_id, month_key)` | `pdf_uploads`, `questions`, `ocr_pages`, `tts_plays` | — |

### Authentication & Authorization Flow
- **Frontend:** `ClerkProvider` wraps the app (`app/layout.tsx`). `middleware.ts` protects `/pdf-discuss(.*)` via `clerkMiddleware`.
- **Backend:** `REQUIRE_AUTH=true` enforces a valid `Authorization: Bearer <jwt>` on every protected route. `auth.py` fetches Clerk's public keys from `CLERK_JWKS_URL`, verifies signature + `CLERK_ISSUER` (and `CLERK_AUDIENCE` if set), and extracts `sub` as `CurrentUser.user_id`.
- **Authorization:** Every SQL query and vector/storage operation filters by `user_id`, preventing cross-tenant access.

### External Integrations & APIs
- **Clerk:** Identity provider, session JWT issuance, and JWKS endpoint.
- **Google Gemini (`google-genai`):** Document summarization, RAG streaming generation, embeddings, and TTS.
- **Supabase Postgres:** Primary relational database in production via Session Pooler (`DATABASE_URL`).
- **Supabase Storage:** Private `pdfs` bucket accessed via REST API with `SUPABASE_SERVICE_KEY`.
- **Qdrant Cloud:** Managed vector database storing chunk embeddings (`pdf_chunks` collection).

---

## 5. Local Development Setup

### 1. Prerequisites
Install:
- **Python 3.11+** (`python --version`)
- **Node.js 20+** and **npm** (`node -v`, `npm -v`)
- **Git** (`git --version`)

### 2. Clone Both Repositories

```bash
git clone -b user-auth git@github.com:kabir0407/PDF-RAG-Backend.git
git clone -b user-auth git@github.com:kabir0407/PDF-RAG-Front-end.git
```

*Expected result:* Both directories exist on disk on the `user-auth` branch.

### 3. Set Up and Run the Backend

1. Create a virtual environment and install dependencies:
   ```bash
   cd PDF-RAG-Backend/backend
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source venv/bin/activate
   pip install -r requirements.txt
   ```
   *Expected result:* All packages install without errors (`fastapi`, `uvicorn`, `pymupdf`, `google-genai`, `chromadb`, `qdrant-client`, `psycopg`, `PyJWT[crypto]`).

2. Configure backend environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `backend/.env` and set at minimum `GEMINI_API_KEY`. For local-only mode (SQLite + ChromaDB + local disk), leave `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, and `QDRANT_URL` blank, and set `REQUIRE_AUTH=false` (or configure `CLERK_ISSUER` + `CLERK_JWKS_URL` if testing with Clerk).

3. Start the backend server:
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   *Expected result:* `init_db()` initializes `uploads/chat_history.db` (or connects to Postgres if `DATABASE_URL` is set) and Uvicorn logs `Uvicorn running on http://0.0.0.0:8000`.

4. Verify backend health:
   ```bash
   curl http://127.0.0.1:8000/health
   ```
   *Expected result:* `200 OK` with `{"status":"online","service":"PDF-Explain-RAG Backend","version":"1.1.0",...}`.

### 4. Set Up and Run the Frontend

1. Install dependencies:
   ```bash
   cd ../../PDF-RAG-Front-end/frontend
   npm install
   ```
   *Expected result:* `node_modules` installed with zero peer/build errors.

2. Create `frontend/.env.local`:
   ```env
   NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000
   NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=<your-clerk-publishable-key>
   CLERK_SECRET_KEY=<your-clerk-secret-key>
   ```

3. Start the Next.js dev server:
   ```bash
   npm run dev
   ```
   *Expected result:* Next.js listens on `http://localhost:3000`.

4. Quick verification check: Open `http://localhost:3000` in a browser, click into `/pdf-discuss`, sign in via Clerk, and upload a small PDF.

### 5. Run Backend Tests

```bash
cd PDF-RAG-Backend/backend
pytest -v
```
*Expected result:* Tests in `tests/` (`test_api.py`, `test_auth.py`, `test_database.py`, `test_hybrid_search.py`, `test_parser.py`, `test_per_user_isolation.py`, `test_quotas_and_cloud.py`, `test_rag_engine.py`) pass.

---

## 6. Configuration

> **Warning:** Never commit `.env` or `.env.local` files, and never place `SUPABASE_SERVICE_KEY` or `DATABASE_URL` in `frontend/.env*`.

### Backend Environment Variables (`backend/.env` / Render)

| Variable | Purpose | Example | Required | Where to Get It |
| --- | --- | --- | --- | --- |
| `GEMINI_API_KEY` | Google Gemini API key for LLM/TTS | `AIzaSy...` | Required | Google AI Studio |
| `REQUIRE_AUTH` | Enforce Clerk JWT auth on API | `true` | Optional (`false`) | Set `true` in prod |
| `CLERK_ISSUER` | Clerk issuer URL for JWT `iss` check | `https://<app>.clerk.accounts.dev` | Required if `REQUIRE_AUTH=true` | Clerk Dashboard → API Keys |
| `CLERK_JWKS_URL` | Clerk JWKS endpoint for RS256 keys | `https://<app>.clerk.accounts.dev/.well-known/jwks.json` | Optional (derived from issuer) | Clerk Dashboard → API Keys |
| `CLERK_AUDIENCE` | Optional JWT `aud` claim check | `https://api.example.com` | Optional | Clerk JWT template |
| `CLERK_SECRET_KEY` | HS256 test-token fallback only | `sk_test_...` | Optional (tests only) | Clerk Dashboard |
| `LOCAL_USER_ID` | Fallback user ID when auth disabled | `local` | Optional (`local`) | App default |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins | `https://app.workers.dev,http://localhost:3000` | Required in prod | Your frontend URL(s) |
| `ALLOW_CREDENTIALS` | Allow cookies/auth headers in CORS | `true` | Optional (`true`) | App config |
| `PORT` | HTTP port for Docker/Render | `7860` | Optional (`7860` in Docker) | Hosting platform |
| `DATABASE_URL` | Postgres Session Pooler URI | `postgresql://postgres.<ref>:<pw>@aws-0-<region>.pooler.supabase.com:5432/postgres` | Required in prod (SQLite fallback locally) | Supabase → Connect → Session Pooler |
| `SUPABASE_URL` | Base Supabase project URL (no `/rest/v1/`) | `https://<ref>.supabase.co` | Required in prod | Supabase → Project Settings → API |
| `SUPABASE_SERVICE_KEY` | Secret / `service_role` key for private bucket | `sb_secret_...` | Required in prod | Supabase → Project Settings → API |
| `SUPABASE_BUCKET` | Private Supabase Storage bucket name | `pdfs` | Optional (`pdfs`) | Supabase → Storage |
| `QDRANT_URL` | Qdrant Cloud cluster URL | `https://<id>.<region>.aws.cloud.qdrant.io` | Required in prod (ChromaDB fallback locally) | Qdrant Cloud → Cluster |
| `QDRANT_API_KEY` | Qdrant Cloud API key | `eyJhbGci...` | Required in prod | Qdrant Cloud → API Keys |
| `QDRANT_COLLECTION` | Qdrant collection name | `pdf_chunks` | Optional (`pdf_chunks`) | App config |
| `UPLOAD_DIR` | Local fallback upload directory | `./uploads` | Optional | Local filesystem |
| `CHROMA_DIR` | Local fallback ChromaDB directory | `./chroma_db` | Optional | Local filesystem |
| `MAX_UPLOAD_BYTES` | Max PDF upload size in bytes | `104857600` (100 MB) | Optional | App config |
| `MAX_PAGES` | Hard max pages per PDF | `2000` | Optional | App config |
| `ORPHAN_CLEANUP_HOURS` | Retention hours for orphan cleanup (`0` disables) | `48` | Optional | App config |
| `ENABLE_QUOTAS` | Enable monthly free-tier quotas | `true` | Optional (`true`) | App config |
| `FREE_PDFS_PER_MONTH` | Free monthly PDF upload limit | `2` | Optional | App config |
| `FREE_MAX_PAGES_PER_PDF` | Free max pages per PDF | `40` | Optional | App config |
| `FREE_QUESTIONS_PER_MONTH` | Free monthly questions limit | `25` | Optional | App config |
| `FREE_OCR_PAGES_PER_MONTH` | Free monthly OCR pages limit | `10` | Optional | App config |
| `FREE_TTS_PLAYS_PER_MONTH` | Free monthly TTS plays limit | `3` | Optional | App config |

### Frontend Environment Variables (`frontend/.env.local` / Cloudflare Workers)

| Variable | Purpose | Example | Required | Where to Get It |
| --- | --- | --- | --- | --- |
| `NEXT_PUBLIC_BACKEND_URL` | Base URL of the FastAPI backend | `https://pdf-explain-rag-backend.onrender.com` | Required | Render Service URL |
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | Clerk public key for browser SDK | `pk_test_...` / `pk_live_...` | Required | Clerk Dashboard → API Keys |
| `CLERK_SECRET_KEY` | Clerk secret key for Next.js middleware | `sk_test_...` / `sk_live_...` | Required | Clerk Dashboard → API Keys |

---

## 7. Deployment Guide

### Environments
- **Development:** Local machine (`localhost:3000` + `127.0.0.1:8000`), SQLite/ChromaDB or cloud dev credentials.
- **Staging:** *ASSUMPTION:* No separate staging environment is currently provisioned; preview branches on Cloudflare Workers / Render can be added if needed.
- **Production:**
  - **Backend:** Render Free Docker Web Service (`https://pdf-explain-rag-backend.onrender.com`)
  - **Frontend:** Cloudflare Workers (`https://pdf-rag-front-end.believeinyourselfkabir.workers.dev`)
  - **Database & Storage:** Supabase (`lzsvuowmsbwvhqjplbha`, `ap-south-1`, private bucket `pdfs`)
  - **Vector DB:** Qdrant Cloud (`ap-northeast-2`)

### Infrastructure Setup (Production)
1. **Supabase:** Create a project, create a **private** bucket named `pdfs`, enable RLS on all `public` tables, and copy `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, and the **Session Pooler** `DATABASE_URL` (IPv4-compatible for Render).
2. **Qdrant Cloud:** Create a Free Tier cluster and generate an API key (`QDRANT_URL`, `QDRANT_API_KEY`).
3. **Render (Backend):** Connect GitHub `kabir0407/PDF-RAG-Backend` (branch `user-auth`, Root Directory `backend`, Runtime `Docker`, Instance `Free`), and set all backend env vars including `PORT=7860` and `ALLOWED_ORIGINS` containing the Cloudflare Workers URL.
4. **Cloudflare Workers (Frontend):** Connect GitHub `kabir0407/PDF-RAG-Front-end` (branch `user-auth`, Root Directory `frontend`), set Build command `npm run build:cf` and Deploy command `npx wrangler deploy`, add `NEXT_PUBLIC_BACKEND_URL`, `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, and `CLERK_SECRET_KEY` (as Secret) in both **Builds** and **Runtime** variables, and enable the `.workers.dev` route.

### Build & Deployment Steps

#### Backend (Render)
1. **Manual / Local Docker Build Check:**
   ```bash
   cd PDF-RAG-Backend/backend
   docker build -t pdf-explain-rag-backend .
   docker run --env-file .env -p 7860:7860 pdf-explain-rag-backend
   ```
   *Expected result:* Container starts Uvicorn on `0.0.0.0:7860` and `/health` returns `200 OK`.
2. **Automated Deploy:** Push to `user-auth`:
   ```bash
   git push origin user-auth
   ```
   Render automatically builds `backend/Dockerfile` and deploys to `https://pdf-explain-rag-backend.onrender.com`.

#### Frontend (Cloudflare Workers)
1. **Manual CLI Deploy:**
   ```bash
   cd PDF-RAG-Front-end/frontend
   npm run build:cf
   npm run deploy:cf
   ```
   *Expected result:* OpenNext builds `.open-next/worker.js` and Wrangler uploads the Worker and static assets.
2. **Automated Deploy:** Push to `user-auth` (or POST to the Cloudflare Workers Deploy Hook URL) to trigger Cloudflare Workers Builds.

### Post-Deploy Verification Checklist
1. `GET https://pdf-explain-rag-backend.onrender.com/health` returns `200` with `"status":"online"`.
2. `GET https://pdf-rag-front-end.believeinyourselfkabir.workers.dev` returns `200` (not `1101` / `500`).
3. Sign in with Clerk on `/pdf-discuss`, upload a small PDF, confirm status reaches `ready`, and verify streaming Q&A returns cited answers.
4. Verify CORS: browser DevTools Network tab shows no `Access-Control-Allow-Origin` errors on `/api/*` calls.

### Rollback Procedure
- **Render:** Open Render Dashboard → `pdf-explain-rag-backend` → **Deploys** → click **Rollback to this deploy** on the last known-good commit.
- **Cloudflare Workers:** Open Cloudflare Dashboard → `pdf-rag-front-end` → **Deployments** → **Rollback** to a previous script version, or run `wrangler rollback`.
- **Git:** `git revert <bad-commit> && git push origin user-auth`.

### Zero-Downtime & Schema Migration Considerations
- `database.py` uses `CREATE TABLE IF NOT EXISTS` and `CREATE INDEX IF NOT EXISTS`, making additive schema changes non-destructive.
- > **Warning:** Dropping or renaming columns in production Postgres requires a two-step expand/contract deploy (deploy code that handles both old and new columns before dropping the old column) because Render briefly overlaps containers or restarts during deploys.

---

## 8. CI/CD Pipeline

Neither repository currently contains `.github/workflows/*.yml`. Deployment is handled by platform-native Git integrations:

| Stage | Trigger | Platform | What Runs | How to Debug Failures |
| --- | --- | --- | --- | --- |
| **Backend Build & Deploy** | Push to `user-auth` or env var change | Render | Builds `backend/Dockerfile` (`pip install -r requirements.txt`) and starts Uvicorn on `7860` | Render Dashboard → `pdf-explain-rag-backend` → **Logs** / **Events** |
| **Frontend Build & Deploy** | Push to `user-auth` or Deploy Hook POST | Cloudflare Workers Builds | Runs `npm run build:cf` (`@opennextjs/cloudflare build`) then `npx wrangler deploy` | Cloudflare Dashboard → `pdf-rag-front-end` → **Deployments** (build logs) & **Observability → Real-time Logs** (runtime exceptions) |

---

## 9. Monitoring, Logging, and Backups

- **Health Checks:**
  - `GET /health` — basic service status
  - `GET /health/live` — liveness probe
  - `GET /health/ready` — readiness check
- **Logs:**
  - **Backend:** Render Dashboard → **Logs** (stdout/stderr from Uvicorn/FastAPI).
  - **Frontend:** Cloudflare Dashboard → **Observability → Real-time Logs** (Worker invocations, console warnings, and uncaught `1101` exceptions).
- **Database Backups (Supabase):**
  - *ASSUMPTION:* On Supabase Free tier, automated daily backups are not included; use `pg_dump "$DATABASE_URL" > backup.sql` periodically before risky migrations, and restore with `psql "$DATABASE_URL" < backup.sql`.
- **Vector Backups (Qdrant Cloud):**
  - Create on-demand collection snapshots via Qdrant Cloud Dashboard → Collection → **Snapshots** before bulk re-indexing.

---

## 10. Common Tasks

### 1. Add a New Feature
1. Create a feature branch from `user-auth`: `git checkout -b feat/<name>`.
2. Implement backend changes in `backend/app/main.py` / `services/` and add pytest coverage in `backend/tests/`.
3. Run `pytest -v` in `backend/`.
4. Implement frontend changes in `frontend/app/` and run `npm run build` (and `npm run build:cf` if touching Next.js config/SSR).
5. Merge to `user-auth` and push to deploy.

### 2. Add a Database Migration
1. Update the schema SQL in `init_db()` in `backend/app/database.py` (additive `CREATE TABLE IF NOT EXISTS` / `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`).
2. Test locally against SQLite and/or Postgres.
3. Apply the DDL to production Supabase Postgres (via Supabase MCP `apply_migration` / `execute_sql` or `psql "$DATABASE_URL"`) **before** deploying backend code that depends on the new column/table.

### 3. Rotate Secrets
1. **Supabase Service Key / DB Password:** Rotate in Supabase Dashboard → **API Keys** / **Database Settings**, then update `SUPABASE_SERVICE_KEY` / `DATABASE_URL` in Render Environment Variables.
2. **Qdrant / Gemini / Clerk Keys:** Generate a new key in the respective dashboard, update Render (and Cloudflare Workers for Clerk keys), verify health, then revoke the old key.

### 4. Scale the App
1. **Backend:** Upgrade Render instance from `Free` (eliminates 15-minute idle spin-down and increases RAM/CPU for large PDFs).
2. **Database & Vectors:** Upgrade Supabase / Qdrant Cloud tiers if storage, connection pool, or vector limits are reached.

### 5. Update Dependencies
1. **Backend:** Update `backend/requirements.txt`, run `pip install -r requirements.txt` and `pytest -v` locally, then push.
2. **Frontend:** Run `npm update` or bump versions in `frontend/package.json`, verify `npm run build:cf`, then push.

---

## 11. Troubleshooting

| Error / Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'jwt'` on Render | `PyJWT[crypto]` missing from `backend/requirements.txt` | Ensure `PyJWT[crypto]>=2.8.0` is in `requirements.txt` and redeploy |
| Cloudflare Worker returns `500` (`error code: 1101`) & logs `Cache Components ... setTimeout()` | `cacheComponents: true` / `partialPrefetching: true` enabled in `next.config.ts` | Remove `cacheComponents` and `partialPrefetching` from `frontend/next.config.ts` and redeploy |
| Supabase Storage returns `404` on upload/download | `SUPABASE_URL` includes `/rest/v1/` | Set `SUPABASE_URL` to the base URL (`https://<ref>.supabase.co`) without `/rest/v1/` |
| Supabase Storage returns `401` / `403` | Publishable key (`sb_publishable_...`) used instead of secret key | Set `SUPABASE_SERVICE_KEY` to the `sb_secret_...` or `service_role` key |
| Render fails to connect to Supabase Postgres | Direct DB URL used (IPv6-only on Supabase Free tier) | Use the **Session pooler** URI (`aws-0-<region>.pooler.supabase.com:5432`) |
| Frontend API calls fail with CORS error | Cloudflare URL missing from `ALLOWED_ORIGINS` | Add the exact `https://...workers.dev` origin to `ALLOWED_ORIGINS` on Render |
| Backend returns `401 Unauthorized` | `CLERK_ISSUER` / `CLERK_JWKS_URL` mismatch or missing Bearer token | Verify `CLERK_ISSUER` matches the Clerk instance used by `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` |

---

## 12. Security Notes & Conventions

- **JWT Verification:** `backend/app/auth.py` only accepts asymmetric algorithms (`RS256`..`PS512`) from Clerk JWKS and never accepts `alg=none` or falls back to `local` when a token is present.
- **Row Level Security (RLS):** All 8 `public.*` tables in Supabase have `ENABLE ROW LEVEL SECURITY` with no `anon`/`authenticated` policies, preventing direct Data API exposure while the backend connects as `postgres` via `DATABASE_URL`.
- **Private Storage:** The `pdfs` bucket is `public = false`; all access is mediated by the backend using `SUPABASE_SERVICE_KEY`.
- **CORS:** Never use `ALLOWED_ORIGINS=*` together with `ALLOW_CREDENTIALS=true` (enforced in `backend/app/config.py`).
- **Branching Strategy:** Active integration/deployment branch for both repos is `user-auth`. *ASSUMPTION:* Feature branches should target `user-auth` via Pull Request once local `pytest` and `npm run build:cf` pass.

---

## 13. Glossary & Ownership

| Term | Definition |
| --- | --- |
| **RAG** | Retrieval-Augmented Generation — retrieving relevant PDF chunks from a vector store to ground Gemini answers. |
| **scope_key** | Normalized, comma-sorted list of document IDs used to scope single-doc or multi-doc chat conversations. |
| **JWKS** | JSON Web Key Set — Clerk's public key endpoint used by the backend to verify session JWT signatures. |
| **OpenNext** | `@opennextjs/cloudflare` adapter that compiles Next.js App Router apps to run on Cloudflare Workers. |

- **Repository Owner:** `kabir0407` (*ASSUMPTION:* contact/team escalation channel to be added by the repo owner).

### Open Questions
1. **Staging Environment:** Should a dedicated staging branch/environment (separate Supabase project, Qdrant collection, Render service, and Cloudflare Worker) be set up before opening production to users?
2. **Clerk Production Instance:** Currently using `pk_test_...` / `sk_test_...` (`humane-coral-8229.clerk.accounts.dev`). When will Clerk be switched to a production custom domain (`pk_live_` / `sk_live_`)?
3. **Billing / Razorpay Integration:** `user_plans` includes `razorpay_sub_id` — is a Razorpay webhook endpoint planned for automatic `plus`/`pro` plan upgrades?
4. **Alerts & Uptime Monitoring:** Should an external uptime monitor (e.g., UptimeRobot or Better Stack) ping `/health` to prevent Render Free tier cold starts and alert on downtime?
