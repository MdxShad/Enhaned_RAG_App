# Backend (Flask)

## Quickstart

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # fill keys
python -m app
```

The server listens on `http://localhost:8000` by default.

## Environment

- `GEMINI_API_KEY` — required for generation and image OCR
- `SUPABASE_URL` / `SUPABASE_ANON_KEY` — optional, enable cloud vector storage (pgvector)
- FAISS local index is used automatically as fallback.

## Endpoints

- `POST /api/upload` — multipart form with `file` or `files[]` (PDF, DOCX, TXT, images).
- `POST /api/ask` — JSON `{ "question": "...", "top_k": 5, "doc_id": "optional" }`

## Notes

- Chunk size: 1000 chars, overlap: 200 (as in your spec).
- Embeddings: `all-MiniLM-L6-v2` (384-dim).
- Retrieval: cosine similarity via Supabase pgvector or local FAISS fallback.


## Vercel deployment (monorepo)

This repository now includes a root `vercel.json` and `api/index.py` entrypoint so Vercel can:
- Build and serve the Vite frontend from `frontend/dist`.
- Route `/api/*` requests to the Flask app (`backend.app`).

If deployed on Vercel, set the same environment variables there (`GEMINI_API_KEY`, optional Supabase keys).


## Serverless dependency profile

For Vercel deployment, root `requirements.txt` intentionally keeps a slim dependency set to reduce serverless bundle size.

- Gemini and Supabase integrations are optional at runtime and gracefully degrade when related packages are not installed.
- PDF/DOCX/image OCR libraries are optional in serverless; text extraction falls back safely when those libraries are unavailable.
