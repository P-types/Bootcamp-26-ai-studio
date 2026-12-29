# CareVoice chat frontend

This Next.js App Router frontend proxies authenticated requests to the local
FastAPI service. The browser never receives the API key. Configure
`CAREVOICE_API_URL` and `CAREVOICE_API_KEY` in `.env.local` using
[`.env.example`](.env.example), then start the backend from the repository root
and run the frontend:

```bash
uv run uvicorn app.main:app --reload
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Answers stream over
Server-Sent Events after the backend validates their citations. Citation chips
link to `/manuals/<source>#page=<page>` by default; serve PDFs from
`public/manuals/` or set `NEXT_PUBLIC_MANUALS_BASE_URL` to another base URL.
Feedback is saved by the API to `data/feedback.sqlite3`.

![CareVoice chat welcome screen](screenshots/carevoice-welcome.png)

![CareVoice answer with a citation and saved feedback](screenshots/carevoice-chat.png)

The chat screenshot uses a representative sample response.

Run the production checks with:

```bash
npm run lint
npm run build
```
