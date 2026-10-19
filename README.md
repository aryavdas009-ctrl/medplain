# MedPlain

Medical research, simply explained. Search PubMed and get plain-English summaries of real research papers — powered by Claude AI.

> **New: [`drug_discovery/`](drug_discovery/README.md)** — FibroDiscover, a Python/Streamlit AI-assisted
> drug-discovery prioritisation app for post-surgical fibrosis and tissue regeneration
> (`cd drug_discovery && pip install -r requirements.txt && streamlit run app.py`).

## Features

- Search PubMed for any medical topic (top 5 results)
- Click a paper to fetch its abstract and generate a plain-English summary via Claude
- Three reading levels: Simple / Intermediate / Advanced
- Side-by-side view of the original abstract and the AI summary
- Save summaries to localStorage and revisit them in the Saved tab
- Fully responsive, no external UI libraries

## Prerequisites

- Node.js 18+
- An [Anthropic API key](https://console.anthropic.com/)

## Setup

```bash
# 1. Clone / enter the project
cd medplain

# 2. Install dependencies
npm install

# 3. Create your .env file
cp .env.example .env
# then open .env and set ANTHROPIC_API_KEY=sk-ant-...

# 4. Start both servers (Vite dev server + Express proxy)
npm run dev
```

The React app runs at **http://localhost:3000**
The Express proxy runs at **http://localhost:3001**

## Project Structure

```
medplain/
├── server.js          # Express proxy — keeps ANTHROPIC_API_KEY server-side
├── vite.config.js     # Vite config (proxies /api/* → :3001)
├── .env.example       # Copy to .env and add your key
├── index.html
└── src/
    ├── main.jsx
    ├── App.jsx
    ├── index.css
    ├── components/
    │   ├── SearchBar.jsx
    │   ├── PaperCard.jsx
    │   ├── ResultScreen.jsx
    │   ├── SavedTab.jsx
    │   └── Spinner.jsx
    └── utils/
        ├── pubmed.js   # PubMed E-utilities (esearch + efetch)
        └── storage.js  # localStorage helpers
```

## How it works

1. **Search** — calls PubMed `esearch` (no key needed) for top 5 PMIDs, then `esummary` for metadata
2. **Abstract** — clicking a card calls `efetch` to retrieve the full abstract XML
3. **Summary** — the abstract is sent to `POST /api/summarize` on the local Express server, which calls Claude (`claude-sonnet-4-20250514`) with a structured system prompt
4. **Save** — summaries are stored in `localStorage` keyed by PMID + difficulty level

## Production build

```bash
npm run build    # outputs to dist/
npm run preview  # preview the built app locally
```

For production, deploy the `dist/` folder to any static host and run `server.js` as a Node service (e.g. Railway, Render, Fly.io). Set `ANTHROPIC_API_KEY` as an environment variable on the server.
