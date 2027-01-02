# AI Radar

An agentic pipeline that turns the day's AI news into **reviewed, source-grounded Instagram carousels**.
It reads feeds, filters out non-AI noise, picks the strongest story, and writes either a **launch explainer**
or a **same-purpose tool comparison**. A mechanical grounding check then flags any figure that is not in the
sources before a human approves the post.

![Top story carousel](docs/sample-launch.png)
![Comparison carousel](docs/sample-comparison.png)

*Sample output from the offline demo (fictional companies; see `data/fixtures/`).*

## How it works

```mermaid
flowchart LR
  A[RSS feeds + Hacker News] --> B[Ingest and dedupe]
  B --> C[Triage: keyword pre-filter, then LLM]
  C --> D[Select story: launch or comparison]
  D --> E[Draft]
  E --> F{Grounding check}
  F -- flags, retry once --> E
  F --> G[Render 1080x1350 slides]
  G --> H[(SQLite)]
  H --> I[Review UI: approve / reject / edit]
```

Orchestrated as a LangGraph `StateGraph` (`ai_radar/graph.py`).

| Stage | What it does | Why it is built this way |
|---|---|---|
| **Ingest** | RSS/Atom + Hacker News API; canonical-URL dedupe | One failing feed is logged and skipped, never fatal |
| **Triage** | Free keyword pre-filter, then batched LLM scoring (`is_ai`, category, product, purpose, score) | Spends free-tier calls only on plausible AI stories, newest first, capped per run |
| **Select** | Lead story = best fresh unused story. `auto` alternates launch and comparison | Variety in the feed; a story is never repeated |
| **Compare** | Finds other products with the same *purpose* label within 45 days | Comparisons come from your own data, not the model's memory |
| **Draft** | LLM writes slides, caption, hashtags from the evidence only | Prompt forbids invented numbers, hype words and emojis |
| **Verify** | Flags numbers not found in the sources, hype/emoji, unknown or missing citations | Deterministic and explainable; sends serious flags back for one revision |
| **Render** | Pillow slides on light nude backgrounds, a different color for each post + `caption.txt` + `post.json`; a Sources slide is added automatically | Every post carries its citations and an AI-assisted disclosure |
| **Review** | Streamlit UI | Nothing is posted automatically; you approve each post |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Offline demo: no key, no network
python -m ai_radar run --fixture data/fixtures/sample_items.json
python -m ai_radar run --no-ingest          # second run produces a comparison post
streamlit run app.py                        # review the posts
```

### Using a real model

```bash
cp .env.example .env     # set GEMINI_API_KEY (free key: aistudio.google.com/apikey)
python -m ai_radar feeds-check    # which feeds respond from YOUR network?
python -m ai_radar -v run
```

Providers (`LLM_PROVIDER` in `.env`, or `--provider`): `mock` (offline), `gemini` (REST, free tier friendly),
`ollama` (fully local, e.g. `ollama pull mistral`). Default Gemini model is `gemini-3.8-flash`; change it with
`GEMINI_MODEL` if Google retires it. When it is overloaded, the app moves on to the models in `GEMINI_FALLBACKS`. The client sends no sampling parameters because current Gemini models reject them.

### The daily run

```bash
python -m ai_radar daily            # today's post, from real feeds
python -m ai_radar daily --provider mock --fixture data/fixtures/daily_items.json    # offline demo
```

It makes one post on the days in `POSTING_WEEK` (default `tue:news, thu:news, sat:news, sun:face-off`) and only collects
news on the others. News posts are for **people who build things with AI**; the **tool face-off** is the weekly series. A big
quantum story may take a news day, at most every four weeks. Every post carries one line of opinion, which you can replace.

- **No repeats:** a story already covered is skipped, even when another site reports it under a different title.
- **No filler:** a day with nothing strong enough has no post, and a story with only a headline to go on is never used.
- **Fuller facts:** it reads the chosen article, not just the feed's one-line summary, when the site allows it.
- **Plain words:** technical terms must be explained on an "In plain words" slide, or the post is flagged.
- **Rerun any time:** a finished post is left alone, and a rejected post is replaced by another story.
- **Stale news is dropped:** daily posts not approved within `EXPIRE_DAYS` become `expired`.

### Commands

```
python -m ai_radar daily [--slot news|face-off|quantum] [--fixture PATH] [--no-ingest] [--provider P]
python -m ai_radar run [--mode auto|launch|comparison] [--fixture PATH] [--no-ingest] [--provider P]
python -m ai_radar posts [--status flagged]
python -m ai_radar approve 3 | reject 3
python -m ai_radar rerender 3          # after editing out/<post>/post.json
python -m ai_radar feeds-check
```

To run daily, see [docs/automation.md](docs/automation.md): GitHub makes the posts, you approve from your phone, and approved posts go to Instagram.

## Configuration

Feeds live in `feeds.yaml`. Everything else is an environment variable (see `.env.example`):
`POSTING_WEEK`, `EXPIRE_DAYS`, `LOOKBACK_DAYS` (how fresh a lead story must be), `COMPARE_WINDOW_DAYS`, `MAX_TRIAGE`, `MIN_SCORE`,
`BRAND_NAME`, `BRAND_HANDLE`.

## What the grounding check does and does not do

It extracts numbers that read as factual claims (decimals, percentages, currency, K/M/B suffixes, integers above 10;
years and small counts are ignored) from every slide, table cell and the caption, and requires each to appear in the
source items. It also flags hype words, emojis, unexplained technical terms, points over 30 words, and missing or unknown citations.

It **cannot** prove a post is true. A wrong claim that contains no number, or a number copied from the sources but
attached to the wrong product, will pass. That is why the review step exists and why every post lists its sources.

## Tests

```bash
python -m pytest
```

The tests cover the weekly plan and story choice, ingestion and dedupe, LLM output parsing, the Gemini request shape and retry behaviour, triage
robustness against malformed model output, comparison planning, the grounding check, rendering with extreme text,
the bounded revise loop, and a headless run of the Streamlit app.

## Status and known limits

- **Verified here:** the full pipeline end to end in mock mode, all tests, and the rendered output above.
- **Not verified here:** live feeds and a real model. The build environment could reach only the GitHub-hosted feeds,
  so the Gemini and Ollama clients are tested against mocked HTTP only, and most feed URLs in
  `feeds.yaml` have not been fetched. Run `feeds-check` first, then check the first real post carefully; prompt
  wording usually needs one round of tuning against a real model.
- Mock mode is rule-based, so its posts are plainer than a real model's.
- On your own computer nothing is posted. The GitHub workflows post only what you approve; that path is tested against
  stand-ins, not yet against a real Instagram account.
- Slide text is edited via `post.json` + `rerender`; the UI edits caption and hashtags.

## Ideas for next steps

Store engagement per post and feed it back into story scoring; add an LLM-as-judge pass on top of the mechanical check;
a Dockerfile and a scheduled run.

## Project layout

```
ai_radar/   ingest, triage, compare, draft, verify, render, graph, llm, db, cli
app.py      Streamlit review UI
feeds.yaml  sources
data/fixtures/  fictional demo stories
assets/fonts/   Inter (SIL OFL) so slides look the same on every machine
tests/      pytest suite
```
