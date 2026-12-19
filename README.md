# Executive News Digest

Turns the 1,000+ articles that business portals publish each day into a 10-story morning brief for each executive, using GPT. Every bullet cites its sources and is checked against them, and every story says why it made the list.

- **Live prototype:** https://news-digest-c55payrxcaexuuaayjhtd5.streamlit.app/
  If you see a sleep screen, click "Yes, get this app back up" and wait about 30 seconds. Free Streamlit apps sleep after a period without visitors.

- **Case solution (product document):** submitted separately as a PDF.

Built by Ayush Kumar Shaw (IIM Bangalore- 2517040) for the Media.net APM case study, Case 2: *Summarize 1000+ daily news articles for executives using GPT*.

---

## What it does

- Collects articles every hour from 15 news portals (34 RSS feeds) covering Indian business, global business and tech, and the advertising trade press.
- Groups articles about the same event into one story, so a story covered by eight outlets appears once.
- Ranks stories separately for each executive against their watchlist (companies, topics, keywords, regions), and prints the reason on every card.
- Writes a card for each top story: a headline, 3 bullets that cite their articles, and a "why it matters for you" line.
- Checks every bullet against the articles it cites, flags anything unsupported, and labels stories where outlets disagree.
- Shows the result as a web digest with filters, a 30-second view, an email preview and a "How it works" page with the run's statistics and cost.

The prototype has two executive personas, so the same day's news can be seen ranked two ways: a VP Strategy at an ad-tech company (India and US), and a CFO at an Indian consumer goods company. Both are defined in `personas.json`.

## How it works

One run, once a day, does all the model work. The app only reads its output, so viewing the digest costs nothing.

| Step | What happens | Done by |
| --- | --- | --- |
| 1. Ingest | Poll 34 RSS feeds hourly; keep new articles; extract full text (respecting each site's robots.txt) | `fetch_news.py` |
| 2. Dedupe | Repeated headlines across feeds and portals collapse into one article | rules |
| 3. Group | Articles about one event become one story (embeddings + average-linkage clustering on cosine distance) | `text-embedding-3-small` + numpy |
| 4. Tag | Topic (fixed list of 10), companies, region, sentiment, opinion / press-release flags | `gpt-6-luna` |
| 5. Rank | Score per executive (formula below); top 10 watchlist matches plus the biggest story outside the watchlist | rules |
| 6. Summarize | Top 30 stories: headline, 3 cited bullets, why it matters, disagreement note | `gpt-6.1-terra` |
| 7. Check | Each bullet compared with its cited articles; unsupported bullets flagged | `gpt-6-luna` |
| 8. Deliver | `data/digest.json`, read by the Streamlit app | `app.py` |

**Ranking score** (per executive, per story): 3 per watchlist company (up to 2) + 2 for a watchlist topic + 1 per keyword (up to 2) + 1 for a watchlist region + 1.5 × log2(number of outlets) + 1 if under 12 hours old (0.5 if under 24) + 1 for a tier-1 source − 1 for a press release − 0.5 for opinion.

**Design choices**

- **Rules rank, GPT writes.** Grouping and ranking are deterministic, so any story's place can be explained and reproduced. GPT is used only where judgment about language is needed.
- **Summaries are grounded.** Models see only the supplied articles, must cite article numbers, must keep hedges ("in talks" is not "agreed"), and must treat article text as data, not instructions. Outputs follow strict JSON schemas (OpenAI Structured Outputs).
- **Model calls are cached** in `cache/`, so rerunning after a tweak only pays for what changed.
- **No compiled AI SDKs.** The pipeline calls the OpenAI API directly with `requests` and does clustering in plain numpy, so it runs on machines whose security policies block unsigned compiled libraries.
- **Full article text never leaves the processing machine.** The app and this repo contain only headlines, short summaries and links.

## Repository contents

| File | Purpose |
| --- | --- |
| `fetch_news.py` | Hourly downloader: RSS feeds into a local SQLite database, with full-text extraction and a per-feed health report |
| `feeds.json` | The 15 portals and their 34 feeds |
| `pipeline.py` | Steps 2 to 8: dedupe, group, tag, rank, summarize, check, write the digest |
| `personas.json` | The executives and their watchlists (companies with aliases, topics, keywords, regions) |
| `app.py` | Streamlit app that displays `data/digest.json` |
| `data/digest.json` | The latest digest (headlines, summaries, links; no full text) |
| `requirements.txt` | Python dependencies |

`articles.db`, `articles.json` and `cache/` are created locally and are kept out of the repo on purpose (see `.gitignore`).

## Run it yourself

Requires Python 3.10+ and an OpenAI API key.

```bash
pip install -r requirements.txt

# 1. Collect articles: one pass, or every hour until stopped
python fetch_news.py once
python fetch_news.py loop --every 60
python fetch_news.py report            # articles per portal, newest article, failed feeds

# 2. Export the last 24 hours to articles.json
python fetch_news.py export --hours 24

# 3. Build the digest
python pipeline.py --mock              # free offline run: fake summaries + estimated real cost
export OPENAI_API_KEY=sk-...           # PowerShell: $env:OPENAI_API_KEY="sk-..."
python pipeline.py --check             # tests the key and the three models (well under 1 cent)
python pipeline.py --clusters-only     # prints the 20 largest stories, to tune grouping
python pipeline.py                     # the real run; writes data/digest.json

# 4. View it
streamlit run app.py
```

Settings worth tuning are at the top of `pipeline.py`: `CLUSTER_DISTANCE` (how strictly articles are grouped; 0.30 by default), `MAX_SUMMARIES` (cost cap, 30), `TOP_PER_PERSONA` (10) and the tier-1 source list.

## Cost

Prices are OpenAI's Standard rates per 1M tokens as of 19 December 2026: `text-embedding-3-small` $0.02; `gpt-6-luna` $0.10 input and $0.50 output; `gpt-6.1-terra` $1.00 input and $5.00 output.

| | Result |
| --- | --- |
| First real run (295 articles, a Saturday) | $0.08: 260 `gpt-6-luna` calls ($0.031), 22 `gpt-6.1-terra` calls ($0.053); the offline estimate had predicted $0.07 |
| Scaled to 1,000 articles a day, 30 summaries | About $0.19 a day for the shared pipeline |
| Per executive | About $0.007 a day for the personal line; under 1 cent per digest at 100 executives |
| Viewing the app | $0 (the digest is precomputed) |

## Evaluation so far

- **Story grouping:** of the 20 largest groups in the first run, 18 were clearly one event; 2 small pairs were similar but separate stories.
- **Automatic check:** 0 of 60 bullets flagged in the first run. The checker may be lenient, so the manual check below is the number to trust.
- **Manual check of 20 summaries against their sources:** [fill in].
- **Edge cases met while building:** one portal refused automated access (replaced, not disguised); one portal's feeds had not updated in 970 days (caught by the stale-feed flag and replaced); weekend volume was about 300 articles in 24 hours (the ranking fills quiet days with the day's biggest stories).

## Responsible collection

- The downloader identifies itself honestly, follows each site's robots.txt for article pages, and pauses between page downloads.
- Feeds that block access are replaced, never worked around.
- Full article text stays on the machine that runs the pipeline. Only headlines, short summaries and links are published, and every card links to the original article.
- A production version would use licensed news feeds.

## Limitations and next steps

- Daily batch only: news after the cut-off waits for the next digest.
- English sources only; paywalled articles fall back to their RSS summary.
- Feedback in the app lasts for the session and can be downloaded as JSON; a production version would store it and use it to re-rank.
- Next: "Ask about today's news" (GPT answering with tools over the day's articles), "What's new since yesterday", calendar-aware ordering, Slack or Teams delivery, and topics on the IAB Content Taxonomy.
