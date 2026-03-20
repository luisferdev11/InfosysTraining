# Web Browser Agent — Architecture & System Design

## 1. Overview

The Web Browser Agent is an AI-powered system that reads, navigates, and reasons about live web content. Given a URL and a natural language question, it scrapes pages with a headless browser, indexes the content into a vector store, and generates answers using RAG (Retrieval-Augmented Generation).

**Core capabilities:**

- Scrape any URL including JavaScript-rendered SPAs
- Crawl deeper into a site following the most relevant links first
- Compare content across multiple websites
- Answer follow-up questions using previously scraped content
- Stop crawling early when enough information has been gathered

---

## 2. High-Level Architecture

```
                     +-------------------+
                     |    Gradio UI      |
                     |  (Chat Interface) |
                     +--------+----------+
                              |
                              | user query + settings
                              v
                     +--------+----------+
                     |   LangGraph       |
                     |   State Machine   |
                     +--------+----------+
                              |
          +-------------------+-------------------+
          |                   |                   |
          v                   v                   v
   +-----------+     +---------------+    +-------------+
   | Playwright |     | FAISS Vector  |    | Groq LLM    |
   | (Headless  |     | Store (RAG)   |    | (Llama 4)   |
   | Browser)   |     |               |    |             |
   +-----------+     +---------------+    +-------------+
```

The system is split into two files following separation of concerns:

| File | Responsibility |
|------|---------------|
| `web_browser_agent.py` | Graph definition, scraping, crawling, RAG, LLM calls |
| `app.py` | Gradio web interface, session management, user interaction |

---

## 3. LangGraph State Machine

The agent is implemented as a directed graph with conditional edges. Each node performs one step of the pipeline.

### Graph Topology

```
                    __start__
                        |
                        v
                  parse_request
                   /         \
          [has URLs]       [no URLs / follow-up]
                /                 \
               v                   \
          scrape_urls               |
           /       \                |
   [depth > 0]   [depth = 0]       |
         /             \            |
        v               \          |
  priority_crawl         |         |
        \                |        /
         \               |       /
          v              v      v
              generate_answer
                    |
                    v
                 __end__
```

**Dotted lines** = conditional edges (routing decisions made at runtime).

### Node Descriptions

| Node | Purpose | Key Decision |
|------|---------|-------------|
| `parse_request` | Extracts URLs from the message using regex. Detects intent: comparison, Q&A, or follow-up. No LLM call — pure string processing for speed. | Routes to `scrape_urls` if URLs found, or directly to `generate_answer` for follow-ups |
| `scrape_urls` | Launches async Playwright, scrapes all URLs in parallel, indexes content into FAISS | Routes to `priority_crawl` if depth > 0, otherwise to `generate_answer` |
| `priority_crawl` | Best-First Search crawler. Scrapes pages in parallel batches, indexes incrementally, stops early when sufficient content is found | Always routes to `generate_answer` |
| `generate_answer` | Retrieves relevant chunks from FAISS, selects the appropriate prompt (Q&A / comparison / follow-up), calls the LLM | Terminal node |

### State Schema

```
BrowserState:
  session_id    : str           # isolates vector stores between users
  query         : str           # raw user input
  clean_query   : str           # query with URLs stripped out
  urls          : list          # extracted URLs
  crawl_depth   : int           # user-selected depth (0-7)
  max_pages     : int           # cap on pages to crawl
  pages         : list (reducer)# accumulated scraped page data
  is_comparison : bool          # detected comparison intent
  request_type  : str           # "scrape" or "followup"
  answer        : str           # final generated response
```

The `pages` field uses LangGraph's `operator.add` reducer, so each node appends new pages without overwriting previous ones.

---

## 4. Crawling Strategy — Priority-Based Best-First Search

Traditional BFS visits all links at each depth level regardless of relevance. This agent uses a **priority queue** where each candidate link is scored by its relevance to the user's question.

### How It Works

```
1. Scrape seed URL(s)
2. Extract all <a href> links from scraped pages
3. Batch-encode all links + user query with sentence-transformers
4. Score each link: cosine_similarity(query_embedding, link_embedding)
5. Push scored links into a max-heap (priority queue)
6. Pop top-4 links, scrape them IN PARALLEL
7. Index new content, check early stopping condition
8. If not sufficient, score child links, push to heap
9. Repeat from step 6 until: sufficient OR max_pages reached OR heap empty
```

### Priority Scoring

Each candidate link is represented as `"{link_text} {url_path}"` and encoded with `all-MiniLM-L6-v2`. The cosine similarity with the query embedding determines priority.

**Example:** For query "science fiction books":

| Link | Score | Why |
|------|-------|-----|
| `/category/books/science-fiction_16/` "Science Fiction" | 0.677 | Direct match |
| `/category/books/fiction_10/` "Fiction" | 0.579 | Partial match |
| `/category/books/travel_2/` "Travel" | 0.471 | Low relevance |
| `/terms-of-use` "Terms" | 0.12 | Irrelevant — never crawled |

### Why Not BFS or A*?

| Strategy | Problem |
|----------|---------|
| **BFS** | Visits every link at each level. A site with 70 links per page at depth 2 = 4,900 pages. Wastes time on "Privacy Policy" and "Terms of Use". |
| **A*** | Requires a defined goal state. We don't know what the target page looks like — we're searching for *relevant content*, not a specific page. |
| **Best-First (ours)** | Always follows the most promising link next. Naturally skips irrelevant pages. With depth 6 and max_pages 20, it visits ~20 *relevant* pages instead of hundreds. |

---

## 5. Early Stopping

The agent checks after each batch of scraped pages whether it already has enough content to answer the question. This avoids unnecessary crawling.

### Mechanism

```
After each batch:
  1. Query FAISS: retrieve top-8 chunks for the user's question
  2. Check: are there >= 6 chunks with avg similarity score >= 0.35?
  3. If YES: stop crawling, proceed to answer generation
  4. If NO: continue with next batch
```

This is a **vector-based heuristic** — no LLM call needed, so it adds <1ms of overhead per check.

### Behavior Examples

| Query | Pages before stop | Max pages set | What happened |
|-------|------------------|---------------|--------------|
| "science fiction books" on books.toscrape.com | 12 | 20 | Found the sci-fi category page early, stopped |
| "tell me everything about this site" | 20 | 20 | Vague query, never reached threshold, used full budget |
| "pricing" on a SaaS site | 4 | 15 | Found the pricing page on first batch, stopped |

---

## 6. RAG Pipeline

Content goes through a chunking and retrieval pipeline before reaching the LLM.

```
Scraped page (up to 8000 chars)
         |
         v
RecursiveCharacterTextSplitter
  chunk_size=800, overlap=150
         |
         v
  sentence-transformers
  (all-MiniLM-L6-v2, 384-dim)
         |
         v
   FAISS IndexFlatIP
  (inner product / cosine sim)
         |
    at query time
         |
         v
  Top-12 chunks retrieved
         |
         v
    LLM prompt + query
         |
         v
      Answer
```

### Per-Session Isolation

Each user session gets its own FAISS index, keyed by `session_id`. This means:

- Concurrent users don't pollute each other's results
- Follow-up questions can reuse the same index without re-scraping
- Starting a "New Session" in the UI creates a fresh index

---

## 7. Async Parallel Scraping

The scraping layer uses **async Playwright** with `asyncio.gather()` to load multiple pages simultaneously.

### Concurrency Model

```
Batch 1:  [page_A] [page_B] [page_C] [page_D]  ← 4 tabs open at once
               |        |        |        |
               v        v        v        v
           (all load in parallel, ~3-5s total)
               |        |        |        |
               v        v        v        v
          Index → Check sufficiency → Continue?

Batch 2:  [page_E] [page_F] [page_G] [page_H]  ← next 4
               ...
```

**Without parallelism:** 10 pages x 3s each = 30s
**With parallelism (batches of 4):** 3 batches x 3s = 9s

An `asyncio.Semaphore(4)` prevents opening too many browser tabs, which would exhaust memory.

### Page Extraction Pipeline

For each page, Playwright:

1. Navigates to URL (`domcontentloaded`, timeout 15s)
2. Waits for network idle (timeout 5s, non-blocking)
3. Scrolls to bottom to trigger lazy content (500ms wait)
4. Collects all `<a href>` links with their text
5. Removes noise: `header, footer, nav, aside, script, style, [class*="cookie"], [class*="popup"]`
6. Extracts main content using priority selectors: `article > main > [role="main"] > .content > #content > body`
7. Filters links: same domain only, no file extensions (.pdf, .jpg, etc.)

---

## 8. Cross-Site Comparison

When the agent detects multiple URLs or comparison keywords ("compare", "vs", "versus", "differ"), it activates comparison mode.

```
User: "Compare https://siteA.com and https://siteB.com in terms of pricing"

parse_request:
  urls = ["https://siteA.com", "https://siteB.com"]
  is_comparison = True

scrape_urls:
  Scrapes both URLs in parallel (asyncio.gather)
  Both sites' content indexed in the same FAISS store

generate_answer:
  Retrieves chunks from BOTH sites
  Uses COMPARE_PROMPT (structured side-by-side table)
```

The vector store naturally handles multi-source retrieval — chunks from both sites compete on relevance, and the LLM sees source attribution for each chunk.

---

## 9. Follow-Up Questions

The agent supports multi-turn conversations within a session. When a user asks a question without any URL, `parse_request` detects it as a follow-up.

```
Turn 1: "Visit https://example.com and tell me about their services"
  → Scrapes, indexes, answers

Turn 2: "What about their pricing?"
  → No URL detected → request_type = "followup"
  → Skips scraping, goes straight to generate_answer
  → Retrieves from existing FAISS index
  → Uses FOLLOWUP_PROMPT
```

This works because:

- The FAISS index persists in memory for the session's lifetime
- `session_id` is preserved across turns via a hidden Gradio state variable
- The LangGraph checkpointer (MemorySaver) maintains graph state between invocations

---

## 10. System Components & Dependencies

```
+------------------------------------------------------------------+
|                        Web Browser Agent                          |
|                                                                   |
|  +------------------+  +------------------+  +-----------------+  |
|  |   LangGraph      |  |   Playwright     |  |   FAISS         |  |
|  |   (Orchestration)|  |   (Async)        |  |   (Vector DB)   |  |
|  |                  |  |                  |  |                 |  |
|  |  - StateGraph    |  |  - Chromium      |  |  - IndexFlatIP  |  |
|  |  - Conditional   |  |  - Headless      |  |  - Inner prod.  |  |
|  |    edges         |  |  - Semaphore(4)  |  |  - Per-session  |  |
|  +------------------+  +------------------+  +-----------------+  |
|                                                                   |
|  +------------------+  +------------------+  +-----------------+  |
|  | sentence-        |  |   Groq API       |  |   Gradio        |  |
|  | transformers     |  |   (LLM)          |  |   (Frontend)    |  |
|  |                  |  |                  |  |                 |  |
|  | - all-MiniLM-L6  |  |  - Llama 4       |  |  - Blocks UI    |  |
|  | - 384-dim embeds |  |  - 4096 tokens   |  |  - Session mgmt |  |
|  | - Batch encode   |  |  - ChatGroq      |  |  - Sliders      |  |
|  +------------------+  +------------------+  +-----------------+  |
+------------------------------------------------------------------+
```

---

## 11. Performance Optimizations

| Optimization | Impact | How |
|-------------|--------|-----|
| **Batch link scoring** | ~80% faster crawl decisions | Encode all links in one `model.encode()` call instead of one per link |
| **Async parallel scraping** | ~3x faster page loading | `asyncio.gather()` with semaphore, 4 pages load simultaneously |
| **Early stopping** | Saves 30-50% of crawl time | FAISS sufficiency check after each batch, no LLM call needed |
| **Reduced timeouts** | ~2s saved per page | goto: 15s, networkidle: 5s, scroll: 500ms |
| **Incremental indexing** | Enables early stopping | Pages indexed per-batch during crawl, not after |

### Benchmark: 11 pages (1 seed + 10 crawled)

| Version | Time |
|---------|------|
| Sequential sync + per-link scoring | ~90s |
| Batch scoring + persistent browser | ~22s |
| Async parallel + early stopping | ~18s |

---

## 12. Configuration

All configuration is through environment variables (`.env` file) and frontend sliders:

| Parameter | Source | Default | Description |
|-----------|--------|---------|-------------|
| `GROQ_API_KEY` | `.env` | — | Groq API authentication |
| `LLM_MODEL` | `.env` | `llama-4-scout-17b-16e-instruct` | LLM model identifier |
| Crawl Depth | UI slider | 0 | How deep to follow links (0-7) |
| Max Pages | UI slider | 10 | Cap on total pages crawled |
| `_MAX_CONCURRENT` | Code constant | 4 | Parallel browser tabs |
| Sufficiency threshold | Code constant | 6 chunks, avg score >= 0.35 | When to stop crawling early |

---

## 13. Limitations & Future Work

**Current limitations:**

- **No external search** — Only scrapes URLs the user provides. Does not discover related sites.
- **In-memory vector store** — FAISS index is lost when the server restarts. Sessions don't persist across restarts.
- **Single-domain crawling** — The crawler stays within the seed URL's domain. Cross-domain link following is filtered out.
- **No authentication** — Cannot scrape pages behind login walls.
- **Content truncation** — Pages are capped at 8000 chars to keep embeddings manageable.

**Potential improvements:**

- Add web search integration (Tavily/DuckDuckGo) to discover related sources automatically
- Persist FAISS indices to disk for session recovery
- Add authentication support (cookies/headers) for gated content
- Stream LLM responses to the UI for perceived speed improvement
- Add a "sources" panel showing which pages were scraped and their relevance scores
