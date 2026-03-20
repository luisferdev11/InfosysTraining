# Humanized Research Paper Generator — Architecture & System Design

## 1. Overview

The Paper Generator is an AI agent that produces full-length JCR-style academic research papers from a single topic input. It researches across multiple academic sources, writes each section with RAG-grounded citations, then passes the draft through a multi-stage humanization pipeline designed to defeat AI content detectors.

**Core capabilities:**

- Generates structured research plans with LLM + structured output
- Parallel research across ArXiv, Web (Tavily), and Wikipedia
- RAG-grounded section writing with globally consistent citation numbering
- Two-pass humanization pipeline (rewrite + polish) with escalating temperature
- Programmatic citation restoration as a safety net
- Human-in-the-loop review at plan and draft stages
- Optional PDF upload for user-provided source material

---

## 2. High-Level Architecture

```
                    +--------------------+
                    |     Gradio UI      |
                    | (Form Interface)   |
                    +--------+-----------+
                             |
                  topic + PDFs + feedback
                             |
                             v
                    +--------+-----------+
                    |    LangGraph       |
                    |   State Machine    |
                    |  (14 nodes, 2 HITL |
                    |   interrupt points)|
                    +--------+-----------+
                             |
         +-------------------+-------------------+
         |                   |                   |
         v                   v                   v
  +------------+    +---------------+    +-------------+
  | Data       |    | FAISS Vector  |    | Groq LLM    |
  | Sources    |    | Store (RAG)   |    | (Llama 4)   |
  |            |    |               |    |             |
  | - ArXiv    |    | - Per-session |    | - Planning  |
  | - Tavily   |    | - 384-dim     |    | - Writing   |
  | - Wikipedia|    | - Chunked     |    | - Humanizing|
  | - User PDFs|    |               |    | - Polishing |
  +------------+    +---------------+    +-------------+
```

**File structure:**

| File | Responsibility |
|------|---------------|
| `paper_generator_agent.py` | Graph, nodes, prompts, RAG, citation logic |
| `app.py` | Gradio UI, session management, HITL interaction |

---

## 3. LangGraph State Machine

The graph has 14 nodes organized into four phases: Planning, Research, Writing, and Humanization. Two interrupt points enable human review.

### Graph Topology

```
                         __start__
                             |
                             v
                       plan_research <─────────────────┐
                             |                         |
                             v                         |
                      ingest_documents                 |
                             |                         |
                             v                         |
                     [human_feedback] ── (revise) ─────┘
                             |
                         (approve)
                             |
                             v
                       start_research
                      /      |      \
                     v       v       v
              search_   search_  search_
              arxiv     web      wikipedia
                      \  |  /
                       v v v
                    index_sources
                         |
                    (Send x 7)
                   /  /  |  \  \
                  v  v   v   v  v
              write_jcr_section (x7 parallel)
                  \  \   |   /  /
                   v  v  v  v  v
                   assemble_draft
                         |
                         v
                   humanize_paper <─────────────────┐
                         |                          |
                         v                          |
                    polish_paper                    |
                         |                          |
                         v                          |
                    [human_review] ── (revise) ─────┘
                         |
                     (approve)
                         |
                         v
                   finalize_paper
                         |
                         v
                      __end__
```

`[brackets]` = interrupt points (human-in-the-loop)
`(Send x 7)` = LangGraph's `Send()` API for dynamic fan-out

### Phase Breakdown

| Phase | Nodes | What happens |
|-------|-------|-------------|
| **Planning** | `plan_research`, `ingest_documents`, `human_feedback` | LLM generates a structured plan (title, 7 sections, search queries) using Pydantic structured output. User PDFs are chunked and indexed. Human reviews/revises the plan. |
| **Research** | `start_research`, `search_arxiv`, `search_web`, `search_wikipedia`, `index_sources` | Three search nodes run in parallel (fan-out from `start_research`). Results converge at `index_sources` where all content is chunked and embedded into FAISS. |
| **Writing** | `initiate_writing`, `write_jcr_section` (x7), `assemble_draft` | `Send()` dispatches one writer per section — all 7 run in parallel. Each retrieves relevant chunks via RAG, writes with citations. `assemble_draft` sorts by plan order and remaps citations to global numbering. |
| **Humanization** | `humanize_paper`, `polish_paper`, `human_review`, `finalize_paper` | Two-pass rewriting pipeline with escalating temperature. Human reviews the draft. `finalize_paper` appends the references section. |

### State Schema

```
PaperState:
  topic               : str            # user's research topic
  session_id          : str            # isolates vector stores
  uploaded_doc_paths  : list           # paths to user-uploaded PDFs
  research_plan       : dict           # structured plan from LLM
  raw_sources         : list (reducer) # accumulated source documents
  section_drafts      : list (reducer) # per-section content + source mappings
  global_references   : list           # ordered deduplicated source labels
  draft               : str            # assembled raw paper
  humanized_draft     : str            # after humanization passes
  plan_feedback       : str            # user feedback on the plan
  draft_feedback      : str            # user feedback on the draft
  final_paper         : str            # complete paper with references
```

Fields with `(reducer)` use `operator.add` — each node appends without overwriting.

Separate `plan_feedback` and `draft_feedback` fields prevent feedback from one HITL stage leaking into the other.

---

## 4. Research Pipeline — Parallel Multi-Source Collection

Three research nodes execute in parallel, each targeting a different source type:

```
                    start_research
                   /       |       \
                  v        v        v
          search_arxiv  search_web  search_wikipedia
          (4 queries    (2 queries  (2 queries
           x 4 docs)    x 2 results) x 2 docs)
                  \        |        /
                   v       v       v
                     index_sources
                   (chunk + embed)
```

### Source Configuration

| Source | Queries | Docs/query | Content cap | Purpose |
|--------|---------|-----------|-------------|---------|
| **ArXiv** | 4 | 4 | 5000 chars | Peer-reviewed academic papers — primary source |
| **Tavily (Web)** | 2 | 2 | Full snippet | Recent web content, news, reports |
| **Wikipedia** | 2 | 2 | 3000 chars | Background context, definitions |
| **User PDFs** | N/A | All pages | 1000-char chunks | User-provided reference material |

### Why ArXiv is Prioritized

ArXiv gets more queries (4) and more docs per query (4) than Web (2x2) or Wikipedia (2x2). This ensures the paper is grounded in academic sources. Web results are kept minimal to avoid diluting academic rigor.

### Chunking Strategy in `index_sources`

Long texts (ArXiv papers at 5000 chars, Wikipedia at 3000 chars) are split into ~800-char chunks before embedding. This is critical because:

- `all-MiniLM-L6-v2` produces better embeddings for short focused passages
- Short web snippets were unfairly outscoring long ArXiv papers in retrieval
- After chunking, all sources compete on equal footing in FAISS

```
ArXiv paper (5000 chars)
    → split into ~6 chunks of 800 chars
    → each chunk embedded independently
    → competes fairly against a 200-char web snippet
```

---

## 5. Parallel Section Writing via Send()

LangGraph's `Send()` API enables dynamic fan-out — one writer node is spawned per section, all running in parallel.

### Dispatch Mechanism

```python
# initiate_writing returns a list of Send() objects
return [
    Send("write_jcr_section", {
        "section_name": "Introduction",
        "plan_order": 1,
        ...
    }),
    Send("write_jcr_section", {
        "section_name": "Literature Review",
        "plan_order": 2,
        ...
    }),
    # ... one per section (typically 7)
]
```

Each writer:

1. Constructs a query: `"{topic} {section_name} {section_description}"`
2. Retrieves top-10 chunks from FAISS
3. Formats sources as numbered context: `[1] Source\nContent`
4. Calls the LLM with section-specific prompts and length targets
5. Returns the section text + ordered source list for citation remapping

### Section-Specific Length Targets

| Section | Word count | Rationale |
|---------|-----------|-----------|
| Abstract | 250-350 | Concise overview |
| Introduction, Conclusion | 1000-1400 | Framing and synthesis |
| Literature Review, Discussion | 1400-1800 | Deepest analysis sections |
| Methodology, Results | 1200-1600 | Detailed evidence |

---

## 6. Global Citation System

Each section writer numbers its retrieved sources locally starting at [1]. But section A's [1] is a different source than section B's [1]. The citation system resolves this.

### The Problem

```
Section "Introduction":    [1]=ArXiv:Smith, [2]=Web:example.com
Section "Literature Review": [1]=Wikipedia:ML, [2]=ArXiv:Smith
                                     ↑
                              [1] means different things!
```

### The Solution — Three-Stage Pipeline

```
Stage 1: Build global source map (assemble_draft)
  All sources across all sections → deduplicated ordered list
  ArXiv:Smith → [1], Web:example.com → [2], Wikipedia:ML → [3]

Stage 2: Remap local → global (assemble_draft)
  Two-pass replacement to avoid collisions:
    Pass 1: [N] → __CITE_N__ (placeholder)
    Pass 2: __CITE_N__ → [global_number]

  Introduction: [1]→__CITE_1__→[1], [2]→__CITE_2__→[2]  (happened to match)
  Lit Review:   [1]→__CITE_1__→[3], [2]→__CITE_2__→[1]  (remapped!)

Stage 3: Verify after humanization (_restore_lost_citations)
  Compare citation sets: original vs. rewritten
  For each lost [N]:
    Find the original sentence that had [N]
    Find the most similar sentence in the rewritten text (word overlap)
    Re-inject [N] into that sentence
```

### Why Two-Pass Replacement?

Direct replacement causes collisions:

```
BAD:  Replace [1]→[3], then [2]→[1] ... but the "new [1]" gets caught
      by a later replacement if there is one.

GOOD: [1]→__CITE_1__, [2]→__CITE_2__ (safe placeholders)
      __CITE_1__→[3], __CITE_2__→[1] (no collisions possible)
```

---

## 7. Humanization Pipeline — Defeating AI Detectors

The paper passes through three layers of humanization, each targeting a different detection signal.

```
Raw draft (from section writers)
         |
         v
  ┌──────────────────┐
  │  humanize_paper   │  temperature=0.9
  │  (Section-by-     │  Focus: BURSTINESS + IMPERFECTIONS
  │   section rewrite)│  One LLM call per section
  └────────┬─────────┘
           |
           v
  ┌──────────────────┐
  │  polish_paper     │  temperature=1.0
  │  (Full-paper      │  Focus: PERPLEXITY VARIATION + LEXICAL DIVERSITY
  │   single pass)    │  One LLM call for entire paper
  └────────┬─────────┘
           |
           v
  ┌──────────────────┐
  │  citation restore │  Programmatic (no LLM)
  │  (after each pass)│  Detects + re-injects any lost [N] citations
  └──────────────────┘
```

### What Each Pass Targets

| Detection Signal | Pass 1 (Humanizer) | Pass 2 (Polisher) |
|-----------------|-------------------|-------------------|
| **Uniform sentence length** | Injects burstiness: 20% sentences <10 words, 15% >30 words | Finds 3+ same-length sentences, rewrites middle one |
| **Predictable structure** | Short paragraphs, "And"/"But" starters, rhetorical questions | Rewrites all "The/This/In/It" paragraph openers |
| **Robotic transitions** | Banned phrase list in original prompt | Kills "Furthermore/Moreover/Additionally" |
| **Uniform register** | Mixes plain-spoken + dense technical | Injects unexpected word choices, metaphors |
| **AI marker words** | — | Replaces 12 categories of overused words with varied synonyms |
| **Uniform perplexity** | Hedging phrases, informal asides | Introduces perplexity spikes and dips |
| **Too-perfect polish** | Em-dash interruptions, parenthetical opinions | Never uses same synonym twice consecutively |

### Why Escalating Temperature?

```
Section writer:  temperature = default (~0.7)  → coherent, structured
Humanizer:       temperature = 0.9             → varied but controlled
Polisher:        temperature = 1.0             → maximum lexical unpredictability
```

Lower temperatures produce more predictable text (easy for detectors). Each pass adds more randomness. The polisher at 1.0 introduces the most surprising word choices — exactly what real human writing looks like.

### Citation Safety Net

LLMs sometimes drop `[N]` citations during rewriting despite instructions. The `_restore_lost_citations` function runs after each pass:

```
1. Extract all [N] from original → {1, 3, 5, 7, 12}
2. Extract all [N] from rewritten → {1, 5, 7, 12}
3. Lost = {3}
4. Find original sentence containing [3]
5. Find most similar sentence in rewritten text (by word overlap)
6. Insert [3] into that sentence
```

This is a programmatic guarantee — no LLM needed, runs in <1ms.

---

## 8. Human-in-the-Loop Design

Two interrupt points pause the graph and wait for user input:

```
Plan Review:
  plan_research → ingest_documents → [INTERRUPT: human_feedback]
    → "approve" → proceed to research
    → "add more sections" → loop back to plan_research (with feedback)

Draft Review:
  polish_paper → [INTERRUPT: human_review]
    → "approve" → proceed to finalize_paper
    → "make the intro stronger" → loop back to humanize_paper (with feedback)
```

### Implementation

- LangGraph's `interrupt_before` parameter halts execution before the interrupt node
- The Gradio UI polls `graph.get_state(config).next` to detect which interrupt is active
- User feedback is injected via `graph.update_state(config, {"plan_feedback": value})`
- Resuming calls `graph.invoke(None, config)` to continue from the interrupt point
- Routing functions (`route_feedback`, `route_review`) check the feedback value to decide whether to loop or proceed

### Feedback Isolation

Earlier versions used a single `human_feedback` field for both stages. This caused plan-revision feedback (e.g., "add more sections") to leak into the humanizer's revision notes. Now separate fields prevent cross-contamination:

```
plan_feedback  → read only by route_feedback + plan_research
draft_feedback → read only by route_review + humanize_paper + polish_paper
```

---

## 9. RAG Pipeline

```
Sources (ArXiv + Web + Wikipedia + PDFs)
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
    (cosine similarity via inner product)
              |
        at write time
              |
              v
    Top-10 chunks per section
    (query = "topic + section_name + description")
              |
              v
    Formatted as numbered context:
    [1] Source: ArXiv:Smith
    Content chunk here...
```

### Per-Session Isolation

The FAISS index is keyed by `session_id` (which equals the Gradio `thread_id`). Concurrent users get isolated indices. This also prevents index corruption when one user is in the research phase while another is writing.

---

## 10. System Components & Dependencies

```
+------------------------------------------------------------------+
|                  Paper Generator Agent                            |
|                                                                   |
|  +------------------+  +------------------+  +-----------------+  |
|  |   LangGraph      |  |   Data Loaders   |  |   FAISS         |  |
|  |   (Orchestration)|  |   (Research)     |  |   (Vector DB)   |  |
|  |                  |  |                  |  |                 |  |
|  |  - StateGraph    |  |  - ArxivLoader   |  |  - IndexFlatIP  |  |
|  |  - Send() fanout |  |  - TavilySearch  |  |  - Per-session  |  |
|  |  - interrupt_    |  |  - WikipediaLoader|  |  - 384-dim      |  |
|  |    before (HITL) |  |  - PyPDFLoader   |  |                 |  |
|  +------------------+  +------------------+  +-----------------+  |
|                                                                   |
|  +------------------+  +------------------+  +-----------------+  |
|  | sentence-        |  |   Groq API       |  |   Gradio        |  |
|  | transformers     |  |   (LLM)          |  |   (Frontend)    |  |
|  |                  |  |                  |  |                 |  |
|  | - all-MiniLM-L6  |  |  - Llama 4       |  |  - Blocks UI    |  |
|  | - Batch encode   |  |  - 8192 tokens   |  |  - HITL review  |  |
|  | - Chunking       |  |  - 3 temp levels |  |  - PDF upload   |  |
|  +------------------+  +------------------+  +-----------------+  |
+------------------------------------------------------------------+
```

---

## 11. Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| **Pydantic structured output for planning** | Forces the LLM to produce a valid JSON plan with exactly the right fields. No parsing needed. |
| **Send() instead of fixed parallel edges** | Sections are dynamic (the plan determines how many). Send() dispatches one writer per section at runtime. |
| **Separate SectionWriterState** | Section writers need a minimal state (name, description, topic). Using the full PaperState would be wasteful. |
| **Two-pass placeholder citation remapping** | Direct [N]→[M] replacement causes collisions. The __CITE_N__ intermediate avoids this. |
| **Programmatic citation restoration** | LLMs cannot reliably preserve citations despite explicit instructions. Code-level verification is the only guarantee. |
| **Chunking long sources before embedding** | 5000-char ArXiv papers embed poorly as monoliths. 800-char chunks score correctly against short web snippets. |
| **Escalating temperature across passes** | Each humanization pass adds more randomness. The final pass at temp=1.0 produces the most "human" word choices. |
| **max_tokens=8192 on all LLM calls** | Default limits (1024-2048) silently truncated long sections. Explicit max_tokens prevents this. |

---

## 12. Configuration

| Parameter | Source | Default | Description |
|-----------|--------|---------|-------------|
| `GROQ_API_KEY` | `.env` | — | Groq API authentication |
| `TAVILY_API_KEY` | `.env` | — | Tavily web search authentication |
| `LLM_MODEL` | `.env` | `llama-4-scout-17b-16e-instruct` | LLM model identifier |
| Chunk size | Code | 800 chars | Text splitter chunk size for indexing |
| Retrieval k | Code | 10 per section | Number of chunks retrieved per section writer |
| Humanizer temp | Code | 0.9 | Temperature for pass 1 |
| Polisher temp | Code | 1.0 | Temperature for pass 2 |
| Max tokens | Code | 8192 | LLM output limit |

---

## 13. Limitations & Future Work

**Current limitations:**

- **Sequential humanization** — Each section is humanized one by one (7 LLM calls). Could be parallelized with Send().
- **In-memory vector store** — FAISS index lost on restart. No session persistence.
- **Citation-reference mismatch risk** — The humanizer/polisher may rephrase text around citations, making the reference contextually wrong even if the number is correct.
- **Fixed section structure** — Always produces 7 JCR sections. Cannot generate shorter formats (blog posts, summaries).
- **No iterative source quality check** — The agent doesn't verify if retrieved sources are actually relevant to the section before writing.

**Potential improvements:**

- Parallelize humanization with Send() (same pattern as section writing)
- Add a source quality gate before writing (retrieve → LLM judges relevance → re-retrieve if poor)
- Support multiple output formats (JCR paper, literature review, technical report)
- Add LangSmith tracing for debugging prompt quality across runs
- Persist FAISS to disk with session recovery for long-running paper generation
