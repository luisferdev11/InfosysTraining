"""
Web Browser Agent

LangGraph-based agent that scrapes and crawls websites to answer questions.
Features: async Playwright scraping with parallel page loads, priority-based
BFS crawling, RAG over scraped content, cross-site comparison, follow-up
questions via session persistence.
"""

import os
import re
import heapq
import asyncio
import operator
import numpy as np
from typing import Annotated, Optional
from typing_extensions import TypedDict
from urllib.parse import urljoin, urlparse

from dotenv import load_dotenv
from playwright.async_api import async_playwright

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.graph import END, START, StateGraph

import faiss
from sentence_transformers import SentenceTransformer

load_dotenv()

# -- LLM ---------------------------------------------------------------------

llm = ChatGroq(
    model_name=os.getenv("LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
    max_tokens=4096,
)

# -- Embeddings & Vector Store (per-session) ----------------------------------

_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
_EMBEDDING_DIM = 384

_stores: dict = {}


def _reset_vector_store(session_id: str):
    _stores.pop(session_id, None)


def _add_to_vector_store(session_id: str, texts: list, sources: list):
    if not texts:
        return
    store = _stores.get(session_id, {"index": None, "metadata": []})
    vectors = _embedding_model.encode(texts, normalize_embeddings=True).astype(np.float32)
    if store["index"] is None:
        store["index"] = faiss.IndexFlatIP(_EMBEDDING_DIM)
    store["index"].add(vectors)
    for text, source in zip(texts, sources):
        store["metadata"].append({"content": text, "source": source})
    _stores[session_id] = store


def _retrieve(session_id: str, query: str, k: int = 8) -> list:
    store = _stores.get(session_id)
    if store is None or store["index"] is None or store["index"].ntotal == 0:
        return []
    vec = _embedding_model.encode([query], normalize_embeddings=True).astype(np.float32)
    k = min(k, store["index"].ntotal)
    scores, indices = store["index"].search(vec, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            item = dict(store["metadata"][idx])
            item["score"] = float(scores[0][i])
            results.append(item)
    return results


def _score_links_batch(links: list, query: str) -> list:
    """Score all candidate links in a single batched encode call."""
    if not links:
        return []

    link_reprs = [
        f"{link['text']} {urlparse(link['url']).path.replace('/', ' ')}"
        for link in links
    ]

    all_texts = [query] + link_reprs
    all_vecs = _embedding_model.encode(all_texts, normalize_embeddings=True).astype(np.float32)

    query_vec = all_vecs[0]
    link_vecs = all_vecs[1:]
    scores = link_vecs @ query_vec

    return [(float(scores[i]), links[i]) for i in range(len(links))]


# -- Async Playwright Scraping ------------------------------------------------

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# Max concurrent pages open at once
_MAX_CONCURRENT = 4


async def _scrape_single_async(context, url: str, semaphore: asyncio.Semaphore) -> Optional[dict]:
    """Scrape a single page using an existing async browser context."""
    async with semaphore:
        page = None
        try:
            page = await context.new_page()
            await page.goto(url, timeout=15000, wait_until="domcontentloaded")

            try:
                await page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass

            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(500)

            title = await page.title() or ""

            links_raw = await page.eval_on_selector_all(
                "a[href]",
                """els => els.map(e => ({
                    href: e.href,
                    text: (e.innerText || '').trim().substring(0, 100)
                }))"""
            )

            await page.evaluate("""
                document.querySelectorAll(
                    'header, footer, nav, aside, script, style, noscript, iframe, '
                    + 'form, [class*="cookie"], [class*="popup"], [class*="modal"], '
                    + '[id*="modal"], [class*="sidebar"], [class*="menu"]'
                ).forEach(e => e.remove());
            """)

            content = await page.evaluate("""
                (() => {
                    const sels = ['article', 'main', '[role="main"]', '.content', '#content', 'body'];
                    for (const s of sels) {
                        const el = document.querySelector(s);
                        if (el && el.innerText && el.innerText.trim().length > 100)
                            return el.innerText;
                    }
                    return document.body.innerText;
                })()
            """)

            await page.close()
            page = None

            if not content or len(content.strip()) < 50:
                return None

            parsed_base = urlparse(url)
            base_domain = parsed_base.netloc
            links = []
            seen_links = set()

            for item in links_raw:
                href = item.get("href", "")
                text = item.get("text", "")
                if not href or href.startswith("javascript:"):
                    continue

                absolute = urljoin(url, href).split("#")[0].rstrip("/")
                parsed = urlparse(absolute)

                if parsed.netloc and parsed.netloc != base_domain:
                    continue
                if any(absolute.lower().endswith(ext) for ext in
                       [".pdf", ".jpg", ".png", ".zip", ".mp4", ".css", ".js", ".svg"]):
                    continue

                if absolute not in seen_links:
                    seen_links.add(absolute)
                    links.append({"url": absolute, "text": text})

            return {
                "url": url,
                "title": title,
                "content": content[:8000],
                "links": links,
            }

        except Exception as e:
            print(f"  Error scraping {url}: {e}")
            if page:
                try:
                    await page.close()
                except Exception:
                    pass
            return None


async def _scrape_urls_async(urls: list) -> list:
    """Scrape multiple URLs in parallel with async Playwright."""
    if not urls:
        return []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=_USER_AGENT)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT)

        tasks = [_scrape_single_async(context, url, semaphore) for url in urls]
        results_raw = await asyncio.gather(*tasks)

        await browser.close()

    results = []
    for page_data in results_raw:
        if page_data:
            results.append(page_data)
            print(f"  Scraped: {page_data['url']} ({len(page_data['content'])} chars, {len(page_data['links'])} links)")

    return results


def _check_sufficiency(session_id: str, query: str, min_chunks: int = 6, min_avg_score: float = 0.35) -> bool:
    """Check if the vector store already has enough high-quality content to answer."""
    results = _retrieve(session_id, query, k=8)
    if len(results) < min_chunks:
        return False
    top_scores = [r["score"] for r in results[:min_chunks]]
    avg = sum(top_scores) / len(top_scores)
    return avg >= min_avg_score


async def _priority_crawl_async(seed_pages: list, query: str, max_depth: int,
                                 max_pages: int, visited: set,
                                 session_id: str = "default") -> list:
    """Priority-based BFS crawl with parallel batch scraping and early stopping."""
    counter = 0
    heap = []
    results = []

    # Batch-score all seed links
    all_seed_links = [
        link for page_data in seed_pages
        for link in page_data.get("links", [])
        if link["url"] not in visited
    ]

    scored = _score_links_batch(all_seed_links, query)
    for score, link in scored:
        heapq.heappush(heap, (-score, counter, link["url"], 1))
        counter += 1

    if not heap:
        return results

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=_USER_AGENT)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT)
        pages_crawled = 0

        while heap and pages_crawled < max_pages:
            # Pop a batch of top-priority URLs
            batch = []
            while heap and len(batch) < _MAX_CONCURRENT and (pages_crawled + len(batch)) < max_pages:
                neg_score, _, url, depth = heapq.heappop(heap)
                if url in visited or depth > max_depth:
                    continue
                visited.add(url)
                relevance = -neg_score
                print(f"  Crawling [depth={depth}, relevance={relevance:.3f}]: {url}")
                batch.append((url, depth))

            if not batch:
                break

            # Scrape the entire batch in parallel
            tasks = [_scrape_single_async(context, url, semaphore) for url, _ in batch]
            batch_results = await asyncio.gather(*tasks)

            # Process results and enqueue children
            batch_pages = []
            all_new_links = []
            for page_data, (_, depth) in zip(batch_results, batch):
                if page_data:
                    results.append(page_data)
                    batch_pages.append(page_data)
                    pages_crawled += 1
                    print(f"    OK: {page_data['url']} ({len(page_data['content'])} chars)")

                    if depth < max_depth:
                        for link in page_data.get("links", []):
                            if link["url"] not in visited:
                                all_new_links.append((link, depth + 1))

            # Index this batch immediately so we can check sufficiency
            if batch_pages:
                _index_pages(session_id, batch_pages)

            # Early stopping: check if we already have enough to answer
            if _check_sufficiency(session_id, query):
                print(f"  Early stop: sufficient content found after {pages_crawled} pages")
                break

            # Batch-score all new child links at once
            if all_new_links:
                links_only = [link for link, _ in all_new_links]
                depths = [d for _, d in all_new_links]
                scored_children = _score_links_batch(links_only, query)
                for (score, link), depth in zip(scored_children, depths):
                    heapq.heappush(heap, (-score, counter, link["url"], depth))
                    counter += 1

        await browser.close()

    return results


# -- Sync wrappers for graph nodes --------------------------------------------

def _run_async(coro):
    """Run an async coroutine from a sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Inside an already-running loop (e.g. Gradio/Jupyter)
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def _index_pages(session_id: str, pages: list):
    """Chunk and index scraped pages into the vector store."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    texts = []
    sources = []

    for page_data in pages:
        content = page_data.get("content", "")
        url = page_data.get("url", "")
        title = page_data.get("title", "")
        source_label = f"{title} ({url})" if title else url

        if len(content) > 1000:
            chunks = splitter.split_text(content)
            for chunk in chunks:
                texts.append(chunk)
                sources.append(source_label)
        elif content:
            texts.append(content)
            sources.append(source_label)

    if texts:
        _add_to_vector_store(session_id, texts, sources)
        print(f"  Indexed {len(texts)} chunks from {len(pages)} pages")


# -- Graph State --------------------------------------------------------------

class BrowserState(TypedDict):
    session_id: str
    query: str
    clean_query: str
    urls: list
    crawl_depth: int
    max_pages: int
    pages: Annotated[list, operator.add]
    is_comparison: bool
    request_type: str  # "scrape" or "followup"
    answer: str


# -- Prompts ------------------------------------------------------------------

ANSWER_PROMPT = """You are a web research assistant. Answer the user's question \
based on the scraped web content provided below. Be specific and thorough.

Rules:
- Base your answer ONLY on the provided content. Do not make up information.
- Cite your sources by mentioning the page title or URL in your answer.
- If the content doesn't contain enough information, say so clearly and suggest \
what kind of page or URL might have the answer.
- Format your answer in clear Markdown with headers, bullet points, or tables \
where appropriate.
- If the user asked about a specific page, focus on that page's content.

Scraped content:

{context}"""

COMPARE_PROMPT = """You are a web research assistant. The user wants to compare \
information from different websites. Create a structured comparison.

Rules:
- Organize as a side-by-side comparison using a Markdown table or clear sections.
- Cover the specific aspect the user asked about.
- Base your answer ONLY on the provided content. Do not make up information.
- Cite which website/URL each piece of information comes from.
- Note similarities, differences, and any gaps in information.
- If one site lacks information on a point the other covers, say so explicitly.

Scraped content:

{context}"""

FOLLOWUP_PROMPT = """You are a web research assistant in a conversation. The user is \
asking a follow-up question about previously scraped web content.

Rules:
- Answer based ONLY on the content provided below.
- Cite the source page title or URL.
- If the stored content doesn't cover the question, say so and suggest the user \
provide a new URL or increase the crawl depth.

Previously scraped content (most relevant to the question):

{context}"""


# -- Graph Nodes --------------------------------------------------------------

def parse_request(state: BrowserState):
    """Extract URLs and intent from the user's query."""
    query = state["query"]

    urls = re.findall(r'https?://[^\s,;)\]]+', query)
    urls = [re.sub(r'[.,;:!?)\]]+$', '', u) for u in urls]

    is_comparison = len(urls) > 1 or any(
        w in query.lower() for w in ["compare", "comparison", "versus", "vs.", "vs ", "differ"]
    )

    clean_query = re.sub(r'https?://[^\s,;)\]]+', '', query).strip()
    clean_query = re.sub(r'\s+', ' ', clean_query).strip()
    if not clean_query:
        clean_query = "Summarize the content of this page."

    return {
        "urls": urls,
        "is_comparison": is_comparison,
        "clean_query": clean_query,
        "request_type": "scrape" if urls else "followup",
    }


def scrape_urls(state: BrowserState):
    """Scrape all URLs found in the user's query (parallel)."""
    urls = state.get("urls", [])
    session_id = state.get("session_id", "default")

    scraped = _run_async(_scrape_urls_async(urls))

    if scraped:
        _index_pages(session_id, scraped)

    return {"pages": scraped}


def priority_crawl_node(state: BrowserState):
    """Run priority-based BFS crawl with parallel batch scraping and early stopping."""
    session_id = state.get("session_id", "default")
    query = state.get("clean_query", state["query"])
    max_depth = state.get("crawl_depth", 2)
    max_pages = state.get("max_pages", 15)
    pages = state.get("pages", [])

    visited = {p["url"] for p in pages}

    print(f"Starting priority crawl: depth={max_depth}, max_pages={max_pages}")
    # Pages are indexed incrementally inside _priority_crawl_async for early stopping
    crawled = _run_async(
        _priority_crawl_async(pages, query, max_depth, max_pages, visited, session_id)
    )

    return {"pages": crawled}


def generate_answer(state: BrowserState):
    """Retrieve relevant content and generate an answer using the LLM."""
    session_id = state.get("session_id", "default")
    query = state.get("clean_query", state["query"])
    is_comparison = state.get("is_comparison", False)
    request_type = state.get("request_type", "scrape")

    retrieved = _retrieve(session_id, query, k=12)

    if not retrieved:
        return {
            "answer": (
                "I couldn't find enough information to answer your question. "
                "Try providing a URL to scrape, or if you already did, try "
                "increasing the crawl depth to explore more pages."
            )
        }

    context = "\n\n---\n\n".join(
        f"**Source:** {doc['source']}\n\n{doc['content']}" for doc in retrieved
    )

    if request_type == "followup":
        prompt = FOLLOWUP_PROMPT.format(context=context)
    elif is_comparison:
        prompt = COMPARE_PROMPT.format(context=context)
    else:
        prompt = ANSWER_PROMPT.format(context=context)

    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=query),
    ])

    return {"answer": response.content}


# -- Routing Functions --------------------------------------------------------

def route_after_parse(state: BrowserState):
    if state.get("request_type") == "followup":
        return "generate_answer"
    return "scrape_urls"


def route_after_scrape(state: BrowserState):
    if state.get("crawl_depth", 0) > 0:
        return "priority_crawl"
    return "generate_answer"


# -- Graph Assembly -----------------------------------------------------------

builder = StateGraph(BrowserState)

builder.add_node("parse_request", parse_request)
builder.add_node("scrape_urls", scrape_urls)
builder.add_node("priority_crawl", priority_crawl_node)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "parse_request")
builder.add_conditional_edges("parse_request", route_after_parse, ["scrape_urls", "generate_answer"])
builder.add_conditional_edges("scrape_urls", route_after_scrape, ["priority_crawl", "generate_answer"])
builder.add_edge("priority_crawl", "generate_answer")
builder.add_edge("generate_answer", END)


# -- Exports ------------------------------------------------------------------

graph = builder.compile()


def create_graph(checkpointer):
    """Compile with a checkpointer for session persistence."""
    return builder.compile(checkpointer=checkpointer)
