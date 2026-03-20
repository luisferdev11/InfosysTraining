"""
Humanized Research Paper Generator Agent

LangGraph-based agent that generates JCR-style academic papers using RAG.
Sources: ArXiv, Web (Tavily), Wikipedia, user-uploaded PDFs.
Features: parallel research, parallel section writing via Send(),
humanization pass, human-in-the-loop review at plan and draft stages.
"""

import os
import re
import operator
import numpy as np
from typing import Annotated, List
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.document_loaders import WikipediaLoader, ArxivLoader, PyPDFLoader
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph

import faiss
from sentence_transformers import SentenceTransformer

load_dotenv()

# -- LLM ---------------------------------------------------------------------

llm = ChatGroq(
    model_name=os.getenv("LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
    max_tokens=8192,
)

# -- Embeddings & Vector Store (per-session) ----------------------------------

_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
_EMBEDDING_DIM = 384

# Keyed by session_id so concurrent users don't corrupt each other's index.
_stores: dict = {}


def reset_vector_store(session_id: str):
    _stores.pop(session_id, None)


def add_to_vector_store(session_id: str, texts: list, sources: list):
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


def retrieve(session_id: str, query: str, k: int = 6) -> list:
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


# -- Pydantic Schemas ---------------------------------------------------------

class SectionPlan(BaseModel):
    name: str = Field(description="Section name, e.g. 'Introduction', 'Literature Review'")
    description: str = Field(description="What this section should cover")
    search_query: str = Field(description="Optimized search query to find sources for this section")


class ResearchPlan(BaseModel):
    title: str = Field(description="Proposed paper title")
    sections: List[SectionPlan] = Field(description="Ordered list of paper sections")
    search_queries: List[str] = Field(description="3-5 broad search queries for the overall topic")


# -- Graph States -------------------------------------------------------------

class PaperState(TypedDict):
    topic: str
    session_id: str
    uploaded_doc_paths: list
    research_plan: dict
    raw_sources: Annotated[list, operator.add]
    section_drafts: Annotated[list, operator.add]  # [{"name": ..., "content": ..., "sources": [...]}]
    global_references: list  # ordered unique source labels matching citation numbers
    draft: str
    humanized_draft: str
    plan_feedback: str
    draft_feedback: str
    final_paper: str


class SectionWriterState(TypedDict):
    section_name: str
    section_description: str
    topic: str
    session_id: str
    section_drafts: list
    plan_order: int


# -- Prompts ------------------------------------------------------------------

PLAN_PROMPT = """You are a research planning assistant. Given a topic, create a detailed plan \
for a JCR-style academic research paper.

Topic: {topic}

{feedback_section}

Create a structured research plan with:
1. A compelling, specific paper title
2. The following sections IN THIS ORDER, each with a description of what it should cover \
and an optimized search query:
   - Abstract
   - Introduction
   - Literature Review
   - Methodology
   - Results / Findings
   - Discussion
   - Conclusion
3. 3-5 general search queries to find broad academic sources for the topic

Make the search queries specific and academic. Prefer queries that find peer-reviewed papers, \
technical reports, and authoritative sources."""

SECTION_PROMPT = """You are a senior researcher writing a section of a JCR-style paper. \
Write as a real academic would -- not as an AI assistant.

Paper topic: {topic}
Section: {section_name}
Section goal: {section_description}

Sources (cite using the bracketed numbers exactly as given):

{context}

LENGTH — this is strictly enforced:
- Abstract: 250-350 words.
- Introduction, Conclusion: 1000-1400 words. Do NOT write less than 1000 words.
- Literature Review, Discussion: 1400-1800 words. Do NOT write less than 1400 words.
- Methodology, Results/Findings: 1200-1600 words. Do NOT write less than 1200 words.
Count your words before finishing. If a section is under the minimum, expand with deeper \
analysis, more examples, or additional connections between sources.

WRITING STYLE -- this is critical, follow every rule:
- Use first-person plural naturally: "we examine", "our findings suggest", "we argue that".
- BURSTINESS: vary sentence length aggressively. Write some sentences of 6-8 words. \
Write others of 30-40 words with embedded clauses. Never write three consecutive sentences \
of similar length. At least 20% of sentences should be under 10 words.
- Start paragraphs differently every time. Never begin two paragraphs the same way.
- Include at least one rhetorical question per section (except Abstract).
- Use at least two parenthetical asides (like this) or em-dash interruptions per section.
- Transition between paragraphs by picking up a concept from the previous one -- not by \
using a transition word like "Furthermore" or "Moreover".
- Include at least one hedging phrase per section: "we suspect", "the evidence hints at", \
"though certainty remains elusive".
- Start one sentence with "And" or "But" per section. This is normal in real academic writing.
- Make one paragraph per section noticeably shorter than the rest (2-3 sentences only).
- Vary register: mix plain-spoken sentences ("Put simply, this fails") with dense \
technical ones. Do not maintain a uniform tone throughout.

BANNED PHRASES -- do NOT use any of these under any circumstances:
"Furthermore", "Moreover", "Additionally", "It is worth noting", "It should be noted", \
"In the realm of", "In today's rapidly evolving", "plays a crucial role", \
"comprehensive", "robust", "innovative", "groundbreaking", "delve", "landscape", \
"multifaceted", "paradigm", "synergy", "leverage", "utilize", "facilitate", \
"It is important to mention", "This paper aims to", "The purpose of this study is".

SECTION-SPECIFIC GUIDANCE:
- Abstract: scope, method, key findings. No citations needed in the Abstract.
- Introduction: motivate the problem, state the gap, preview the paper structure.
- Literature Review: compare and contrast perspectives across sources. Group by theme, \
not by source. Identify agreements, contradictions, and gaps.
- Methodology: describe the systematic approach to gathering and synthesizing information.
- Results/Findings: present key findings organized thematically with supporting evidence.
- Discussion: interpret results, connect to literature, acknowledge limitations honestly, \
suggest concrete future directions.
- Conclusion: summarize contributions without new information. End with a forward-looking \
statement, not a summary of the summary.

*** CITATION RULES — THIS IS MANDATORY, READ CAREFULLY ***
- You MUST cite sources using bracket numbers exactly as given above: [1], [2], [3], etc.
- Every factual claim, comparison, or data point MUST have a citation like [1] or [3].
- Aim for 8-12 citations per section (except Abstract which needs none).
- Scatter citations throughout every paragraph, not just at paragraph ends.
- Do NOT invent source numbers. Only use [N] where N exists in the sources above.
- Example of correct inline citation: "Recent work on transformers [3] suggests that..."
- If you write a section with fewer than 6 citations, you have failed this task.

OUTPUT only the section body. No title, no preamble, no meta-commentary."""

HUMANIZER_PROMPT = """You are a seasoned academic who has published 50+ papers. You are \
editing a colleague's draft to make it read like authentic human writing.

*** ABSOLUTE RULE — CITATIONS ***
Every citation bracket like [1], [2], [3], [14] etc. in the text below MUST appear in \
your output. Do NOT remove, renumber, or rephrase any [N] citation. They must stay \
exactly where they are or be moved to a nearby sentence — but never deleted. If the \
input has 30 citations, your output must have 30 citations. This is non-negotiable.

Your goal: rewrite so the text has the irregular, uneven quality of real human prose. \
AI text is "too perfect" -- uniform sentence quality, predictable rhythm, consistently \
formal register. Real academic writing is messier and more alive.

BURSTINESS -- the single most important thing:
- Real humans write in bursts: a dense 40-word sentence crammed with jargon, then a \
blunt 6-word sentence. Then two medium ones. Then another long one. AI keeps everything \
at 15-25 words. You MUST break this pattern aggressively.
- At least 20% of your sentences should be under 10 words. At least 15% should be over 30 words.
- Never write three consecutive sentences within 5 words of each other's length.

IMPERFECTIONS -- inject these deliberately:
1. Start one sentence with "And" or "But". Academics do this more than style guides admit.
2. Include one hedging phrase per section: "we suspect", "it seems likely", "though we \
cannot be certain", "the data hints at". Do not hedge everything -- just one or two spots.
3. Use one slightly informal aside in parentheses that shows genuine opinion -- e.g., \
"(a distinction that matters more than the literature suggests)" or "(which, frankly, \
surprised us)".
4. Let one paragraph be noticeably shorter than the others -- 2-3 sentences max. Real \
writers do this for emphasis; AI never does.
5. Use one em-dash interruption that feels spontaneous -- mid-sentence, not at the end.

STRUCTURAL CHANGES:
1. Rewrite every paragraph opener. No two paragraphs should begin with the same word \
or grammatical pattern.
2. Replace passive voice with active where the agent is known.
3. Convert one factual statement into a rhetorical question.
4. Where the text says "This study" or "This paper", replace with "we" or "our work".
5. Vary your register: some sentences should be plain-spoken ("Put simply, X does not work"), \
others dense with terminology. Avoid being uniformly formal.

VOICE:
- Write as "we" -- this is a multi-author paper.
- Be direct. Cut filler: "very", "really", "quite", "basically", "essentially", "important to note".
- Prefer concrete over abstract: "three of five models failed" not "a significant portion \
exhibited suboptimal performance".
- Occasionally address the reader implicitly: "Consider the case where..." or "One might ask..."

DO NOT TOUCH:
- Citation brackets [1], [2], etc. -- preserve every single one exactly as they appear.
- Technical terms, numbers, and data.
- Section headings (## lines).
- Overall meaning and arguments.

WORD COUNT: keep within +/-10% of the original section length. Do NOT shorten the text.

{revision_notes}

Here is the section to rewrite:

{text}

OUTPUT only the rewritten text. No commentary."""

POLISH_PROMPT = """You are a copy-editor doing a final pass on an academic paper. Your job \
is to break every predictable pattern that might signal machine-generated text, while \
keeping the content and arguments intact.

*** ABSOLUTE RULE — CITATIONS ***
Every citation bracket like [1], [2], [3], [14] etc. MUST be preserved exactly. Do NOT \
remove, renumber, merge, or delete any [N] citation. If the input has 40 citations, \
your output must have 40 citations in the same positions. This is non-negotiable.

PERPLEXITY VARIATION -- this is the core task:
AI text has suspiciously uniform perplexity (every sentence is equally "expected"). \
Real writing spikes and dips: a mundane transitional sentence, then a surprising word \
choice, then a plain statement, then a dense clause. You must introduce these spikes.

SPECIFIC TASKS:
1. WORD-LEVEL: Replace overused AI-marker words. Pick DIFFERENT replacements each time:
   - "significant/significantly" -> "marked", "notable", "pronounced", "appreciable", "tangible"
   - "demonstrate/demonstrates" -> "reveal", "expose", "make plain", "bear out", "show"
   - "impact" -> "effect", "consequence", "bearing", "imprint", "weight"
   - "utilize" -> "use", "employ", "draw on", "apply", "turn to"
   - "novel" -> "fresh", "original", "untried", "unconventional", "new"
   - "crucial/critical" -> "pivotal", "decisive", "key", "central", "vital"
   - "enhance" -> "strengthen", "sharpen", "deepen", "amplify", "bolster"
   - "framework" -> "scaffold", "structure", "scheme", "model", "lens"
   - "implement" -> "carry out", "put into practice", "execute", "deploy", "run"
   - "comprehensive" -> "thorough", "sweeping", "wide-ranging", "full-scale"
   - "robust" -> "sturdy", "resilient", "solid", "dependable"
   - "facilitate" -> "enable", "support", "ease", "help", "allow"
   IMPORTANT: never use the same synonym twice in a row across the paper.

2. SENTENCE-LEVEL:
   - Find any 3+ consecutive sentences with similar length (within 5 words) and rewrite \
the middle one to be drastically shorter or longer.
   - Where two consecutive sentences start with the same word, restructure one.
   - Find at least 3 sentences that are boringly predictable and inject an unexpected \
word, metaphor, or phrasing. Example: "The results were consistent" -> "The results held firm".

3. PARAGRAPH-LEVEL:
   - Any paragraph starting with "The", "This", "In", or "It" must get a new opener.
   - If all paragraphs in a section are roughly the same length, make one noticeably \
shorter (2-3 sentences) or longer.

4. TRANSITIONS: Kill any remaining robotic transitions:
   "Furthermore", "Moreover", "Additionally", "In addition", "It is worth noting", \
   "It should be noted", "Importantly" -- replace with organic connections that pick \
up a concept from the previous sentence.

DO NOT TOUCH:
- Citation brackets [1], [2], etc.
- Section headings (## lines).
- Technical terms, numbers, and data.
- The meaning or arguments.

WORD COUNT: maintain within +/-5% of input length.

{revision_notes}

Here is the paper:

{text}

OUTPUT only the polished paper. No meta-commentary."""


# -- Node: plan_research -----------------------------------------------------

def plan_research(state: PaperState):
    topic = state["topic"]
    feedback = state.get("plan_feedback", "")

    feedback_section = ""
    if feedback and feedback.lower() not in ("approve", ""):
        feedback_section = (
            f"The user provided this feedback on a previous plan -- incorporate it:\n{feedback}"
        )

    structured_llm = llm.with_structured_output(ResearchPlan)
    plan = structured_llm.invoke([
        SystemMessage(content=PLAN_PROMPT.format(topic=topic, feedback_section=feedback_section)),
        HumanMessage(content=f"Create a research plan for: {topic}"),
    ])

    return {"research_plan": plan.model_dump()}


# -- Node: ingest_documents --------------------------------------------------

def ingest_documents(state: PaperState):
    session_id = state.get("session_id", "default")
    reset_vector_store(session_id)

    doc_paths = state.get("uploaded_doc_paths", [])
    if not doc_paths:
        return {"raw_sources": []}

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_chunks = []

    for path in doc_paths:
        if not isinstance(path, str) or not os.path.exists(path):
            continue
        try:
            pages = PyPDFLoader(path).load()
            chunks = splitter.split_documents(pages)
            for chunk in chunks:
                all_chunks.append({
                    "content": chunk.page_content,
                    "source": f"PDF: {os.path.basename(path)}",
                })
        except Exception as e:
            print(f"Error processing {path}: {e}")

    if all_chunks:
        add_to_vector_store(
            session_id,
            [c["content"] for c in all_chunks],
            [c["source"] for c in all_chunks],
        )

    return {"raw_sources": all_chunks}


# -- Node: human_feedback (no-op, interrupted before execution) ---------------

def human_feedback(state: PaperState):
    pass


# -- Node: start_research (fan-out anchor) ------------------------------------

def start_research(state: PaperState):
    pass


# -- Node: search_arxiv ------------------------------------------------------

def search_arxiv(state: PaperState):
    plan = state.get("research_plan", {})
    queries = plan.get("search_queries", [])
    topic = state["topic"]

    search_queries = queries[:4] if queries else [topic]
    all_docs = []
    seen_titles = set()

    for query in search_queries:
        try:
            docs = ArxivLoader(query=query, load_max_docs=3).load()
            for doc in docs:
                title = doc.metadata.get("Title", "Unknown")

                # Deduplicate: same paper can appear for multiple queries
                if title in seen_titles:
                    continue
                seen_titles.add(title)

                # Full paper text is now available (pymupdf extracts from PDF).
                # Capture up to 15000 chars — covers abstract, intro, methodology,
                # and results for most papers. index_sources will chunk it properly.
                content = doc.page_content[:15000]

                source_label = (
                    f"ArXiv: {title}"
                    f" -- {doc.metadata.get('Authors', 'Unknown')}"
                )
                if doc.metadata.get("Published"):
                    source_label += f" ({doc.metadata['Published']})"

                all_docs.append({"content": content, "source": source_label})
                print(f"  ArXiv: {title[:80]} ({len(content)} chars)")

        except Exception as e:
            print(f"ArXiv search error for '{query}': {e}")

    print(f"  ArXiv total: {len(all_docs)} unique papers")
    return {"raw_sources": all_docs}


# -- Node: search_web --------------------------------------------------------

def search_web(state: PaperState):
    plan = state.get("research_plan", {})
    queries = plan.get("search_queries", [])
    topic = state["topic"]

    search_queries = queries[:2] if queries else [topic]
    tavily = TavilySearch(max_results=2)
    all_docs = []

    for query in search_queries:
        try:
            data = tavily.invoke({"query": query})
            results = data.get("results", data) if isinstance(data, dict) else data
            if isinstance(results, list):
                for result in results:
                    if isinstance(result, dict):
                        content = result.get("content", "")
                        url = result.get("url", "Unknown")
                    else:
                        content = str(result)
                        url = "Unknown"
                    if content:
                        all_docs.append({"content": content, "source": f"Web: {url}"})
        except Exception as e:
            print(f"Web search error for '{query}': {e}")

    return {"raw_sources": all_docs}


# -- Node: search_wikipedia --------------------------------------------------

def search_wikipedia(state: PaperState):
    plan = state.get("research_plan", {})
    queries = plan.get("search_queries", [])
    topic = state["topic"]

    search_queries = queries[:2] if queries else [topic]
    all_docs = []

    for query in search_queries:
        try:
            docs = WikipediaLoader(query=query, load_max_docs=2).load()
            for doc in docs:
                source_name = doc.metadata.get("source", doc.metadata.get("title", "Unknown"))
                all_docs.append({
                    "content": doc.page_content[:3000],
                    "source": f"Wikipedia: {source_name}",
                })
        except Exception as e:
            print(f"Wikipedia search error for '{query}': {e}")

    return {"raw_sources": all_docs}


# -- Node: index_sources -----------------------------------------------------

def index_sources(state: PaperState):
    session_id = state.get("session_id", "default")
    sources = state.get("raw_sources", [])

    # Chunk long texts so ArXiv/Wikipedia papers (thousands of chars) get
    # split into embedding-friendly sizes and compete fairly with short web snippets.
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunked_texts = []
    chunked_labels = []

    for src in sources:
        content = src.get("content", "")
        label = src.get("source", "")
        if not content:
            continue
        if len(content) > 1000:
            chunks = splitter.split_text(content)
            for chunk in chunks:
                chunked_texts.append(chunk)
                chunked_labels.append(label)
        else:
            chunked_texts.append(content)
            chunked_labels.append(label)

    if chunked_texts:
        add_to_vector_store(session_id, chunked_texts, chunked_labels)

    return {}


# -- Conditional edge: initiate_writing (dispatches parallel section writers) -

def initiate_writing(state: PaperState):
    plan = state.get("research_plan", {})
    sections = plan.get("sections", [])
    topic = state["topic"]
    session_id = state.get("session_id", "default")

    return [
        Send("write_jcr_section", {
            "section_name": section["name"],
            "section_description": section["description"],
            "topic": topic,
            "session_id": session_id,
            "section_drafts": [],
            "plan_order": i,
        })
        for i, section in enumerate(sections)
    ]


# -- Node: write_jcr_section (runs in parallel via Send) ---------------------

def write_jcr_section(state: SectionWriterState):
    section_name = state["section_name"]
    section_description = state["section_description"]
    topic = state["topic"]
    session_id = state.get("session_id", "default")
    plan_order = state.get("plan_order", 0)

    query = f"{topic} {section_name} {section_description}"
    retrieved = retrieve(session_id, query, k=10)

    used_sources = []
    if retrieved:
        context_parts = []
        for i, doc in enumerate(retrieved, 1):
            context_parts.append(f"[{i}] {doc['source']}\n{doc['content']}")
            used_sources.append(doc["source"])
        context = "\n\n---\n\n".join(context_parts)
    else:
        context = "No specific sources retrieved. Write based on general academic knowledge."

    try:
        response = llm.invoke([
            SystemMessage(content=SECTION_PROMPT.format(
                topic=topic,
                section_name=section_name,
                section_description=section_description,
                context=context,
            )),
            HumanMessage(content=f"Write the '{section_name}' section."),
        ])
        content = response.content
    except Exception as e:
        print(f"Error writing section '{section_name}': {e}")
        content = f"*[Error generating this section: {e}]*"

    return {
        "section_drafts": [{
            "name": section_name,
            "content": content,
            "sources": used_sources,
            "plan_order": plan_order,
        }],
    }


# -- Citation remapping helpers -----------------------------------------------

def _build_global_source_map(section_drafts: list) -> tuple:
    """Build a global deduplicated source list and per-section local-to-global mappings."""
    global_sources = []
    seen = {}

    for draft in section_drafts:
        for source in draft.get("sources", []):
            if source not in seen:
                seen[source] = len(global_sources) + 1
                global_sources.append(source)

    return global_sources, seen


def _remap_citations(content: str, local_sources: list, global_map: dict) -> str:
    """Replace local [N] citations with globally consistent numbers."""
    if not local_sources:
        return content

    # Pass 1: [N] -> temporary placeholder __CITE_N__ to avoid collisions
    def to_placeholder(m):
        return f"__CITE_{m.group(1)}__"
    content = re.sub(r'\[(\d+)\]', to_placeholder, content)

    # Pass 2: __CITE_N__ -> [global_number]
    for local_idx, source in enumerate(local_sources, 1):
        global_idx = global_map.get(source, local_idx)
        content = content.replace(f"__CITE_{local_idx}__", f"[{global_idx}]")

    # Clean up any unreplaced placeholders (citations to non-existent sources)
    content = re.sub(r'__CITE_(\d+)__', r'[\1]', content)
    return content


# -- Citation verification helper ---------------------------------------------

def _extract_citations(text: str) -> set:
    """Extract all [N] citation numbers from text."""
    return set(int(m) for m in re.findall(r'\[(\d+)\]', text))


def _restore_lost_citations(original: str, rewritten: str) -> str:
    """If the rewriter dropped citations, attempt to restore them.

    Strategy: for each lost [N], find sentences in the original that had [N],
    find the most similar sentence in the rewritten text (by shared words),
    and append [N] to it.
    """
    orig_cites = _extract_citations(original)
    new_cites = _extract_citations(rewritten)
    lost = orig_cites - new_cites

    if not lost:
        return rewritten

    # Build a map: citation number -> sentences that contained it in original
    orig_sentences = re.split(r'(?<=[.!?])\s+', original)
    cite_to_orig_sent = {}
    for cite_num in lost:
        pattern = f"[{cite_num}]"
        for sent in orig_sentences:
            if pattern in sent:
                cite_to_orig_sent[cite_num] = sent
                break

    # Split rewritten text into sentences, find best match for each lost cite
    new_sentences = re.split(r'(?<=[.!?])\s+', rewritten)
    if not new_sentences:
        return rewritten

    for cite_num, orig_sent in cite_to_orig_sent.items():
        orig_words = set(orig_sent.lower().split())
        best_idx = 0
        best_score = -1
        for idx, new_sent in enumerate(new_sentences):
            new_words = set(new_sent.lower().split())
            overlap = len(orig_words & new_words)
            if overlap > best_score:
                best_score = overlap
                best_idx = idx
        # Append the citation to the best-matching sentence
        sent = new_sentences[best_idx]
        if sent.rstrip().endswith(('.', '!', '?')):
            end = sent.rstrip()[-1]
            new_sentences[best_idx] = sent.rstrip()[:-1] + f" [{cite_num}]" + end
        else:
            new_sentences[best_idx] = sent + f" [{cite_num}]"

    return " ".join(new_sentences)


# -- Node: assemble_draft ----------------------------------------------------

def assemble_draft(state: PaperState):
    plan = state.get("research_plan", {})
    title = plan.get("title", state["topic"])
    section_drafts = state.get("section_drafts", [])

    # Sort by plan order so sections appear in the intended sequence
    sorted_drafts = sorted(section_drafts, key=lambda d: d.get("plan_order", 0))

    # Build global citation mapping
    global_sources, global_map = _build_global_source_map(sorted_drafts)

    # Assemble with remapped citations
    parts = [f"# {title}"]
    for draft in sorted_drafts:
        remapped_content = _remap_citations(draft["content"], draft.get("sources", []), global_map)
        parts.append(f"## {draft['name']}\n\n{remapped_content}")

    paper = "\n\n---\n\n".join(parts)

    return {
        "draft": paper,
        "global_references": global_sources,
    }


# -- Node: humanize_paper ----------------------------------------------------

def humanize_paper(state: PaperState):
    draft = state.get("draft", "")
    feedback = state.get("draft_feedback", "")

    revision_notes = ""
    if feedback and feedback.lower() not in ("approve", ""):
        revision_notes = f"The reviewer also requested these specific changes:\n{feedback}"

    warm_llm = ChatGroq(
        model_name=os.getenv("LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        temperature=0.9,
        max_tokens=8192,
    )

    parts = draft.split("\n\n---\n\n")
    rewritten = []
    for part in parts:
        if part.startswith("# "):
            rewritten.append(part)
            continue
        response = warm_llm.invoke([
            SystemMessage(content=HUMANIZER_PROMPT.format(
                text=part, revision_notes=revision_notes,
            )),
            HumanMessage(content="Rewrite this section."),
        ])
        # Restore any citations the LLM accidentally dropped
        restored = _restore_lost_citations(part, response.content)
        rewritten.append(restored)

    return {"humanized_draft": "\n\n---\n\n".join(rewritten)}


# -- Node: polish_paper (pass 2 -- perplexity busting) -----------------------

def polish_paper(state: PaperState):
    draft = state.get("humanized_draft", "")
    feedback = state.get("draft_feedback", "")

    revision_notes = ""
    if feedback and feedback.lower() not in ("approve", ""):
        revision_notes = f"The reviewer requested these changes:\n{feedback}"

    hot_llm = ChatGroq(
        model_name=os.getenv("LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        temperature=1.0,
        max_tokens=8192,
    )

    response = hot_llm.invoke([
        SystemMessage(content=POLISH_PROMPT.format(
            text=draft, revision_notes=revision_notes,
        )),
        HumanMessage(content="Polish this paper for lexical diversity."),
    ])

    # Restore any citations the polisher accidentally dropped
    restored = _restore_lost_citations(draft, response.content)
    return {"humanized_draft": restored}


# -- Node: human_review (no-op, interrupted before execution) -----------------

def human_review(state: PaperState):
    pass


# -- Node: finalize_paper ----------------------------------------------------

def finalize_paper(state: PaperState):
    paper = state.get("humanized_draft", state.get("draft", ""))

    # Use the global reference list built during assemble_draft.
    # These are in the exact order matching [1], [2], ... in the text.
    refs = state.get("global_references", [])

    if refs:
        paper += "\n\n---\n\n## References\n\n"
        for i, source in enumerate(refs, 1):
            paper += f"[{i}] {source}  \n"

    return {"final_paper": paper}


# -- Routing functions --------------------------------------------------------

def route_feedback(state: PaperState):
    feedback = state.get("plan_feedback", "")
    if feedback and feedback.lower() != "approve":
        return "plan_research"
    return "start_research"


def route_review(state: PaperState):
    feedback = state.get("draft_feedback", "")
    if feedback and feedback.lower() != "approve":
        return "humanize_paper"
    return "finalize_paper"


# -- Graph Assembly -----------------------------------------------------------

builder = StateGraph(PaperState)

builder.add_node("plan_research", plan_research)
builder.add_node("ingest_documents", ingest_documents)
builder.add_node("human_feedback", human_feedback)
builder.add_node("start_research", start_research)
builder.add_node("search_arxiv", search_arxiv)
builder.add_node("search_web", search_web)
builder.add_node("search_wikipedia", search_wikipedia)
builder.add_node("index_sources", index_sources)
builder.add_node("write_jcr_section", write_jcr_section)
builder.add_node("assemble_draft", assemble_draft)
builder.add_node("humanize_paper", humanize_paper)
builder.add_node("polish_paper", polish_paper)
builder.add_node("human_review", human_review)
builder.add_node("finalize_paper", finalize_paper)

# Linear flow: plan -> ingest -> human review of plan
builder.add_edge(START, "plan_research")
builder.add_edge("plan_research", "ingest_documents")
builder.add_edge("ingest_documents", "human_feedback")
builder.add_conditional_edges("human_feedback", route_feedback, ["plan_research", "start_research"])

# Parallel research fan-out from start_research, fan-in at index_sources
builder.add_edge("start_research", "search_arxiv")
builder.add_edge("start_research", "search_web")
builder.add_edge("start_research", "search_wikipedia")
builder.add_edge(["search_arxiv", "search_web", "search_wikipedia"], "index_sources")

# Parallel section writing via Send(), then assemble
builder.add_conditional_edges("index_sources", initiate_writing, ["write_jcr_section"])
builder.add_edge("write_jcr_section", "assemble_draft")

# Humanize (pass 1) -> Polish (pass 2) -> review -> finalize
builder.add_edge("assemble_draft", "humanize_paper")
builder.add_edge("humanize_paper", "polish_paper")
builder.add_edge("polish_paper", "human_review")
builder.add_conditional_edges("human_review", route_review, ["humanize_paper", "finalize_paper"])
builder.add_edge("finalize_paper", END)


# -- Exports ------------------------------------------------------------------

# Default graph without checkpointer (runs straight through, no interrupts).
graph = builder.compile()


def create_graph(checkpointer):
    """Compile the graph with a checkpointer to enable human-in-the-loop interrupts."""
    return builder.compile(
        interrupt_before=["human_feedback", "human_review"],
        checkpointer=checkpointer,
    )
