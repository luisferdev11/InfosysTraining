# -*- coding: utf-8 -*-
"""
Local Multimodal AI RAG Agent powered by LangGraph (Adaptive RAG)
Supports: PDFs, Images, Audio (Whisper), and Video (Frame Extraction).

LangGraph Features Used:
  - Typed State with multiple fields (not just messages)
  - Conditional routing: route_query decides if retrieval is needed
  - Document grading: LLM judges if retrieved docs are relevant
  - Query rewriting: if docs aren't relevant, the LLM rewrites and retries
  - Graph visualization: rendered as PNG in the Gradio UI
"""

import os
import cv2
import json
import faiss
import base64
import numpy as np
import datetime
import gradio as gr
from PIL import Image
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

load_dotenv()
if not os.environ.get("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

groq_client = Groq()

print("Loading CLIP model...")
clip_model = SentenceTransformer("clip-ViT-B-32")
EMBEDDING_DIM = 512
print(f"CLIP ready. Embedding dim: {EMBEDDING_DIM}")

# --- PERSISTENCE SETTINGS ---
FAISS_INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "metadata.json"
FRAMES_DIR = "extracted_frames"
CONVERSATIONS_DIR = "conversations"
GRAPH_IMAGE_PATH = "graph_visualization.png"

os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(CONVERSATIONS_DIR, exist_ok=True)

# --- HELPER FUNCTIONS ---

def embed_text(text):
    vector = clip_model.encode(text, convert_to_numpy=True)
    return (vector / np.linalg.norm(vector)).astype(np.float32)

def embed_image(image_path):
    image = Image.open(image_path).convert("RGB")
    vector = clip_model.encode(image, convert_to_numpy=True)
    return (vector / np.linalg.norm(vector)).astype(np.float32)

def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    print(f"  {os.path.basename(file_path)} -> {len(chunks)} chunks")
    return chunks

def transcribe_audio(audio_path):
    file_name = os.path.basename(audio_path)
    with open(audio_path, "rb") as f:
        transcription = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f,
            response_format="text"
        )
    print(f"  {file_name} transcribed ({len(transcription)} chars)")
    return Document(
        page_content=f"[Audio transcript: {file_name}]\n{transcription}",
        metadata={"source": file_name, "type": "audio"}
    )

def process_video(video_path, num_frames=5):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.basename(video_path)
    frame_paths = []

    if total_frames > 0:
        for i in range(num_frames):
            frame_id = i * (total_frames // num_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if ret:
                frame_path = os.path.join(FRAMES_DIR, f"{video_name}_frame_{i}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
    cap.release()
    print(f"  {video_name} -> {len(frame_paths)} frames extracted")
    return frame_paths

# --- VECTOR STORE MANAGEMENT ---

def load_vector_store():
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
            print(f"Loaded existing DB with {index.ntotal} items.")
            return index, metadata
        except Exception as e:
            print(f"Could not load existing DB: {e}. Starting fresh.")
    return None, []

def save_vector_store(index, metadata):
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f)
    print("Vector store saved to disk.")

faiss_index_global, metadata_store_global = load_vector_store()

def build_multimodal_index(text_chunks, image_paths, audio_docs):
    global faiss_index_global, metadata_store_global

    all_vectors = []
    new_metadata = []

    for chunk in text_chunks:
        try:
            vector = embed_text(chunk.page_content)
            all_vectors.append(vector)
            new_metadata.append({"type": "text", "content": chunk.page_content, "source": os.path.basename(chunk.metadata.get("source", "unknown")), "image_path": None})
        except Exception:
            pass

    for image_path in image_paths:
        try:
            vector = embed_image(image_path)
            file_name = os.path.basename(image_path)
            all_vectors.append(vector)
            new_metadata.append({"type": "image", "content": f"[Image/Frame: {file_name}]", "source": file_name, "image_path": image_path})
        except Exception:
            pass

    for doc in audio_docs:
        try:
            vector = embed_text(doc.page_content)
            all_vectors.append(vector)
            new_metadata.append({"type": "audio", "content": doc.page_content, "source": os.path.basename(doc.metadata.get("source", "unknown")), "image_path": None})
        except Exception:
            pass

    if not all_vectors:
        return "No valid data could be embedded from these files."

    vectors_matrix = np.stack(all_vectors)

    if faiss_index_global is None:
        faiss_index_global = faiss.IndexFlatIP(EMBEDDING_DIM)

    faiss_index_global.add(vectors_matrix)
    metadata_store_global.extend(new_metadata)
    save_vector_store(faiss_index_global, metadata_store_global)

    return f"Knowledge base updated! Added {len(new_metadata)} items. Total items: {faiss_index_global.ntotal}"

def process_all_files(uploaded_files):
    if not uploaded_files:
        return "No files received."
    text_chunks, image_paths, audio_docs = [], [], []
    log = []

    for file_path in uploaded_files:
        name = os.path.basename(file_path).lower()
        try:
            if name.endswith(".pdf"):
                text_chunks.extend(process_pdf(file_path))
                log.append(f"PDF: {name} processed.")
            elif name.endswith((".jpg", ".jpeg", ".png", ".webp")):
                image_paths.append(file_path)
                log.append(f"Image: {name} processed.")
            elif name.endswith((".mp4", ".avi", ".mov", ".mkv")):
                frames = process_video(file_path)
                image_paths.extend(frames)
                log.append(f"Video: {name} -> {len(frames)} frames extracted.")
            elif name.endswith((".mp3", ".wav", ".m4a", ".webm")):
                audio_docs.append(transcribe_audio(file_path))
                log.append(f"Audio: {name} transcribed.")
            else:
                log.append(f"Skipped: {name} (unsupported)")
        except Exception as e:
            log.append(f"Error: {name} -> {str(e)}")

    status_msg = build_multimodal_index(text_chunks, image_paths, audio_docs)
    return "\n".join(log) + f"\n\n{status_msg}"

def retrieve_top_text(query, k=4):
    if faiss_index_global is None:
        return []
    query_vector = embed_text(query).reshape(1, -1)
    distances, indices = faiss_index_global.search(query_vector, k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            item = dict(metadata_store_global[idx])
            item["score"] = float(distances[0][i])
            results.append(item)
    return results

def retrieve_top_images(query, top_n=2):
    if faiss_index_global is None:
        return []
    image_items = [item for item in metadata_store_global if item["type"] == "image"]
    if not image_items:
        return []

    query_vector = embed_text(query).reshape(1, -1)
    best_images = []

    for item in image_items:
        item_idx = metadata_store_global.index(item)
        image_vector = faiss_index_global.reconstruct(item_idx).reshape(1, -1)
        score = float(np.dot(query_vector.flatten(), image_vector.flatten()))
        best_images.append((score, item))

    best_images.sort(key=lambda x: x[0], reverse=True)
    return [item for score, item in best_images[:top_n]]


# =============================================================================
# LANGGRAPH: ADAPTIVE RAG
#
# Graph structure:
#   START -> route_query
#     |-> "retrieve" (needs knowledge base)  -> grade_documents
#     |       |-> "generate" (docs relevant) -> END
#     |       |-> "rewrite_query" (docs not relevant) -> retrieve (retry, max 2)
#     |-> "generate" (general/greeting question, no retrieval needed) -> END
#
# This is the canonical "Corrective RAG" pattern that makes LangGraph valuable:
# the LLM decides routing, grades its own retrieval, and retries if needed.
# =============================================================================

llm = ChatGroq(
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=os.environ.get("GROQ_API_KEY")
)

# --- Graph State: explicit fields, not just a message list ---
class RAGState(TypedDict):
    query: str                 # The user's original question
    search_query: str          # The query used for retrieval (may be rewritten)
    retrieved_text: list       # Retrieved text/audio items from FAISS
    retrieved_images: list     # Retrieved image items from FAISS
    docs_relevant: bool        # Whether the grader deemed docs relevant
    generation: str            # The final LLM answer
    sources: list              # All retrieved items for UI display
    retry_count: int           # How many times we've rewritten the query
    chat_history: list         # Prior conversation turns for context
    node_trace: list           # Track which nodes were visited (for UI)


# --- Node: route_query ---
# Asks the LLM whether this question needs retrieval or can be answered directly.
def route_query_node(state: RAGState) -> dict:
    query = state["query"]
    trace = state.get("node_trace", []) + ["route_query"]

    # If the DB is empty, skip retrieval entirely
    if faiss_index_global is None or faiss_index_global.ntotal == 0:
        return {
            "docs_relevant": False,
            "retrieved_text": [],
            "retrieved_images": [],
            "node_trace": trace,
        }

    response = llm.invoke(
        f"""You are a query router. Given the user's question, decide if it requires
searching a knowledge base of uploaded documents (PDFs, images, audio transcripts, video frames),
or if it's a general/greeting question you can answer without any documents.

Reply with EXACTLY one word: "retrieve" or "direct"

Question: {query}"""
    )
    decision = response.content.strip().lower()
    # Default to retrieve if ambiguous
    needs_retrieval = "direct" not in decision

    return {
        "docs_relevant": not needs_retrieval,  # Will be re-evaluated after grading
        "node_trace": trace,
    }


def route_after_routing(state: RAGState) -> str:
    """Conditional edge after route_query: go to retrieve or generate directly."""
    if faiss_index_global is None or faiss_index_global.ntotal == 0:
        return "generate"
    # If route_query set docs_relevant=True, it means "direct" was chosen
    if state.get("docs_relevant"):
        return "generate"
    return "retrieve"


# --- Node: retrieve ---
# Performs the actual FAISS search.
def retrieve_node(state: RAGState) -> dict:
    search_query = state.get("search_query") or state["query"]
    trace = state.get("node_trace", []) + ["retrieve"]

    text_items = retrieve_top_text(search_query, k=4)
    image_items = retrieve_top_images(search_query, top_n=2)

    return {
        "retrieved_text": text_items,
        "retrieved_images": image_items,
        "sources": text_items + image_items,
        "search_query": search_query,
        "node_trace": trace,
    }


# --- Node: grade_documents ---
# Asks the LLM if the retrieved documents actually answer the question.
def grade_documents_node(state: RAGState) -> dict:
    query = state["query"]
    retrieved_text = state.get("retrieved_text", [])
    trace = state.get("node_trace", []) + ["grade_documents"]

    if not retrieved_text:
        return {"docs_relevant": False, "node_trace": trace}

    # Build a summary of what was retrieved
    docs_summary = "\n".join(
        [f"- [{item['source']}]: {item['content'][:200]}..." for item in retrieved_text[:4]]
    )

    response = llm.invoke(
        f"""You are a relevance grader. Given a user question and retrieved documents,
decide if the documents contain information relevant to answering the question.

Question: {query}

Retrieved documents:
{docs_summary}

Reply with EXACTLY one word: "relevant" or "irrelevant"
"""
    )
    decision = response.content.strip().lower()
    is_relevant = "irrelevant" not in decision

    return {"docs_relevant": is_relevant, "node_trace": trace}


def route_after_grading(state: RAGState) -> str:
    """Conditional edge after grade_documents: generate or rewrite."""
    if state.get("docs_relevant"):
        return "generate"
    # Allow max 2 retries
    if state.get("retry_count", 0) >= 2:
        return "generate"
    return "rewrite_query"


# --- Node: rewrite_query ---
# If docs weren't relevant, ask the LLM to reformulate the query.
def rewrite_query_node(state: RAGState) -> dict:
    query = state["query"]
    search_query = state.get("search_query") or query
    retry_count = state.get("retry_count", 0)
    trace = state.get("node_trace", []) + ["rewrite_query"]

    response = llm.invoke(
        f"""You are a query rewriter. The original search query didn't return relevant results.
Rewrite it to be more specific or use different keywords that might match document content better.

Original question: {query}
Previous search query: {search_query}

Reply with ONLY the rewritten query, nothing else."""
    )
    new_query = response.content.strip()

    return {
        "search_query": new_query,
        "retry_count": retry_count + 1,
        "node_trace": trace,
    }


# --- Node: generate ---
# Produces the final answer using retrieved context (if any).
def generate_node(state: RAGState) -> dict:
    query = state["query"]
    retrieved_text = state.get("retrieved_text", [])
    retrieved_images = state.get("retrieved_images", [])
    chat_history = state.get("chat_history", [])
    trace = state.get("node_trace", []) + ["generate"]

    # Build text context
    if retrieved_text:
        text_context = "\n\n---\n\n".join(
            [f"[Source: {item['source']}]\n{item['content']}" for item in retrieved_text]
        )
    else:
        text_context = "No documents were retrieved."

    # Build messages for the LLM
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert research assistant. You have the following context retrieved from the user's files:\n\n"
                f"{text_context}\n\n"
                "If images/video frames are attached, describe and analyze them to answer the prompt. "
                "Answer directly based ONLY on the context and provided images. Say if you don't know."
            )
        }
    ]

    # Add chat history (last 5 turns)
    for user_msg, bot_msg in chat_history[-5:]:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            clean_bot_msg = bot_msg.split("\n\n---\n### Sources & Exact Content Retrieved:")[0]
            messages.append({"role": "assistant", "content": clean_bot_msg})

    # Build user message with optional images
    user_content = [{"type": "text", "text": query}]
    for item in retrieved_images:
        if item.get("image_path") and os.path.exists(item["image_path"]):
            with open(item["image_path"], "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = item["image_path"].split(".")[-1].lower()
            ext = "jpeg" if ext == "jpg" else ext
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/{ext};base64,{img_b64}"}
            })

    messages.append({"role": "user", "content": user_content})

    response = groq_client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=messages,
        max_tokens=1024
    )

    return {
        "generation": response.choices[0].message.content,
        "node_trace": trace,
    }


# --- Build the Graph ---
graph_builder = StateGraph(RAGState)

graph_builder.add_node("route_query", route_query_node)
graph_builder.add_node("retrieve", retrieve_node)
graph_builder.add_node("grade_documents", grade_documents_node)
graph_builder.add_node("rewrite_query", rewrite_query_node)
graph_builder.add_node("generate", generate_node)

# Edges
graph_builder.add_edge(START, "route_query")
graph_builder.add_conditional_edges("route_query", route_after_routing, {"retrieve": "retrieve", "generate": "generate"})
graph_builder.add_edge("retrieve", "grade_documents")
graph_builder.add_conditional_edges("grade_documents", route_after_grading, {"generate": "generate", "rewrite_query": "rewrite_query"})
graph_builder.add_edge("rewrite_query", "retrieve")
graph_builder.add_edge("generate", END)

rag_graph = graph_builder.compile()

# --- Graph Visualization ---
def generate_graph_image():
    """Generate a PNG visualization of the LangGraph and save it to disk."""
    try:
        png_bytes = rag_graph.get_graph().draw_mermaid_png()
        with open(GRAPH_IMAGE_PATH, "wb") as f:
            f.write(png_bytes)
        print(f"Graph visualization saved to {GRAPH_IMAGE_PATH}")
        return GRAPH_IMAGE_PATH
    except Exception as e:
        print(f"Could not generate graph PNG (install pygraphviz or grandalf): {e}")
        # Fallback: return the Mermaid text so user can paste into mermaid.live
        try:
            mermaid_text = rag_graph.get_graph().draw_mermaid()
            fallback_path = "graph_mermaid.md"
            with open(fallback_path, "w") as f:
                f.write(f"```mermaid\n{mermaid_text}\n```\n")
            print(f"Mermaid graph saved to {fallback_path}")
            return None
        except Exception:
            return None

graph_image_path = generate_graph_image()


# --- GRADIO HANDLERS ---

def handle_question(query, chat_history):
    if not query.strip():
        return "", chat_history

    # Build initial state
    state = {
        "query": query,
        "search_query": query,
        "retrieved_text": [],
        "retrieved_images": [],
        "docs_relevant": False,
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "chat_history": chat_history,
        "node_trace": [],
    }

    try:
        result = rag_graph.invoke(state)

        answer = result.get("generation", "No answer generated.")
        sources = result.get("sources", [])
        node_trace = result.get("node_trace", [])

        # Build source display
        sources_md = ""
        if sources:
            sources_md = "\n\n---\n### Sources & Exact Content Retrieved:\n\n"
            icon_map = {"text": "PDF", "audio": "Audio", "image": "Image"}

            for item in sources:
                if item["type"] in ["text", "audio"]:
                    sources_md += f"**{icon_map.get(item['type'], 'Doc')} - {item['source']}**\n> {item['content']}\n\n"
                elif item["type"] == "image":
                    if item.get("image_path") and os.path.exists(item["image_path"]):
                        with open(item["image_path"], "rb") as f:
                            img_b64 = base64.b64encode(f.read()).decode()
                        ext = item["image_path"].split(".")[-1].lower()
                        ext = "jpeg" if ext == "jpg" else ext
                        sources_md += f"**Frame/Image - {item['source']}**\n\n"
                        sources_md += f"<img src='data:image/{ext};base64,{img_b64}' width='300' style='border-radius: 8px;'/>\n\n"

        # Show which nodes the graph traversed
        trace_md = f"\n\n`Graph path: {' -> '.join(node_trace)}`"

        final_answer = answer + sources_md + trace_md
        chat_history.append((query, final_answer))
        return "", chat_history

    except Exception as e:
        chat_history.append((query, f"Error: {str(e)}"))
        return "", chat_history

def save_chat_history(chat_history):
    if not chat_history:
        return "Chat is empty."
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(CONVERSATIONS_DIR, f"chat_{timestamp}.json")
    with open(file_path, "w") as f:
        json.dump(chat_history, f, indent=4)
    return f"Chat saved to {file_path}"


# --- GRADIO UI ---

with gr.Blocks(theme=gr.themes.Soft(), title="Adaptive RAG (LangGraph)") as app:

    gr.Markdown("""
    # Adaptive Multimodal RAG (LangGraph + FAISS)
    Upload **PDFs**, **Images**, **Audio**, and **Video**.
    *The graph routes queries, retrieves, grades relevance, rewrites if needed, then generates.*
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload Files")
            upload = gr.File(
                label="Upload files", file_count="multiple", type="filepath",
                file_types=[".pdf", ".jpg", ".jpeg", ".png", ".webp", ".mp3", ".wav", ".m4a", ".webm", ".mp4", ".avi", ".mov", ".mkv"]
            )
            status = gr.Textbox(label="Database Status", value="Ready to ingest files.", interactive=False, lines=6)
            process_btn = gr.Button("Process Files", variant="primary")
            process_btn.click(fn=process_all_files, inputs=[upload], outputs=[status])

            gr.Markdown("---")

            # Graph Visualization
            gr.Markdown("### LangGraph Visualization")
            if graph_image_path and os.path.exists(graph_image_path):
                gr.Image(value=graph_image_path, label="Agent Graph", show_label=True, interactive=False)
            else:
                gr.Markdown("*Graph image not available. Check `graph_mermaid.md` for Mermaid source.*")

            gr.Markdown("---")
            gr.Markdown("### Chat Management")
            save_btn = gr.Button("Save Conversation to JSON")
            save_status = gr.Textbox(show_label=False, interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("### Chat")
            chat = gr.Chatbot(label="Conversation", height=600, bubble_full_width=False)

            with gr.Row():
                user_input = gr.Textbox(placeholder="Ask anything about your uploaded files...", label="Your question", scale=4)
                send_btn = gr.Button("Send", variant="primary", scale=1)

            user_input.submit(fn=handle_question, inputs=[user_input, chat], outputs=[user_input, chat])
            send_btn.click(fn=handle_question, inputs=[user_input, chat], outputs=[user_input, chat])

            save_btn.click(fn=save_chat_history, inputs=[chat], outputs=[save_status])

            clear_btn = gr.Button("Clear chat", variant="secondary")
            clear_btn.click(lambda: [], outputs=[chat])

if __name__ == "__main__":
    app.launch(debug=True)
