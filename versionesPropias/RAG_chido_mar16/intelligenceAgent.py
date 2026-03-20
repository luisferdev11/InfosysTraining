# -*- coding: utf-8 -*-
"""
Local Multimodal AI RAG Assistant
Supports: PDFs, Images, Audio (Whisper), and Video (Frame Extraction).
Features: FAISS Persistence, Exact Chunk Viewing, Chat Memory, and JSON Export.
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

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from groq import Groq

# Load environment variables from .env
load_dotenv()
if not os.environ.get("GROQ_API_KEY"):
    raise ValueError("⚠️ GROQ_API_KEY not found. Please add it to your .env file.")

groq_client = Groq()

print("⏳ Loading CLIP model...")
# clip-ViT-B-32 via sentence-transformers:
clip_model = SentenceTransformer("clip-ViT-B-32")
EMBEDDING_DIM = 512
print(f"✅ CLIP ready. Embedding dim: {EMBEDDING_DIM}")

# --- PERSISTENCE SETTINGS ---
FAISS_INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "metadata.json"
FRAMES_DIR = "extracted_frames"
CONVERSATIONS_DIR = "conversations"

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
    print(f"📄 {os.path.basename(file_path)} → {len(chunks)} chunks")
    return chunks

def transcribe_audio(audio_path):
    file_name = os.path.basename(audio_path)
    with open(audio_path, "rb") as f:
        transcription = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f,
            response_format="text"
        )
    print(f"🎙️ {file_name} transcribed ({len(transcription)} chars)")
    return Document(
        page_content=f"[Audio transcript: {file_name}]\n{transcription}",
        metadata={"source": file_name, "type": "audio"}
    )

def process_video(video_path, num_frames=5):
    """Extracts evenly spaced frames from a video to be processed as images."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.basename(video_path)
    frame_paths =[]

    if total_frames > 0:
        for i in range(num_frames):
            frame_id = i * (total_frames // num_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if ret:
                # Save frame temporarily to embed and display later
                frame_path = os.path.join(FRAMES_DIR, f"{video_name}_frame_{i}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
    cap.release()
    print(f"🎞️ {video_name} → {len(frame_paths)} frames extracted")
    return frame_paths

# --- VECTOR STORE MANAGEMENT ---

def load_vector_store():
    """Loads FAISS index and metadata from disk if they exist."""
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f)
            print(f"✅ Loaded existing DB with {index.ntotal} items.")
            return index, metadata
        except Exception as e:
            print(f"⚠️ Could not load existing DB: {e}. Starting fresh.")
    return None,[]

def save_vector_store(index, metadata):
    """Saves FAISS index and metadata to disk."""
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f)
    print("💾 Vector store saved to disk.")

# Initialize global state
faiss_index_global, metadata_store_global = load_vector_store()

def build_multimodal_index(text_chunks, image_paths, audio_docs):
    global faiss_index_global, metadata_store_global
    
    all_vectors = []
    new_metadata =[]

    # Process Text
    for chunk in text_chunks:
        try:
            vector = embed_text(chunk.page_content)
            all_vectors.append(vector)
            new_metadata.append({
                "type": "text",
                "content": chunk.page_content,
                "source": os.path.basename(chunk.metadata.get("source", "unknown")),
                "image_path": None
            })
        except Exception as e:
            print(f"⚠️ Skipped text chunk: {e}")

    # Process Images & Video Frames
    for image_path in image_paths:
        try:
            vector = embed_image(image_path)
            file_name = os.path.basename(image_path)
            all_vectors.append(vector)
            new_metadata.append({
                "type": "image",
                "content": f"[Image/Frame: {file_name}]",
                "source": file_name,
                "image_path": image_path
            })
        except Exception as e:
            print(f"⚠️ Skipped image {image_path}: {e}")

    # Process Audio
    for doc in audio_docs:
        try:
            vector = embed_text(doc.page_content)
            all_vectors.append(vector)
            new_metadata.append({
                "type": "audio",
                "content": doc.page_content,
                "source": os.path.basename(doc.metadata.get("source", "unknown")),
                "image_path": None
            })
        except Exception as e:
            print(f"⚠️ Skipped audio doc: {e}")

    if not all_vectors:
        return "⚠️ No valid data could be embedded from these files."

    vectors_matrix = np.stack(all_vectors)

    # Append to existing index or create new
    if faiss_index_global is None:
        faiss_index_global = faiss.IndexFlatIP(EMBEDDING_DIM)
    
    faiss_index_global.add(vectors_matrix)
    metadata_store_global.extend(new_metadata)

    # Persist to disk
    save_vector_store(faiss_index_global, metadata_store_global)
    
    return f"✅ Knowledge base updated!\nAdded {len(new_metadata)} items. Total items: {faiss_index_global.ntotal}"

def process_all_files(uploaded_files):
    if not uploaded_files:
        return "⚠️ No files received."

    text_chunks, image_paths, audio_docs = [], [], []
    log =[]

    for file_path in uploaded_files:
        name = os.path.basename(file_path).lower()
        try:
            if name.endswith(".pdf"):
                text_chunks.extend(process_pdf(file_path))
                log.append(f"📄 {name} processed.")
            elif name.endswith((".jpg", ".jpeg", ".png", ".webp")):
                image_paths.append(file_path)
                log.append(f"🖼️ {name} processed.")
            elif name.endswith((".mp4", ".avi", ".mov", ".mkv")):
                frames = process_video(file_path)
                image_paths.extend(frames)
                log.append(f"🎞️ {name} → {len(frames)} frames extracted.")
            elif name.endswith((".mp3", ".wav", ".m4a", ".webm")):
                audio_docs.append(transcribe_audio(file_path))
                log.append(f"🎙️ {name} transcribed.")
            else:
                log.append(f"⚠️ {name} → unsupported, skipped")
        except Exception as e:
            log.append(f"❌ {name} → {str(e)}")

    status_msg = build_multimodal_index(text_chunks, image_paths, audio_docs)
    return "\n".join(log) + f"\n\n{status_msg}"

# --- RETRIEVAL & CHAT ---

def retrieve_top_text(query, k=4):
    query_vector = embed_text(query).reshape(1, -1)
    distances, indices = faiss_index_global.search(query_vector, k)
    
    results =[]
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            item = dict(metadata_store_global[idx])
            item["score"] = float(distances[0][i])
            results.append(item)
    return results

def retrieve_top_images(query, top_n=2):
    image_items = [item for item in metadata_store_global if item["type"] == "image"]
    if not image_items:
        return[]

    query_vector = embed_text(query).reshape(1, -1)
    best_images =[]
    
    for item in image_items:
        item_idx = metadata_store_global.index(item)
        image_vector = faiss_index_global.reconstruct(item_idx).reshape(1, -1)
        score = float(np.dot(query_vector.flatten(), image_vector.flatten()))
        best_images.append((score, item))

    best_images.sort(key=lambda x: x[0], reverse=True)
    return [item for score, item in best_images[:top_n]]

def answer_question(query, chat_history):
    if faiss_index_global is None or faiss_index_global.ntotal == 0:
        return "⚠️ Please upload and process some documents first."

    # 1. Retrieve
    all_retrieved = retrieve_top_text(query, k=4)
    text_audio_items = [i for i in all_retrieved if i["type"] != "image"]
    image_items = retrieve_top_images(query, top_n=2)

    # 2. Build Context
    text_context = "\n\n---\n\n".join(
        [f"[Source: {item['source']}]\n{item['content']}" for item in text_audio_items]
    ) if text_audio_items else "No text context found."

    # 3. System Prompt
    messages =[{
        "role": "system",
        "content": (
            "You are an expert research assistant. You have the following context retrieved from the user's files:\n\n"
            f"{text_context}\n\n"
            "If images/video frames are attached, describe and analyze them to answer the prompt. "
            "Answer directly based ONLY on the context and provided images. Say if you don't know."
        )
    }]

    # 4. Memory (last 5 turns = 10 messages)
    for user_msg, bot_msg in chat_history[-5:]:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            # Strip out the long exact-source markdown from history so we don't blow up the context window
            clean_bot_msg = bot_msg.split("\n\n---\n### 🔍 Sources & Exact Content Retrieved:")[0]
            messages.append({"role": "assistant", "content": clean_bot_msg})

    # 5. Current User Prompt + Raw Images
    user_content = [{"type": "text", "text": query}]
    for item in image_items:
        if os.path.exists(item["image_path"]):
            with open(item["image_path"], "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = item["image_path"].split(".")[-1].lower()
            ext = "jpeg" if ext == "jpg" else ext
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/{ext};base64,{img_b64}"}
            })

    messages.append({"role": "user", "content": user_content})

    # 6. Call Groq
    response = groq_client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=messages,
        max_tokens=1024
    )
    answer = response.choices[0].message.content

    # 7. Append Exact Content & Sources to Response
    sources_md = "\n\n---\n### 🔍 Sources & Exact Content Retrieved:\n\n"
    
    icon_map = {"text": "📄", "audio": "🎙️"}
    for item in text_audio_items:
        sources_md += f"**{icon_map.get(item['type'], '📄')} {item['source']}**\n"
        sources_md += f"> {item['content']}\n\n"

    for item in image_items:
        if os.path.exists(item["image_path"]):
            with open(item["image_path"], "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            ext = item["image_path"].split(".")[-1].lower()
            ext = "jpeg" if ext == "jpg" else ext
            sources_md += f"**🎞️/🖼️ {item['source']}**\n\n"
            sources_md += f"<img src='data:image/{ext};base64,{img_b64}' width='300' style='border-radius: 8px;'/>\n\n"

    return answer + sources_md

def handle_question(query, chat_history):
    if not query.strip():
        return "", chat_history
    
    try:
        answer = answer_question(query, chat_history)
        chat_history.append((query, answer))
        return "", chat_history
    except Exception as e:
        chat_history.append((query, f"❌ Error: {str(e)}"))
        return "", chat_history

def save_chat_history(chat_history):
    if not chat_history:
        return "⚠️ Chat is empty."
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(CONVERSATIONS_DIR, f"chat_{timestamp}.json")
    with open(file_path, "w") as f:
        json.dump(chat_history, f, indent=4)
    return f"✅ Chat saved successfully to `{file_path}`"


# --- GRADIO UI ---

with gr.Blocks(theme=gr.themes.Soft(), title="Multimodal RAG Local") as app:
    
    gr.Markdown("""
    # 🧠 Local Multimodal RAG Assistant
    Upload **PDFs**, **Images**, **Audio**, and **Video**. 
    *Powered by FAISS (Persistent), Groq, Whisper, and CLIP.*
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Step 1: Upload Files")
            upload = gr.File(
                label="Upload files",
                file_count="multiple",
                file_types=[".pdf", ".jpg", ".jpeg", ".png", ".webp", 
                            ".mp3", ".wav", ".m4a", ".webm",
                            ".mp4", ".avi", ".mov", ".mkv"],
                type="filepath"
            )
            status = gr.Textbox(label="Database Status", value="Ready to ingest files.", interactive=False, lines=6)
            process_btn = gr.Button("📥 Process Files", variant="primary")
            process_btn.click(fn=process_all_files, inputs=[upload], outputs=[status], api_name="process_files")

            gr.Markdown("---")
            gr.Markdown("### 💾 Chat Management")
            save_btn = gr.Button("📥 Save Conversation to JSON")
            save_status = gr.Textbox(show_label=False, interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("### 💬 Step 2: Chat")
            chat = gr.Chatbot(label="Conversation", height=600, bubble_full_width=False)

            with gr.Row():
                user_input = gr.Textbox(placeholder="e.g. What happens at 0:15 in the video?", label="Your question", scale=4)
                send_btn = gr.Button("Send 🚀", variant="primary", scale=1)

            user_input.submit(fn=handle_question, inputs=[user_input, chat], outputs=[user_input, chat], api_name="submit_question")
            send_btn.click(fn=handle_question, inputs=[user_input, chat], outputs=[user_input, chat], api_name="send_question")

            save_btn.click(fn=save_chat_history, inputs=[chat], outputs=[save_status], api_name="save_chat")

            clear_btn = gr.Button("🗑️ Clear chat", variant="secondary")
            clear_btn.click(lambda: [], outputs=[chat], api_name="clear_chat")

if __name__ == "__main__":
    app.launch(debug=True)
