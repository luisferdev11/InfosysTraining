"""
Gradio interface for the Web Browser Agent.

Provides a web UI to:
  - Ask questions about any URL
  - Compare multiple websites
  - Control crawl depth and max pages
  - Ask follow-up questions using session memory
"""

import uuid
import gradio as gr
from langgraph.checkpoint.memory import MemorySaver

from web_browser_agent import builder

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


def _format_history(history):
    """Format conversation history as Markdown."""
    if not history:
        return "*Your results will appear here.*"

    md = ""
    for i, (q, a) in enumerate(history, 1):
        md += f"---\n\n**You:** {q}\n\n**Agent:**\n\n{a}\n\n"
    return md


def respond(message, history_json, crawl_depth, max_pages, thread_id):
    """Process a user message through the Web Browser Agent."""
    if not message or not message.strip():
        return "", history_json, _format_history(history_json), thread_id

    if not thread_id:
        thread_id = str(uuid.uuid4())

    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = graph.invoke(
            {
                "session_id": thread_id,
                "query": message.strip(),
                "crawl_depth": int(crawl_depth),
                "max_pages": int(max_pages),
                "pages": [],
            },
            config,
        )
        answer = result.get("answer", "No answer generated.")
    except Exception as e:
        answer = f"**Error:** {e}"

    history = history_json or []
    history.append((message, answer))

    return "", history, _format_history(history), thread_id


def clear_session():
    """Reset the conversation and start a new session."""
    return [], "*Your results will appear here.*", "", str(uuid.uuid4())


# -- Gradio UI ----------------------------------------------------------------

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Web Browser Agent",
) as app:

    # Hidden state
    thread_id_box = gr.Textbox(value="", visible=False)
    history_state = gr.State([])

    gr.Markdown(
        "# Web Browser Agent\n"
        "Ask questions about any website. The agent will scrape the page, "
        "optionally crawl deeper using priority-based search, and answer "
        "your question using RAG.\n\n"
        "**Examples:**\n"
        "- `Visit https://example.com and summarize their main services`\n"
        "- `Compare https://site1.com and https://site2.com in terms of pricing`\n"
        "- Follow up with questions about already-scraped content"
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Settings")

            crawl_depth = gr.Slider(
                minimum=0,
                maximum=7,
                value=0,
                step=1,
                label="Crawl Depth",
                info="0 = scrape only the given URL(s). Higher = follow links deeper.",
            )

            max_pages = gr.Slider(
                minimum=1,
                maximum=30,
                value=10,
                step=1,
                label="Max Pages to Crawl",
                info="Cap on total pages visited during crawling.",
            )

            gr.Markdown("---")
            gr.Markdown("### Query")
            msg_input = gr.Textbox(
                label="Your message",
                placeholder="e.g. Visit https://example.com and tell me what they do",
                lines=3,
            )
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                clear_btn = gr.Button("New Session", variant="secondary")

            gr.Markdown(
                "---\n### How it works\n"
                "1. **Parse** your message for URLs and intent\n"
                "2. **Scrape** each URL with a headless browser\n"
                "3. **Crawl** deeper if depth > 0 (priority BFS)\n"
                "4. **Index** content into a vector store\n"
                "5. **Answer** using RAG retrieval + LLM\n\n"
                "Follow-up questions reuse the existing index."
            )

        with gr.Column(scale=3):
            gr.Markdown("### Results")
            output_display = gr.Markdown(
                value="*Your results will appear here.*"
            )

    # Wire events
    send_btn.click(
        fn=respond,
        inputs=[msg_input, history_state, crawl_depth, max_pages, thread_id_box],
        outputs=[msg_input, history_state, output_display, thread_id_box],
    )

    msg_input.submit(
        fn=respond,
        inputs=[msg_input, history_state, crawl_depth, max_pages, thread_id_box],
        outputs=[msg_input, history_state, output_display, thread_id_box],
    )

    clear_btn.click(
        fn=clear_session,
        outputs=[history_state, output_display, msg_input, thread_id_box],
    )


if __name__ == "__main__":
    app.launch(debug=True, server_name="0.0.0.0")
