"""
Gradio interface for the Humanized Research Paper Generator.

Provides a web UI to:
  - Enter a research topic and optionally upload PDFs
  - Review and approve/revise the research plan (human-in-the-loop)
  - Review and approve/revise the humanized draft
  - Download the final paper as Markdown
"""

import uuid
import tempfile
import gradio as gr
from langgraph.checkpoint.memory import MemorySaver

from paper_generator_agent import builder

memory = MemorySaver()
graph = builder.compile(
    interrupt_before=["human_feedback", "human_review"],
    checkpointer=memory,
)


def format_plan(plan: dict) -> str:
    if not plan:
        return "*No plan generated yet.*"

    title = plan.get("title", "Untitled")
    sections = plan.get("sections", [])
    queries = plan.get("search_queries", [])

    md = f"## Proposed Title\n\n**{title}**\n\n"
    md += "## Sections\n\n"
    for i, sec in enumerate(sections, 1):
        md += f"**{i}. {sec['name']}**  \n"
        md += f"   {sec['description']}  \n"
        md += f"   *Search query:* `{sec['search_query']}`\n\n"

    md += "## General Search Queries\n\n"
    for q in queries:
        md += f"- `{q}`\n"

    return md


def on_generate(topic, files):
    if not topic or not topic.strip():
        return "", "", "*Please enter a research topic.*", "Waiting for topic.", gr.update(), gr.update()

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    doc_paths = []
    if files:
        doc_paths = [f if isinstance(f, str) else f.name for f in files]

    initial_state = {
        "topic": topic.strip(),
        "session_id": thread_id,
        "uploaded_doc_paths": doc_paths,
        "raw_sources": [],
        "section_drafts": [],
    }

    try:
        graph.invoke(initial_state, config)
    except Exception as e:
        return "", "", f"**Error:** {e}", "Error during planning.", gr.update(), gr.update()

    state = graph.get_state(config)
    plan = state.values.get("research_plan", {})

    return (
        thread_id,
        "plan_review",
        format_plan(plan),
        "Plan generated. Review it, then approve or provide feedback below.",
        gr.update(interactive=True, placeholder="Leave empty to approve, or type feedback to revise the plan..."),
        gr.update(interactive=True),
    )


def on_submit_feedback(feedback_text, thread_id, phase):
    if not thread_id:
        return thread_id, phase, "*Start by generating a paper first.*", "No active session.", gr.update(), gr.update(), gr.update()

    config = {"configurable": {"thread_id": thread_id}}
    feedback_value = feedback_text.strip() if feedback_text and feedback_text.strip() else "approve"

    # Write to the correct feedback field depending on the current phase
    if phase == "plan_review":
        graph.update_state(config, {"plan_feedback": feedback_value})
    else:
        graph.update_state(config, {"draft_feedback": feedback_value})

    try:
        graph.invoke(None, config)
    except Exception as e:
        return thread_id, phase, f"**Error:** {e}", f"Error during {phase}.", gr.update(), gr.update(), gr.update()

    state = graph.get_state(config)
    next_nodes = state.next

    if next_nodes and "human_feedback" in next_nodes:
        plan = state.values.get("research_plan", {})
        return (
            thread_id,
            "plan_review",
            format_plan(plan),
            "Plan revised. Review again, then approve or provide more feedback.",
            gr.update(placeholder="Leave empty to approve, or type feedback..."),
            gr.update(),
            gr.update(visible=False),
        )

    elif next_nodes and "human_review" in next_nodes:
        draft = state.values.get("humanized_draft", "")
        refs = state.values.get("global_references", [])
        if refs:
            draft += "\n\n---\n\n## References\n\n"
            for i, source in enumerate(refs, 1):
                draft += f"[{i}] {source}  \n"
        return (
            thread_id,
            "draft_review",
            draft,
            "Draft generated and humanized. Review it, then approve or request changes.",
            gr.update(placeholder="Leave empty to approve, or type revision requests..."),
            gr.update(),
            gr.update(visible=False),
        )

    else:
        final = state.values.get("final_paper", "")
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", prefix="paper_", delete=False, dir=tempfile.gettempdir()
        )
        tmp.write(final)
        tmp.close()

        return (
            thread_id,
            "complete",
            final,
            "Paper complete! You can download it below.",
            gr.update(placeholder="", interactive=False),
            gr.update(interactive=False),
            gr.update(visible=True, value=tmp.name),
        )


# ── Gradio UI ────────────────────────────────────────────────────────────────

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Humanized Research Paper Generator",
) as app:

    # Hidden state stored as simple strings (avoids gr.State dict schema bug on Python 3.9)
    thread_id_box = gr.Textbox(value="", visible=False)
    phase_box = gr.Textbox(value="", visible=False)

    gr.Markdown(
        "# Humanized Research Paper Generator\n"
        "Generate JCR-style academic papers with RAG over ArXiv, Web, Wikipedia, "
        "and your own PDFs — then humanize the output."
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input")
            topic_input = gr.Textbox(
                label="Research Topic",
                placeholder="e.g. Impact of Large Language Models on Scientific Research",
                lines=2,
            )
            file_upload = gr.File(
                label="Upload PDFs (optional)",
                file_count="multiple",
                file_types=[".pdf"],
            )
            generate_btn = gr.Button("Generate Paper", variant="primary")

            gr.Markdown("---")
            gr.Markdown("### Status")
            status_box = gr.Textbox(
                label="Current Phase",
                value="Enter a topic and click 'Generate Paper' to begin.",
                interactive=False,
                lines=2,
            )

            gr.Markdown("---")
            gr.Markdown("### Feedback")
            feedback_input = gr.Textbox(
                label="Your Feedback",
                placeholder="Leave empty to approve, or type feedback...",
                lines=3,
                interactive=False,
            )
            submit_btn = gr.Button("Submit Feedback", variant="primary", interactive=False)

            gr.Markdown("---")
            download_file = gr.File(label="Download Paper", visible=False)

        with gr.Column(scale=2):
            gr.Markdown("### Output")
            output_display = gr.Markdown(value="*Your paper will appear here after generation.*")

    generate_btn.click(
        fn=on_generate,
        inputs=[topic_input, file_upload],
        outputs=[thread_id_box, phase_box, output_display, status_box, feedback_input, submit_btn],
    )

    submit_btn.click(
        fn=on_submit_feedback,
        inputs=[feedback_input, thread_id_box, phase_box],
        outputs=[thread_id_box, phase_box, output_display, status_box, feedback_input, submit_btn, download_file],
    )


if __name__ == "__main__":
    app.launch(debug=True, server_name="0.0.0.0")
