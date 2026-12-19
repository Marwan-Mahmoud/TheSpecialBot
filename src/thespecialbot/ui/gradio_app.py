"""Gradio chat interface with isolated, short-term session memory."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

logger = logging.getLogger("thespecialbot.ui")

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_USER_AVATAR = _ASSETS_DIR / "user.svg"
_BOT_AVATAR = _ASSETS_DIR / "bot.svg"
_TRASH_ICON = _ASSETS_DIR / "trash.svg"

HEADER_HTML = """
<div class="tsb-header">
  <div class="tsb-crest" aria-hidden="true">⚽</div>
  <div class="tsb-heading">
    <h1 class="tsb-title">TheSpecialBot</h1>
    <p class="tsb-tagline">Football intelligence &middot; players, clubs, matches &amp; history</p>
  </div>
  <span class="tsb-pill">Matchday ready</span>
</div>
"""

FOOTER_HTML = """
<div class="tsb-footer">
  <span>
    Press <kbd>Enter</kbd> to send &middot; <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
  </span>
  <span>Conversation memory is temporary and scoped to this browser session.</span>
</div>
"""

WELCOME_MARKDOWN = """
### ⚽ Ask me anything about football

I dig through curated football data, read-only stats queries, and the live web
to answer your questions with receipts.

Pick a question below or type your own — kick-off is yours.
"""

EXAMPLE_PROMPTS = [
    {
        "text": "Who won the 2022 FIFA World Cup and who scored in the final?",
        "display_text": "🏆 Who won the 2022 FIFA World Cup?",
    },
    {
        "text": "Which national team has won the most World Cup titles?",
        "display_text": "🌍 Which country has won the most World Cups?",
    },
    {
        "text": "Who are the top scorers in Premier League history?",
        "display_text": "👑 Top scorers in Premier League history",
    },
    {
        "text": "Tell me about Pep Guardiola's managerial career and major trophies.",
        "display_text": "🧠 Pep Guardiola's managerial career",
    },
]

FOOTBALL_CSS = """

/* ---- App shell: centered, ChatGPT/Gemini-style column ---- */
body {
    background-image:
        radial-gradient(circle at 12% 0%, rgba(34, 197, 94, 0.1), transparent 42%),
        radial-gradient(circle at 88% 6%, rgba(16, 185, 129, 0.08), transparent 38%) !important;
    background-attachment: fixed !important;
}
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    padding: 14px 18px 10px !important;
}

/* ---- Header ---- */
#app-header {
    padding: 0 !important;
    background: transparent !important;
}
.tsb-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 2px 4px;
}
.tsb-crest {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 42px;
    height: 42px;
    border-radius: 14px;
    font-size: 23px;
    line-height: 1;
    background: linear-gradient(135deg, #15803d 0%, #22c55e 55%, #86efac 100%);
    box-shadow: 0 8px 20px rgba(21, 128, 61, 0.28);
}
.tsb-heading {
    flex: 1;
    min-width: 0;
}
.tsb-title {
    margin: 0;
    font-size: 1.28rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
    color: var(--body-text-color);
}
.tsb-tagline {
    margin: 2px 0 0;
    font-size: 0.82rem;
    color: var(--body-text-color-subdued);
}
.tsb-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #15803d;
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.35);
    white-space: nowrap;
}
.tsb-pill::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.22);
}
@media (max-width: 640px) {
    .tsb-pill {
        display: none;
    }
}
#app-header-row {
    align-items: center !important;
    gap: 8px !important;
}
#clear-chat {
    width: 42px !important;
    height: 42px !important;
    min-width: 42px !important;
    padding: 0 !important;
    border-radius: 14px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--block-background-fill) !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
    font-size: 0 !important;
    flex: 0 0 auto !important;
    align-self: center !important;
}
#clear-chat:hover {
    border-color: #dc2626 !important;
    background: rgba(220, 38, 38, 0.08) !important;
}
#clear-chat .button-icon {
    width: 18px !important;
    height: 18px !important;
    margin-right: 0 !important;
}
#clear-chat .button-icon img,
#clear-chat img {
    width: 18px !important;
    height: 18px !important;
    object-fit: contain;
}

/* ---- Chat surface ---- */
#football-chat {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
#football-chat .bubble-wrap {
    padding-top: 4px !important;
}
#football-chat .message-wrap {
    gap: 0 !important;
}
#football-chat .message-row.bubble {
    margin: 8px 4px !important;
    max-width: 100% !important;
    align-self: stretch !important;
}
#football-chat .message-row.with_avatar.user-row,
#football-chat .message-row.with_avatar.bot-row {
    margin-left: 4px !important;
    margin-right: 4px !important;
}

/* User bubbles: pitch-green, right aligned */
#football-chat .message-row .message.user {
    background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 20px 20px 6px 20px !important;
    padding: 9px 16px !important;
    box-shadow: 0 6px 16px rgba(21, 128, 61, 0.24) !important;
    max-width: 70%;
}
#football-chat .message-row .message.user *,
#football-chat .message-row .message.user p {
    color: #ffffff !important;
}
#football-chat .message-row .message.user a {
    color: #ecfdf5 !important;
}

/* Assistant answers: clean, open ChatGPT-style blocks */
#football-chat .message-row .message.bot {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 4px 4px 8px !important;
    border-radius: 12px !important;
    max-width: 100%;
}

/* Hide Gradio's built-in chat toolbar: it floats over the first message avatar,
   so the clear control now lives in the header instead (#clear-chat). */
#football-chat .icon-button-wrapper.top-panel {
    display: none !important;
}

/* Empty state: welcome copy + clickable football prompt cards */
#football-chat .placeholder {
    padding: 0 12px !important;
    text-align: center;
}
#football-chat .placeholder .prose {
    max-width: 620px;
}
#football-chat .examples {
    max-width: 900px !important;
    padding: 18px !important;
    gap: 14px !important;
    grid-template-columns: repeat(2, 1fr);
    margin-bottom: 10px;
}
#football-chat .example {
    border-radius: 20px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--block-background-fill) !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
    padding: 16px !important;
    transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease !important;
}
#football-chat .example:hover {
    transform: translateY(-2px) !important;
    border-color: #22c55e !important;
    background: rgba(34, 197, 94, 0.07) !important;
}
#football-chat .example-text {
    font-weight: 600 !important;
}

/* ---- Composer: rounded input with a small icon send button ---- */
#composer {
    margin-top: 2px !important;
    padding: 6px 8px 6px 18px !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 28px !important;
    background: var(--block-background-fill) !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.08) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
    max-width: 75%;
}
#composer:focus-within {
    border-color: var(--color-accent) !important;
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18), 0 10px 28px rgba(15, 23, 42, 0.08) !important;
}
#composer .input-container {
    align-items: center !important;
    gap: 10px !important;
}
#composer textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 9px 0 !important;
    font-size: 0.98rem !important;
    line-height: 1.5 !important;
    color: var(--body-text-color) !important;
}
#composer textarea::placeholder {
    color: var(--body-text-color-subdued) !important;
}
#composer .submit-button {
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    border-radius: 50% !important;
    padding: 0 !important;
    background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 14px rgba(21, 128, 61, 0.32) !important;
    transition: transform 0.12s ease, filter 0.12s ease !important;
}
#composer .submit-button:hover {
    background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
    transform: translateY(-1px) !important;
    filter: brightness(1.03);
}
#composer .submit-button:active {
    transform: translateY(0) !important;
}
#composer .submit-button svg {
    width: 19px !important;
    height: 19px !important;
}

/* ---- Footer hints ---- */
#app-footer {
    padding: 0 !important;
    background: transparent !important;
}
.tsb-footer {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 4px 14px;
    padding: 2px 6px 0;
    font-size: 0.72rem;
    color: var(--body-text-color-subdued);
    text-align: center;
}
.tsb-footer kbd {
    padding: 1px 5px;
    border-radius: 5px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    font-family: var(--font-mono);
    font-size: 0.68rem;
}
"""


def stream_answer(runtime, message, history, thread_id):
    """Yield UI updates for one chat turn.

    Each yielded tuple is ``(cleared_message, history, thread_id)``. The human
    message is yielded before the agent runs so it appears in the UI
    immediately, even when the agent takes a long time to answer.
    """
    history = list(history or [])
    thread_id = thread_id or str(uuid.uuid4())
    message = (message or "").strip()
    if not message:
        yield "", history, thread_id
        return

    history = [*history, {"role": "user", "content": message}]
    yield "", history, thread_id

    try:
        answer = runtime.answer(message, thread_id)
    except Exception as exc:
        from langgraph.errors import GraphRecursionError

        if isinstance(exc, GraphRecursionError):
            logger.warning("Agent turn stopped at the configured recursion limit.")
            answer = (
                "I couldn't complete that request within the configured reasoning "
                "limit. Try narrowing the question."
            )
        else:
            logger.error("Agent request failed (%s).", type(exc).__name__)
            answer = (
                "Something went wrong while processing your request. "
                "Please try again later."
            )

    history = [*history, {"role": "assistant", "content": answer}]
    yield "", history, thread_id


def create_theme():
    """Build the football-inspired Gradio theme."""
    import gradio as gr

    return gr.themes.Soft(
        primary_hue=gr.themes.colors.green,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill="*neutral_50",
        body_background_fill_dark="*neutral_900",
        block_background_fill="white",
        block_background_fill_dark="*neutral_800",
        block_label_background_fill="*primary_50",
        block_label_background_fill_dark="*primary_900",
        block_label_text_color="*primary_700",
        block_label_text_color_dark="*primary_200",
        input_background_fill="white",
        input_background_fill_dark="*neutral_800",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_500",
        button_primary_text_color="white",
        chatbot_text_size="*text_md",
        border_color_primary="*neutral_200",
        border_color_primary_dark="*neutral_700",
    )


def create_demo(runtime):
    import gradio as gr

    def respond(message, history, thread_id):
        yield from stream_answer(runtime, message, history, thread_id)

    def respond_to_example(evt, history, thread_id):
        example = evt.value
        text = example.get("text", "") if isinstance(example, dict) else str(example or "")
        yield from stream_answer(runtime, text, history, thread_id)

    respond_to_example.__annotations__["evt"] = gr.SelectData

    def clear_conversation():
        # A new thread ID is allocated on the next message. Previous checkpoints
        # remain private to this browser session and are reclaimed with the process.
        return [], None, ""

    with gr.Blocks(title="TheSpecialBot — Football Assistant") as demo:
        with gr.Row(elem_id="app-header-row"):
            gr.HTML(HEADER_HTML, elem_id="app-header", scale=1)
            clear_button = gr.Button(
                value="Clear chat",
                icon=str(_TRASH_ICON),
                size="sm",
                variant="secondary",
                elem_id="clear-chat",
                scale=0,
                min_width=42,
            )
        chatbot = gr.Chatbot(
            elem_id="football-chat",
            show_label=False,
            container=False,
            layout="bubble",
            height="calc(100vh - 235px)",
            min_height=360,
            buttons=["copy"],
            avatar_images=(str(_USER_AVATAR), str(_BOT_AVATAR)),
            placeholder=WELCOME_MARKDOWN,
            examples=EXAMPLE_PROMPTS,
            allow_file_downloads=False,
        )
        session_thread_id = gr.State(value=None)
        message = gr.Textbox(
            elem_id="composer",
            show_label=False,
            container=False,
            placeholder="Message TheSpecialBot…",
            lines=1,
            max_lines=6,
            submit_btn=True,
            autofocus=True,
        )
        gr.HTML(FOOTER_HTML, elem_id="app-footer")

        message.submit(
            respond,
            inputs=[message, chatbot, session_thread_id],
            outputs=[message, chatbot, session_thread_id],
        )
        chatbot.example_select(
            respond_to_example,
            inputs=[chatbot, session_thread_id],
            outputs=[message, chatbot, session_thread_id],
        )
        clear_button.click(
            clear_conversation,
            inputs=None,
            outputs=[chatbot, session_thread_id, message],
        )
        chatbot.clear(
            clear_conversation,
            inputs=None,
            outputs=[chatbot, session_thread_id, message],
        )

    return demo


def launch(runtime=None, **kwargs):
    from thespecialbot.application import build_runtime

    runtime = runtime or build_runtime()
    demo = create_demo(runtime)
    if kwargs.get("theme") is None:
        kwargs["theme"] = create_theme()
    if kwargs.get("css") is None:
        kwargs["css"] = FOOTBALL_CSS
    demo.queue()
    demo.launch(**kwargs)
    return demo
