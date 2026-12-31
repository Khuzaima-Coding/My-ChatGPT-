from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import streamlit as st

try:
    from frontend.api_client import APIError, ChatAPIClient
except ModuleNotFoundError:
    from api_client import APIError, ChatAPIClient


STYLES_PATH = Path(__file__).resolve().parent / "styles.css"


def _apply_theme(theme: str) -> None:
    css = STYLES_PATH.read_text(encoding="utf-8")
    if theme == "light":
        override = """
        :root {
          --bg-main: #ffffff !important;
          --bg-sidebar: #f9f9f9 !important;
          --bg-surface: #f4f4f4 !important;
          --bg-hover: #ececec !important;
          --bg-user-msg: #f4f4f4 !important;
          --text-primary: #0d0d0d !important;
          --text-secondary: #5d5d5d !important;
          --border-subtle: rgba(0, 0, 0, 0.09) !important;
        }
        """
    else:
        override = ""
    st.markdown(f"<style>{css}\n{override}</style>", unsafe_allow_html=True)


def _init_state() -> None:
    defaults = {
        "theme": "dark",
        "active_conversation_id": None,
        "messages": [],
        "selected_model": None,
        "pending_retry": None,
        "api_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_conversation(client: ChatAPIClient, conversation_id: str) -> None:
    detail = client.get_conversation(conversation_id)
    st.session_state.active_conversation_id = detail["conversation_id"]
    st.session_state.messages = detail.get("messages", [])
    st.session_state.pending_retry = None
    st.session_state.api_error = None


def _start_new_chat() -> None:
    st.session_state.active_conversation_id = None
    st.session_state.messages = []
    st.session_state.pending_retry = None
    st.session_state.api_error = None


def _stream_turn(
    client: ChatAPIClient,
    *,
    prompt: str,
    message_id: str,
    model: str,
) -> None:
    # Create a conversation lazily on the first message only.
    if st.session_state.active_conversation_id is None:
        conv = client.create_conversation()
        st.session_state.active_conversation_id = conv["conversation_id"]

    conversation_id = st.session_state.active_conversation_id

    # Render user message immediately.
    with st.chat_message("user"):
        st.markdown(prompt)

    event_iter = client.stream_message(
        conversation_id=conversation_id,
        message_id=message_id,
        content=prompt,
        model=model,
    )

    first_token: str | None = None
    stream_error: str | None = None
    saw_done = False

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                for event_name, payload in event_iter:
                    if event_name == "token":
                        tok = payload.get("token", "")
                        if tok:
                            first_token = tok
                            break
                    elif event_name == "error":
                        stream_error = payload.get("message", "Failed to generate a response.")
                        break
                    elif event_name == "done":
                        saw_done = True
                        break
            except APIError as exc:
                stream_error = exc.message

        if stream_error:
            st.error(stream_error)
            st.session_state.pending_retry = {
                "conversation_id": conversation_id,
                "message_id": message_id,
                "content": prompt,
                "model": model,
            }
            # Refresh messages so the saved user message matches DB state.
            try:
                detail = client.get_conversation(conversation_id)
                st.session_state.messages = detail.get("messages", [])
            except APIError:
                pass
            return

        if first_token is not None:
            error_holder: dict[str, str | None] = {"message": None}

            def token_generator():
                yield first_token
                try:
                    for event_name, payload in event_iter:
                        if event_name == "token":
                            tok = payload.get("token", "")
                            if tok:
                                yield tok
                        elif event_name == "error":
                            error_holder["message"] = payload.get(
                                "message", "Stream interrupted."
                            )
                            break
                        elif event_name == "done":
                            break
                except APIError as exc:
                    error_holder["message"] = exc.message

            st.write_stream(token_generator())

            if error_holder["message"]:
                st.error(error_holder["message"])
                st.session_state.pending_retry = {
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                    "content": prompt,
                    "model": model,
                }
                try:
                    detail = client.get_conversation(conversation_id)
                    st.session_state.messages = detail.get("messages", [])
                except APIError:
                    pass
                return
        elif not saw_done:
            st.error("No response received. Please try again.")
            st.session_state.pending_retry = {
                "conversation_id": conversation_id,
                "message_id": message_id,
                "content": prompt,
                "model": model,
            }
            return

    # Reload persisted history from API after completion so UI matches DB exactly.
    st.session_state.pending_retry = None
    _load_conversation(client, conversation_id)
    st.rerun()


def _render_sidebar(client: ChatAPIClient) -> None:
    with st.sidebar:
        top_left, top_right = st.columns([2.8, 1.7], vertical_alignment="center")
        with top_left:
            st.markdown('<div class="sidebar-brand">ChatGPT Clone</div>', unsafe_allow_html=True)
        with top_right:
            next_label = "Light" if st.session_state.theme == "dark" else "Dark"
            if st.button(next_label, key="theme_toggle", use_container_width=True):
                st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
                st.rerun()

        if st.button("＋  New chat", key="new_chat_btn", type="primary", use_container_width=True):
            _start_new_chat()
            st.rerun()

        # Model selector
        st.markdown('<div class="sidebar-section-label">Model</div>', unsafe_allow_html=True)
        try:
            models_data = client.get_models()
            options = models_data["models"]
            labels = {m["id"]: m["label"] for m in options}
            ids = [m["id"] for m in options]
            if st.session_state.selected_model not in ids:
                st.session_state.selected_model = models_data["default"]
            chosen = st.selectbox(
                "Model",
                options=ids,
                index=ids.index(st.session_state.selected_model),
                format_func=lambda mid: labels.get(mid, mid),
                label_visibility="collapsed",
                key="model_selector",
            )
            st.session_state.selected_model = chosen
        except APIError as exc:
            st.warning(exc.message)

        # Conversations list
        st.markdown('<div class="sidebar-section-label">Chats</div>', unsafe_allow_html=True)
        try:
            convs = client.list_conversations()
        except APIError as exc:
            st.error(exc.message)
            convs = []

        if not convs:
            st.caption("No conversations yet.")

        for conv in convs:
            cid = conv["conversation_id"]
            title = conv["title"] or "New chat"
            is_active = cid == st.session_state.active_conversation_id
            col_select, col_menu = st.columns([5, 1])
            with col_select:
                display = f"• {title}" if is_active else title
                if st.button(display, key=f"conv_{cid}", use_container_width=True):
                    try:
                        _load_conversation(client, cid)
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)
            with col_menu:
                with st.popover("⋯", use_container_width=True):
                    new_title = st.text_input(
                        "Rename chat",
                        value=title,
                        key=f"rename_input_{cid}",
                    )
                    if st.button("Save name", key=f"rename_save_{cid}", use_container_width=True):
                        if new_title.strip():
                            try:
                                client.rename_conversation(cid, new_title.strip())
                                st.rerun()
                            except APIError as exc:
                                st.error(exc.message)
                    if st.button("Delete chat", key=f"delete_btn_{cid}", use_container_width=True):
                        try:
                            client.delete_conversation(cid)
                            if st.session_state.active_conversation_id == cid:
                                _start_new_chat()
                            st.rerun()
                        except APIError as exc:
                            st.error(exc.message)

        st.divider()

        # Memory manager
        with st.expander("Long-term memory", expanded=False):
            new_mem = st.text_input(
                "Add a fact or preference",
                placeholder="e.g., Prefer concise Python examples",
                key="new_memory_input",
            )
            if st.button("Add memory", key="add_memory_btn", use_container_width=True):
                if new_mem.strip():
                    try:
                        client.add_memory(new_mem.strip())
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)

            try:
                memories = client.list_memories()
            except APIError as exc:
                st.error(exc.message)
                memories = []

            if not memories:
                st.caption("No saved memories yet.")
            for mem in memories:
                mid = mem["memory_id"]
                content = mem["memory_content"]
                with st.container(border=True):
                    edited = st.text_area(
                        "Memory",
                        value=content,
                        key=f"mem_edit_{mid}",
                        height=68,
                        label_visibility="collapsed",
                    )
                    mc1, mc2 = st.columns(2)
                    with mc1:
                        if st.button("Save", key=f"mem_save_{mid}", use_container_width=True):
                            if edited.strip():
                                try:
                                    client.update_memory(mid, edited.strip())
                                    st.rerun()
                                except APIError as exc:
                                    st.error(exc.message)
                    with mc2:
                        if st.button("Delete", key=f"mem_del_{mid}", use_container_width=True):
                            try:
                                client.delete_memory(mid)
                                st.rerun()
                            except APIError as exc:
                                st.error(exc.message)


def main() -> None:
    st.set_page_config(
        page_title="ChatGPT Clone",
        page_icon="💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _init_state()
    _apply_theme(st.session_state.theme)

    client = ChatAPIClient()
    _render_sidebar(client)

    messages = st.session_state.messages
    if not messages:
        st.markdown(
            """
            <div class="empty-state">
              <h1>How can I help you today?</h1>
              <p>Start a conversation below. Your chats and preferences persist across restarts.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Retry button if the last send failed before assistant completion.
    pending = st.session_state.pending_retry
    if pending and st.session_state.selected_model:
        st.warning("The last message did not complete. You can retry without creating a duplicate.")
        if st.button("Retry last message", key="retry_last_msg"):
            try:
                _stream_turn(
                    client,
                    prompt=pending["content"],
                    message_id=pending["message_id"],
                    model=st.session_state.selected_model,
                )
            except APIError as exc:
                st.error(exc.message)

    prompt = st.chat_input("Message ChatGPT Clone...")
    if prompt:
        if not st.session_state.selected_model:
            st.error("No model available. Make sure the API server is running.")
            return
        try:
            _stream_turn(
                client,
                prompt=prompt.strip(),
                message_id=str(uuid4()),
                model=st.session_state.selected_model,
            )
        except APIError as exc:
            st.error(exc.message)


if __name__ == "__main__":
    main()
