"""Start with python -m streamlit run App.py from the uniguide folder."""
from hashlib import sha256
from html import escape
from pathlib import Path

import streamlit as st

from Agent import PERSONA, respond
from provider import ModelError, Provider
from rag.documents import load_docx
from rag.retrieval import GuideIndex
from tools import GPA

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "UniGuide_Computer_Science_Student_Guide_Sample.docx"
st.set_page_config(page_title="UniGuide · Northstar", page_icon=":material/school:",
                   initial_sidebar_state="expanded")
st.html((ROOT / "style.html").read_text(encoding="utf-8"))
state = st.session_state
state.setdefault("prompt", PERSONA)
state.setdefault("history", [])
state.setdefault("answers", {})


def new_chat():
    state.history = [{"role": "system", "content": state.prompt.strip() or PERSONA}]
    state.answers = {}


def show_answer(answer):
    st.markdown(answer.text)
    if answer.evidence:
        sections = list(dict.fromkeys(r["section"] for r in answer.evidence))
        filename = answer.evidence[0]["source"]
        st.html('<div class="source"><b>Source</b> &nbsp;' + escape(filename)
                + '<br>' + escape(" · ".join(sections)) + '</div>')
        with st.expander("View retrieved passages", icon=":material/menu_book:"):
            for passage in answer.evidence:
                st.caption(passage["section"])
                st.text(passage["text"])
    if GPA in answer.actions:
        st.caption(":material/calculate: Weighted GPA calculator")
    if answer.fallback:
        st.caption(":material/info: Used the local fallback for this response.")


with st.sidebar:
    st.html('''<div class="brand"><span class="mark">✦</span>
    <div>UniGuide<small>Northstar University</small></div></div>''')
    st.button("New Conversation", icon=":material/add:", on_click=new_chat,
              type="primary", width="stretch")
    st.html('<div class="label">KNOWLEDGE BASE</div>')
    upload = st.file_uploader("Upload a student guide", type=["docx"],
                              help="Replacing the guide starts a new chat.")
    name, data = (upload.name, upload.getvalue()) if upload else (SAMPLE.name, SAMPLE.read_bytes())
    identity = (name, sha256(data).hexdigest())
    preview = st.toggle("Offline preview", value=False,
                        help="Use local text matching and extracts without a model server.")
    refresh = st.button("Reconnect models", type="tertiary", icon=":material/sync:",
                        disabled=preview)
    if state.get("identity") != identity or state.get("preview") != preview or refresh:
        with st.spinner("Indexing the guide…"):
            try:
                chunks = load_docx(data, name)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            provider = None if preview else Provider()
            try:
                state.index = GuideIndex(chunks, provider)
            except ModelError:
                state.index = GuideIndex(chunks)
            if state.get("identity") != identity:
                new_chat()
            state.identity = identity
            state.preview = preview

    index = state.index
    label = "Uploaded guide" if upload else "Sample guide"
    mode = "Vector search" if index.dense else "Text search"
    st.html(f'<div class="index"><b>✓ &nbsp;{label} ready</b><br>'
            f'{len(index.chunks)} passages &nbsp;·&nbsp; {mode}</div>')
    if not index.provider and not preview:
        st.caption("Embedding model unavailable. Using offline preview. "
                   "Start Ollama and reconnect for full answers.")
    with st.expander("Model settings", icon=":material/tune:"):
        if index.provider:
            st.caption(f"{index.provider.chat_model} · {index.provider.embed_model}")
        else:
            st.caption("Generation controls apply when models are connected.")
        st.text_area("System prompt", key="prompt", height=150, max_chars=1400)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
        max_tokens = st.slider("Maximum output tokens", 64, 800, 320, 32)
    st.caption("Northstar University is fictional.")

state.history[0]["content"] = state.prompt.strip() or PERSONA
empty = len(state.history) == 1
st.html('<div class="eyebrow">ACADEMIC ADVISING</div>')
starter = None
if empty:
    st.title("Hi, I’m Emma.")
    st.write("I can help you check course requirements, look up a university policy "
             "or calculate your GPA.")
    st.html('<div class="label">TRY A QUESTION</div>')
    for icon, question in [
        ("school", "What are the prerequisites for Machine Learning?"),
        ("fact_check", "What is the minimum attendance requirement?"),
        ("calculate", "Calculate my GPA: 3.7 for 3 credits and 3.0 for 3 credits.")
    ]:
        if st.button(question, icon=f":material/{icon}:", width="stretch"):
            starter = question
    title = "Computer Science Student Guide" if not upload else name
    st.caption(":material/menu_book: Active guide · " + title)
else:
    st.title("Ask Emma")
    for i, message in enumerate(state.history[1:], 1):
        if message["role"] == "user":
            with st.chat_message("user", avatar=":material/person:"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant", avatar=":material/school:"):
                show_answer(state.answers[i])

question = st.chat_input("Ask about a course, a policy or your GPA…", max_chars=1500) or starter
if question and question.strip():
    state.history.append({"role": "user", "content": question.strip()})
    st.rerun()

if state.history[-1]["role"] == "user":
    with st.chat_message("assistant", avatar=":material/school:"):
        with st.spinner("Checking your question…"):
            reply = respond(state.history, index, index.provider, temperature, max_tokens)
        state.answers[len(state.history)] = reply
        state.history.append({"role": "assistant", "content": reply.text})
        show_answer(reply)
