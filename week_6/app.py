"""Run from the project folder with: python -m streamlit run app_fixed.py"""
import importlib.util
import math
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import streamlit as st
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Support the downloaded filenames as well as Agent.py and tools.py.
ROOT = Path(__file__).resolve().parent
for name in ("tools", "Agent"):
    path = ROOT / f"{name}(3).py"
    if path.exists() and not (ROOT / f"{name}.py").exists() and name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)

import Agent

print(f"UniGuide | {Path(__file__).resolve()} | Python {sys.executable}")

st.set_page_config(page_title="UniGuide · Academic advising", page_icon="🎓")
state = st.session_state
state.setdefault("messages", [])
state.setdefault("guide", None)
state.setdefault("guide_name", "")
has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
has_index = Path("chroma_db_v1/chroma.sqlite3").is_file()


def read_guide(file):
    """Yield (source reference, text) from a PDF or a Word document."""
    data = BytesIO(file.getvalue())
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        for page, item in enumerate(PdfReader(data).pages, start=1):
            yield f"Page {page}", item.extract_text() or ""
        return

    # DOCX files store paragraphs and tables in a ZIP member.
    with ZipFile(data) as archive:
        document = archive.getinfo("word/document.xml")
        if document.file_size > 32 * 1024 * 1024:
            raise ValueError("Word document is too large. Split the guide into smaller files.")
        xml = archive.read(document)
    if b"<!DOCTYPE" in xml.replace(b"\x00", b""):
        raise ValueError("Unsupported document type declaration.")
    root = ET.fromstring(xml)
    ns = root.tag.rpartition("}")[0] + "}"

    def paragraph_text(para):
        pieces = []
        for node in para.iter():
            if node.tag == ns + "t":
                pieces.append(node.text or "")
            elif node.tag in (ns + "tab", ns + "br", ns + "cr"):
                pieces.append(" ")
        return "".join(pieces).strip()

    section, lines = "Document", []
    for para in root.findall(f".//{ns}body/{ns}p"):
        style = para.find(f"{ns}pPr/{ns}pStyle")
        name = style.get(ns + "val", "") if style is not None else ""
        text = paragraph_text(para)
        if name.lower().startswith("heading") and text:
            if lines:
                yield section, "\n".join(lines)
            section, lines = text, []
        elif text:
            lines.append(text)
    if lines:
        yield section, "\n".join(lines)

    for number, table in enumerate(root.iter(ns + "tbl"), 1):
        header = ""
        for i, row in enumerate(table.findall(ns + "tr"), 1):
            cells = [" ".join(paragraph_text(p) for p in cell.findall(ns + "p"))
                     for cell in row.findall(ns + "tc")]
            if any(cells):
                text = " | ".join(cells)
                yield f"Table {number}, row {i}", (header + text).strip()
                if i == 1:
                    header = text + "\n"


def index_guide(file):
    # Match prepare_data.ipynb. Keep new uploads private to this session.
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)
    chunks = []
    for ref, text in read_guide(file):
        if text.strip():
            chunks.extend(splitter.create_documents(
                [text], metadatas=[{"source": file.name, "ref": ref}]
            ))
    if not chunks:
        return None
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return InMemoryVectorStore.from_documents(chunks, embedding=embeddings)


@tool
def calculate_gpa(grade_points: list[float], credits: list[float]) -> str:
    """Calculate a credit-weighted GPA for matching grade and credit arrays."""
    if not grades_valid(grade_points, credits):
        return "Ask for one grade from 0 to 4 and one positive credit value per course."
    return Agent.calc_gpa.invoke({"grade_points": grade_points, "credits": credits})


def grades_valid(points, credits):
    return (0 < len(points) == len(credits)
            and all(0 <= p <= 4 for p in points)
            and all(math.isfinite(c) and c > 0 for c in credits))


def ask(history, guide, prompt, temperature, max_tokens):
    # Capture the session index here since tools can run on worker threads.
    @tool
    def search_university_docs(question: str) -> str:
        """Find university rules, prerequisites and course details in the active guide."""
        if guide is not None:
            docs = guide.similarity_search(question, k=4)
            return "\n\n".join(
                f"[{d.metadata['source']} — {d.metadata['ref']}]\n{d.page_content}"
                for d in docs
            ) or "No relevant passages found."
        if not has_index:
            return "No document is loaded. Ask the student to upload and process a guide."
        # The notebook's PyPDFLoader stores zero-based page numbers.
        result = Agent.retrive_data.invoke({"question": question})
        return re.sub(r"(\[Chunk \d+ \| Source: .*?, Page: )(\d+)\]",
                      lambda m: f"{m[1]}{int(m[2]) + 1}]", result)

    model = Agent.init_chat_model("gpt-4.1", model_provider="openai",
                                  temperature=temperature, max_tokens=max_tokens)
    agent = Agent.create_agent(model=model, tools=[search_university_docs, calculate_gpa],
                               system_prompt=prompt)
    # Streamlit owns the history. Send it once, without a second memory store.
    result = agent.invoke({"messages": history}, config={"recursion_limit": 12})
    last = result["messages"][-1]
    return last.text.strip() if last.type == "ai" else ""


def show_error(exc):
    code = getattr(exc, "status_code", None)
    if code in (401, 403):
        st.error("Check your OpenAI key and model access, then restart the app.")
    elif code == 429:
        st.error("OpenAI rate or usage limit reached. Check your quota and retry.")
    else:
        st.error(f"Request failed ({type(exc).__name__}). Check your connection and "
                 "API settings. For uploads, use an unencrypted PDF or DOCX with selectable text.")


with st.sidebar:
    st.subheader("UniGuide")
    st.button("New conversation", icon=":material/add:", width="stretch",
              on_click=state.messages.clear)
    if not has_key:
        st.warning("Add OPENAI_API_KEY to your .env file and restart Streamlit.")

    st.divider()
    st.markdown("**University guide**")
    upload = st.file_uploader("Upload a PDF or DOCX", type=["pdf", "docx"])
    st.caption("Processing sends the guide text to OpenAI for embeddings. "
               "A new guide starts a fresh chat.")
    if st.button("Process guide", disabled=not upload or not has_key, width="stretch"):
        try:
            with st.spinner("Indexing your guide…"):
                index = index_guide(upload)
            if index is None:
                st.error("No text found. Try a document with selectable text.")
            else:
                state.guide, state.guide_name = index, upload.name
                state.messages.clear()
        except Exception as exc:
            show_error(exc)

    if state.guide is not None:
        st.success(f"Using {state.guide_name} for this session")
        if st.button("Remove guide and clear chat"):
            state.guide, state.guide_name = None, ""
            state.messages.clear()
            st.rerun()
    elif has_index:
        st.success("Using the notebook’s Chroma index")
    else:
        st.caption("No guide loaded. You can still chat and calculate GPA.")

    with st.expander("Advisor settings"):
        prompt = st.text_area("System prompt", value=Agent.prompt.strip(), height=260)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
        max_tokens = st.number_input("Maximum output tokens", 100, 4000, 800, 100)

st.caption("NORTHSTAR UNIVERSITY   /   ACADEMIC ADVISING")
st.title("Ask Emma")
ready = has_key and bool(prompt.strip())
if not prompt.strip():
    st.warning("Enter a system prompt in Advisor settings to continue.")

question = None
if not state.messages:
    st.write("I can check your course requirements, explain university policies, "
             "or calculate your GPA. What would you like to know?")
    examples = [
        ("Prerequisites", "What are the prerequisites for Machine Learning?"),
        ("Attendance", "What is the minimum attendance requirement?"),
        ("GPA example", "Calculate my GPA for 3.7 in 3 credits and 3.0 in 3 credits."),
    ]
    for column, (label, example) in zip(st.columns(3), examples):
        if column.button(label, help=example, disabled=not ready, width="stretch"):
            question = example

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about courses, policies or GPA…", disabled=not ready) or question
if question and question.strip():
    state.messages.append({"role": "user", "content": question.strip()})
    st.rerun()

# Only a new user message should trigger an API call.
if state.messages and state.messages[-1]["role"] == "user" and ready:
    with st.chat_message("assistant"):
        try:
            with st.spinner("Emma is checking…"):
                answer = ask(state.messages, state.guide, prompt, temperature, max_tokens)
            if not answer:
                raise ValueError("Empty response")
            state.messages.append({"role": "assistant", "content": answer})
            st.markdown(answer)
        except Exception as exc:
            show_error(exc)
            state.messages.pop()
            st.caption("Please send your question again.")
