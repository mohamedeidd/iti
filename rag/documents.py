"""Read a Word guide in order, keeping the heading and table labels with each chunk."""
import re
import textwrap
from dataclasses import dataclass, replace
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.table import Table


@dataclass(frozen=True)
class Chunk:
    source: str
    section: str
    text: str
    course: str = ""
    code: str = ""


def _table_rows(table, source, section):
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        return
    labels = [label or f"Column {n}" for n, label in enumerate(rows[0], 1)]
    for row in rows[1:]:
        if not any(row):
            continue
        fields = dict(zip(labels, row))
        text = "\n".join(f"{k}: {v}" for k, v in fields.items())
        yield Chunk(source, section, text, fields.get("Course", ""), fields.get("Code", ""))


def _blocks(document, source):
    headings = {}
    pending = ""
    section = "Introduction"
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            if pending:
                yield Chunk(source, section, pending)
                pending = ""
            yield from _table_rows(block, source, section)
            continue
        text = block.text.strip()
        if not text or text.lower() == "end of sample document":
            continue
        heading = re.fullmatch(r"Heading (\d+)", block.style.name)
        if heading:
            if pending:
                yield Chunk(source, section, pending)
                pending = ""
            level = int(heading.group(1))
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = text
            section = " / ".join(headings.values())
        elif text.endswith("?") and not pending:
            pending = text  # Keep FAQ questions with their answers.
        else:
            yield Chunk(source, section, (pending + "\n" + text).strip())
            pending = ""
    if pending:
        yield Chunk(source, section, pending)


def load_docx(data: bytes, filename: str) -> list[Chunk]:
    if not filename.lower().endswith(".docx") or len(data) > 5 * 1024**2:
        raise ValueError("Choose a DOCX file up to 5 MB.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 25 * 1024**2:
                raise ValueError("The uncompressed document is too large.")
        document = Document(BytesIO(data))
        blocks = list(_blocks(document, filename))
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, SyntaxError) as exc:
        raise ValueError("Please upload a readable, unencrypted Word document.") from exc

    # Resolve prerequisite codes from this document only, even if rows are out of order.
    names = {b.code: b.course for b in blocks if b.code and b.course}

    def expand(match):
        code = match.group()
        return f"{code} ({names[code]})" if code in names else code

    chunks = []
    for block in blocks:
        text = block.text
        if block.course:
            text = "\n".join(re.sub(r"\b[A-Z]+\d+\b", expand, line)
                             if line.lower().startswith("prerequisite") else line
                             for line in text.splitlines())
        pieces = [text] if len(text) <= 900 else textwrap.wrap(text, width=900)
        chunks.extend(replace(block, text=piece) for piece in pieces)
    if not chunks:
        raise ValueError("The guide has no readable text.")
    if len(chunks) > 500:
        raise ValueError("Please use a shorter guide (up to 500 chunks).")
    return chunks
