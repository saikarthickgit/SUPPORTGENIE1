"""Generic document loaders for user-supplied files (PDF / .docx / .txt /.md), producing the same `Document(page_content, metadata={"id", "title"})`shape that `chunking.chunk_articles()` expects from the seed KB — so a
user's own file gets the exact same chunking → embedding → indexing →hybrid-retrieval treatment as the built-in knowledge base, and can be cited the same way (`[source_id]`).

Design choice — one "article" per page (PDF) / per section (everything
else), not one article per whole file: the seed KB's dedup-by-source-id
step in `HybridRetriever` collapses multiple chunk hits from the same
source down to one citeable passage, which is right for a short FAQ
article but wrong for a 30-page reference document — different pages of
the same PDF are genuinely different topics and should be independently
citeable (e.g. `[NVIDIA_NCP-AAI_DetailedNotes_1_p04]` vs `..._p17]`).
Treating each page/section as its own "source" gets that for free, with
no changes needed elsewhere in the pipeline.
"""
from __future__ import annotations

import re # regular expression
from pathlib import Path #here the path is the pdf 

from langchain_core.documents import Document # a simple data structure for storing documents with metadata, used in LangChain for document processing and retrieval tasks.

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# Sections longer than this get split further before being handed to the chunker as separate "pages" — keeps very long docx/txt paragraphs from becoming one giant unsplittable article.
_SECTION_TARGET_CHARS = 1800


def _clean_title_from_text(text: str, fallback: str) -> str:
    """Best-effort short title for a page/section: prefer a line that looks
    like a heading (short, no trailing period, e.g. "DOMAIN 1: ..."),
    otherwise just the first ~60 characters of text.
    """
    for line in text.strip().splitlines():  #for removing leading/trailing whitespace and splitting the text into lines eg: my name is sai to [my, name, is, sai, to]
        line = line.strip() # remove leading and trailing whitespace from the line
        if 3 <= len(line) <= 80 and not line.endswith((".", ",")): #making sure the line the greater then 3 and lesser then 80 and not ending with a period or comma
            return line
    snippet = " ".join(text.split())[:60].strip()
    return snippet or fallback


def _load_pdf(path: Path) -> list[Document]:   #for returning a list of Document objects, each representing a page in the PDF file located at the specified path.
    import pypdf

    reader = pypdf.PdfReader(str(path))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", path.stem) # regular expression to replace any character that is not a letter, digit, or underscore with an underscore, creating a safe stem for the source ID.
    articles = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        source_id = f"{stem}_p{i:02d}"
        title = f"{path.name} — p.{i}: {_clean_title_from_text(text, path.name)}"
        articles.append(
            Document(page_content=text, metadata={"id": source_id, "title": title, "origin": "upload", "file": path.name})
        )
    return articles

""" articles= Document(
    page_content=text,
    metadata={
        "id": source_id,
        "title": title,
        "origin": "upload",
        "file": path.name,
    }
)"""

#why Split into sections? 
#PDFs are already naturally divided into pages
#A PDF has built-in page boundaries. but .docx, .txt, and .md files don't have such clear divisions. To create manageable chunks for processing (like embedding and indexing), we split these files into sections based on double-newline characters. This way, each section can be treated as a separate "article," similar to how each page of a PDF is treated as an individual article.

def _split_into_sections(text: str, stem: str, filename: str) -> list[Document]:   # only the files in .docx, .txt, and .md formats are split into sections by double-newline
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sections: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) > _SECTION_TARGET_CHARS:
            sections.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        sections.append(current)

    articles = []
    for i, section in enumerate(sections, start=1):
        source_id = f"{stem}_s{i:02d}"
        title = f"{filename} — section {i}: {_clean_title_from_text(section, filename)}"
        articles.append(
            Document(page_content=section, metadata={"id": source_id, "title": title, "origin": "upload", "file": filename})
        )
    return articles


def _load_docx(path: Path) -> list[Document]:
    import docx

    doc = docx.Document(str(path))  #load the .docx file
    text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", path.stem)
    return _split_into_sections(text, stem, path.name)


def _load_text(path: Path) -> list[Document]:      #load .txt or .md file, split into sections by double-newline
    text = path.read_text(encoding="utf-8", errors="replace")
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", path.stem)
    return _split_into_sections(text, stem, path.name)


def load_uploaded_document(path: str | Path) -> list[Document]:     #master def for loading any uploaded document
    
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext in (".txt", ".md"):
        return _load_text(path)
    raise ValueError(f"Unsupported file type {ext!r} for {path.name} (supported: {sorted(SUPPORTED_EXTENSIONS)})")


def load_uploads_dir(uploads_dir: str | Path) -> list[Document]:
    """Load every supported file in a directory (non-recursive). """
    uploads_dir = Path(uploads_dir)
    if not uploads_dir.exists():
        return []
    articles: list[Document] = []
    for file_path in sorted(uploads_dir.iterdir()):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                articles.extend(load_uploaded_document(file_path))
            except Exception as exc:  # noqa: BLE001 - a bad upload shouldn't crash app startup
                print(f"[supportgenie] Skipping {file_path.name}: {exc!r}")
    return articles
