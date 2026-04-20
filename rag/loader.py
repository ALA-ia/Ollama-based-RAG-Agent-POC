from __future__ import annotations

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.documents import get_document_spec

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def load_pdf_documents(document_id: str):
    spec = get_document_spec(document_id)
    if not spec.pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF source at {spec.pdf_path}")

    loader = PyPDFLoader(str(spec.pdf_path))
    documents = loader.load()

    for document in documents:
        document.metadata.setdefault("source", spec.pdf_path.name)
        document.metadata.setdefault("document_id", spec.document_id)
        document.metadata.setdefault("document_title", spec.title)

    return documents


def split_pdf_documents(
    document_id: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    spec = get_document_spec(document_id)
    pages = load_pdf_documents(document_id)

    # Merge pages into one document. If a page ends mid-sentence (PDF line wrap across pages),
    # join with a space so the splitter doesn't treat the page boundary as a paragraph break.
    parts: list[str] = []
    for page in pages:
        text = page.page_content.strip()
        if parts and parts[-1] and parts[-1][-1] not in ".!?\n":
            parts.append(" " + text)
        else:
            parts.append(("\n\n" if parts else "") + text)
    full_text = "".join(parts)
    merged = Document(
        page_content=full_text,
        metadata={"source": spec.pdf_path.name, "document_id": spec.document_id, "document_title": spec.title},
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents([merged])

    for index, chunk in enumerate(chunks):
        chunk.metadata.setdefault("source", spec.pdf_path.name)
        chunk.metadata.setdefault("document_id", spec.document_id)
        chunk.metadata.setdefault("document_title", spec.title)
        chunk.metadata["chunk_index"] = index

    return chunks


def load_constitution_documents():
    return load_pdf_documents("constitution")


def split_constitution_documents(
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
):
    return split_pdf_documents(
        "constitution",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
