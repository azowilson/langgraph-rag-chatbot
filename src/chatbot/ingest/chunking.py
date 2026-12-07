"""Split loaded documents into retrieval-sized chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

_MD_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    md_splitter = MarkdownHeaderTextSplitter(_MD_HEADERS, strip_headers=False)

    chunks: list[Document] = []
    for doc in docs:
        if doc.metadata["source"].lower().endswith((".md", ".markdown")):
            sections = md_splitter.split_text(doc.page_content)
            for s in sections:
                s.metadata = {**doc.metadata, **s.metadata}
            doc_chunks = splitter.split_documents(sections)
        else:
            doc_chunks = splitter.split_documents([doc])
        # Contextual header: every chunk of a page carries the page title, so chunks from
        # the middle of a long page still match questions about that page's topic.
        title = doc.metadata.get("title")
        for c in doc_chunks:
            if title and not c.page_content.startswith(f"# {title}"):
                c.page_content = f"# {title}\n\n{c.page_content}"
        chunks.extend(doc_chunks)
    return chunks
