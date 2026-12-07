from pathlib import Path

from chatbot.ingest.chunking import split_documents
from chatbot.ingest.loaders import discover, load_file


def _make_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    for text in ("First page about refunds.", "Second page about shipping."):
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)


def _make_docx(path: Path) -> None:
    from docx import Document

    d = Document()
    d.add_heading("Warranty", level=1)
    d.add_paragraph("Two year limited warranty.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "Plan"
    t.rows[0].cells[1].text = "Gold"
    d.save(path)


def _make_pptx(path: Path) -> None:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Pricing"
    slide.placeholders[1].text = "Basic plan is $10"
    slide.notes_slide.notes_text_frame.text = "Mention discounts"
    prs.save(path)


def test_loaders_all_formats(tmp_path: Path):
    _make_pdf(tmp_path / "a.pdf")
    _make_docx(tmp_path / "b.docx")
    _make_pptx(tmp_path / "c.pptx")
    (tmp_path / "d.md").write_text("# Title\n\nHello markdown", encoding="utf-8")
    (tmp_path / "~$lock.docx").write_text("x")
    (tmp_path / "old.ppt").write_text("x")

    files = discover(tmp_path)
    assert [f.name for f in files] == ["a.pdf", "b.docx", "c.pptx", "d.md"]

    pdf = load_file(tmp_path / "a.pdf", "a.pdf")
    assert [d.metadata["page"] for d in pdf] == [1, 2]
    assert "shipping" in pdf[1].page_content

    docx = load_file(tmp_path / "b.docx", "b.docx")[0].page_content
    assert "# Warranty" in docx and "Plan | Gold" in docx

    pptx = load_file(tmp_path / "c.pptx", "c.pptx")
    assert pptx[0].metadata["slide"] == 1
    assert "Basic plan is $10" in pptx[0].page_content
    assert "Speaker notes: Mention discounts" in pptx[0].page_content

    md = load_file(tmp_path / "d.md", "d.md")
    chunks = split_documents(md, 1000, 100)
    assert chunks[0].metadata["source"] == "d.md"
    assert chunks[0].metadata["h1"] == "Title"
