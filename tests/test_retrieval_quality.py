from pathlib import Path

from langchain_core.documents import Document

from chatbot.ingest.chunking import split_documents
from chatbot.ingest.loaders import load_markdown
from chatbot.services import diversify

NAV = ["Skip to content", "Toll free: +1-888-389-8989", "Home", "About", "Contact Us"]


def _crawl(n_pages: int) -> str:
    pages = []
    for i in range(n_pages):
        title = f"Page {i} - Acme™"  # crawled <title>s share the site-name suffix
        body = "\n".join([title, *NAV, f"Unique content for page {i}.", "Copyright © 2026 Acme"])
        pages.append(f"# {title}\nhttps://example.com/p{i}\n\n{body}")
    return "\n\n".join(pages)


def test_crawl_boilerplate_is_removed_and_kept_once(tmp_path: Path):
    f = tmp_path / "site.md"
    f.write_text(_crawl(10), encoding="utf-8")
    docs = load_markdown(f, "site.md")

    pages = [d for d in docs if d.metadata["title"] != "Site-wide information"]
    assert len(pages) == 10
    assert pages[3].metadata["url"] == "https://example.com/p3"
    assert pages[3].metadata["title"] == "Page 3"  # site-name suffix stripped
    assert pages[3].page_content == "# Page 3\n\nUnique content for page 3."

    site_wide = docs[-1].page_content
    assert "Toll free: +1-888-389-8989" in site_wide  # informative line kept once
    assert "\nHome" not in site_wide  # short menu items dropped entirely


def test_crawl_drops_cloudflare_decoys_and_keeps_subheadings(tmp_path: Path):
    decoy = (
        "# Paleoecology: Unveiling the Secrets\n"
        "https://example.com/cdn-cgi/content?id=abc\n\nFiller text.\n\n"
        "# Define parameters\n\nMore filler."
    )
    real = "# Pricing - Acme™\nhttps://example.com/pricing\n\nIntro.\n\n# Plans\n\nGold is $10."
    f = tmp_path / "site.md"
    f.write_text(_crawl(6) + "\n\n" + decoy + "\n\n" + real, encoding="utf-8")
    docs = load_markdown(f, "site.md")

    titles = [d.metadata["title"] for d in docs]
    assert "Paleoecology: Unveiling the Secrets" not in titles
    assert "Define parameters" not in titles and "Plans" not in titles
    assert not any("filler" in d.page_content.lower() for d in docs)
    pricing = next(d for d in docs if d.metadata["title"] == "Pricing")
    assert "## Plans" in pricing.page_content and "Gold is $10." in pricing.page_content


def test_small_markdown_is_not_stripped(tmp_path: Path):
    f = tmp_path / "faq.md"
    f.write_text("# FAQ\n\nHome delivery is free.\n\n## Returns\n\n30 days.", encoding="utf-8")
    docs = load_markdown(f, "faq.md")
    assert len(docs) == 1 and "Home delivery is free." in docs[0].page_content


def test_every_chunk_carries_page_title():
    long_body = " ".join(f"sentence {i} about mounting." for i in range(300))
    doc = Document(f"# Team\n\n{long_body}", metadata={"source": "site.md", "title": "Team"})
    chunks = split_documents([doc], chunk_size=400, chunk_overlap=0)
    assert len(chunks) > 3
    assert all(c.page_content.startswith("# Team") for c in chunks)


def test_diversify_caps_chunks_per_section_and_threshold():
    def d(title):
        return Document("x", metadata={"source": "site.md", "title": title})

    hits = [(d("A"), 0.9), (d("A"), 0.89), (d("A"), 0.88), (d("B"), 0.8), (d("C"), 0.3)]
    out = diversify(hits, threshold=0.5, k=6, per_section=2)
    assert [x.metadata["title"] for x in out] == ["A", "A", "B"]


def test_refusal_written_as_answer_is_detected():
    from chatbot.services import looks_like_refusal

    refusals = [
        (
            "The service network is mentioned on page 3, but the specific locations are not "
            "provided in the given context [1]."
        ),
        "The provided context does not include specific information about the team [4][5].",
        "Our service network is not mentioned in the provided context.",
        "Unfortunately, the context doesn't specify the warranty terms [2].",
    ]
    answers = [
        "The phone number is 1-888-389-8989 for all offices [1].",
        "Unused items can be returned within 30 days; damaged items are not covered [1].",
        "Tags not included in the starter kit can be ordered separately [2].",
    ]
    assert all(looks_like_refusal(t) for t in refusals)
    assert not any(looks_like_refusal(t) for t in answers)
