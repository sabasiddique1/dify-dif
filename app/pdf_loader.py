from pathlib import Path
import pymupdf as fitz


def load_pdf_text(pdf_path: str | Path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    pages = []

    with fitz.open(pdf_path) as doc:
        print(f"Total pages: {len(doc)}")

        for page_index, page in enumerate(doc):
            text = page.get_text("text")
            pages.append({
                "page_number": page_index + 1,
                "text": text
            })

    return pages