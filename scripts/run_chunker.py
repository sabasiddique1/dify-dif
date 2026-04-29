from app.chunker import build_document_chunks
from app.document_parser import load_pdf_document

pdf_path = "./data/raw/pdfs/ambassador program rules .pdf"
document = load_pdf_document(pdf_path)
chunks = build_document_chunks(document, text_chunk_size=220, text_overlap=40, table_row_window=5)

print("Total chunks:", len(chunks))
print("=" * 80)
print("Chunk 1:")
print(chunks[0]["metadata"])
print(chunks[0]["text"])
print("=" * 80)
if len(chunks) > 1:
    print("Chunk 2:")
    print(chunks[1]["metadata"])
    print(chunks[1]["text"])
