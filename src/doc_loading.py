import re
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_documents(data_dir: str = "data") -> list:
    documents = []
    for pdf_path in sorted(Path(data_dir).glob("*.pdf")):
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        game = pdf_path.stem.lower().replace(" ", "_")
        for doc in pages:
            doc.metadata["game"] = game
            doc.page_content = re.sub(r"\s+", " ", doc.page_content).strip()
        documents.extend(pages)
    return documents
