import os
import re
import sys
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from rich.console import Console
from rich.panel import Panel
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None


console = Console()


@dataclass
class Chunk:
    text: str
    source: str
    idx: int


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf_file(path: str) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf är inte installerat. Kör: pip install pypdf")
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        pages.append(f"\n\n--- Sida {i+1} ---\n{t}")
    return "\n".join(pages)


def load_document(path: str) -> Tuple[str, str]:
    """Returnerar (text, source_name)."""
    source = os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in [".txt", ".md"]:
        return read_text_file(path), source
    if ext == ".pdf":
        return read_pdf_file(path), source
    raise ValueError("Stöder bara .txt/.md/.pdf")


def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_text(text: str, source: str, max_words: int = 180, overlap_words: int = 40) -> List[Chunk]:
    """
    Enkel chunking: delar på stycken och bygger chunks upp till max_words.
    Lägger överlapp för bättre träff.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[Chunk] = []
    buffer_words: List[str] = []
    idx = 0

    def flush(buf_words: List[str]) -> Optional[str]:
        t = " ".join(buf_words).strip()
        return t if t else None

    for p in paragraphs:
        words = p.split()
        if not words:
            continue

        if len(buffer_words) + len(words) <= max_words:
            buffer_words.extend(words)
        else:
            # flush chunk
            chunk_text_str = flush(buffer_words)
            if chunk_text_str:
                chunks.append(Chunk(text=chunk_text_str, source=source, idx=idx))
                idx += 1

            # start new buffer with overlap
            overlap = buffer_words[-overlap_words:] if overlap_words > 0 else []
            buffer_words = overlap + words

            # om paragrafen är enorm, splitta hårt
            while len(buffer_words) > max_words:
                part = buffer_words[:max_words]
                chunk_text_str = flush(part)
                if chunk_text_str:
                    chunks.append(Chunk(text=chunk_text_str, source=source, idx=idx))
                    idx += 1
                buffer_words = buffer_words[max_words - overlap_words:] if overlap_words > 0 else buffer_words[max_words:]

    # sista chunk
    last = flush(buffer_words)
    if last:
        chunks.append(Chunk(text=last, source=source, idx=idx))

    return chunks


def embed_chunks(model: SentenceTransformer, chunks: List[Chunk]) -> np.ndarray:
    texts = [c.text for c in chunks]
    emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    return np.asarray(emb, dtype=np.float32)


def retrieve(query: str, model: SentenceTransformer, chunk_emb: np.ndarray, chunks: List[Chunk], top_k: int = 4) -> List[Tuple[Chunk, float]]:
    q_emb = model.encode([query], normalize_embeddings=True)
    sims = cosine_similarity(q_emb, chunk_emb)[0]
    top_idx = np.argsort(-sims)[:top_k]
    return [(chunks[i], float(sims[i])) for i in top_idx]


def answer_from_chunks(question: str, hits: List[Tuple[Chunk, float]]) -> str:
    """
    “Säker” baseline: svara genom att visa de mest relevanta styckena och en kort sammanfattning.
    Ingen extern LLM behövs.
    """
    if not hits:
        return "Jag hittade inget relevant i dokumentet."

    
    best_text = hits[0][0].text
    sentences = re.split(r"(?<=[.!?])\s+", best_text)
    summary = " ".join(sentences[:2]).strip()

    # bygg “källor”
    sources = []
    for ch, score in hits:
        snippet = ch.text
        if len(snippet) > 280:
            snippet = snippet[:280].rstrip() + "…"
        sources.append(f"- ({ch.source}#{ch.idx}, likhet={score:.3f}) {snippet}")

    return (
        f"**Svar (baserat på dokumentet):**\n{summary}\n\n"
        f"**Relevanta utdrag:**\n" + "\n".join(sources)
    )


def main():
    if len(sys.argv) < 2:
        console.print("Användning: python chatbot.py <sökväg_till_dokument.txt|.pdf>")
        console.print("Exempel:   python chatbot.py dokument.txt")
        sys.exit(1)

    doc_path = sys.argv[1]
    text, source = load_document(doc_path)
    text = clean_text(text)

    console.print(Panel.fit(f"Laddade dokument: [bold]{source}[/bold]", title="Klar"))

    chunks = chunk_text(text, source=source, max_words=180, overlap_words=40)
    console.print(f"Skapade {len(chunks)} textbitar (chunks).")

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    console.print("Bygger embeddings…")
    chunk_emb = embed_chunks(model, chunks)

    console.print(Panel.fit("Skriv en fråga. Avsluta med 'exit' eller Ctrl+C.", title="💬 Chat"))

    while True:
        try:
            q = console.input("\n[bold cyan]Du:[/bold cyan] ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit", "q"):
                break

            hits = retrieve(q, model, chunk_emb, chunks, top_k=4)
            resp = answer_from_chunks(q, hits)

            console.print(Panel(resp, title="[bold green]Bot[/bold green]"))
        except KeyboardInterrupt:
            break

    console.print("\nHej då!")


if __name__ == "__main__":
    main()
