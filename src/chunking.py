"""
Load Markdown documents and split them into chunks.

Run from the project folder:
    python -m src.chunking

Each chunk keeps its source file and section title, so answers can cite
where the information came from.
"""

import os
import re
from dataclasses import dataclass

DOCS_DIR = "docs"
MAX_CHARS = 900      # target maximum chunk size
OVERLAP_CHARS = 150  # tail of the previous chunk repeated in the next one


@dataclass
class Chunk:
    id: int
    source: str   # file name without extension, e.g. "fraud-detection"
    section: str  # nearest heading
    text: str


def split_sections(markdown):
    """Split a Markdown text into (heading, body) pairs by '#' headings."""
    sections, title, lines = [], "Introduction", []
    for line in markdown.splitlines():
        match = re.match(r"^(#{1,3})\s+(.*)", line)
        if match:
            if "".join(lines).strip():
                sections.append((title, "\n".join(lines).strip()))
            title, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((title, "\n".join(lines).strip()))
    return sections


def split_long(text, max_chars=MAX_CHARS, overlap=OVERLAP_CHARS):
    """Split a long section by paragraphs, with a small overlap."""
    if len(text) <= max_chars:
        return [text]
    pieces, current = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        if current and len(current) + len(paragraph) > max_chars:
            pieces.append(current.strip())
            current = current[-overlap:] + "\n\n"
        current += paragraph + "\n\n"
    if current.strip():
        pieces.append(current.strip())
    return pieces


def load_chunks(docs_dir=DOCS_DIR):
    """Read every .md file and return a list of Chunk objects."""
    chunks = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        source = name[:-3]
        with open(os.path.join(docs_dir, name), encoding="utf-8") as f:
            markdown = f.read()
        for section, body in split_sections(markdown):
            for piece in split_long(body):
                if len(piece) > 40:  # skip near-empty fragments
                    chunks.append(Chunk(len(chunks), source, section, piece))
    return chunks


if __name__ == "__main__":
    chunks = load_chunks()
    sizes = [len(c.text) for c in chunks]
    print(f"Documents: {len({c.source for c in chunks})}, chunks: {len(chunks)}")
    print(f"Chunk size: min {min(sizes)}, mean {sum(sizes) // len(sizes)}, max {max(sizes)}")
    print("\nExample chunk:")
    example = chunks[len(chunks) // 2]
    print(f"[{example.source} / {example.section}]\n{example.text[:300]}")