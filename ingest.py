"""Chunk a markdown corpus, embed it, and store it in SQLite.

WHY HEADING-AWARE CHUNKING AND NOT FIXED WINDOWS
Every RAG primer calls chunking the highest-leverage step and then skips
it. A fixed 512-token window cuts mid-sentence and, worse, strips the
only context that tells you what the text is ABOUT. A section of
BLENDER_MASTER.md that says "roughness is per-shape, do not copy 0.50"
is meaningless without the heading "MATERIALS & SHADING" above it.

So chunks are cut on markdown headings first. The heading PATH travels
with the chunk, gets prepended to the embedded text, and is what a
citation points at. Retrieval quality and citation quality come from the
same decision.

Sections longer than MAX_CHARS are split again on blank lines with an
overlap, so a paragraph is never severed. Sections shorter than MIN_CHARS
are merged forward, because a lone heading embeds to noise.
"""
import argparse
import re
import sqlite3
from pathlib import Path

import numpy as np
from model2vec import StaticModel

MODEL_NAME = "minishlab/potion-base-8M"
MAX_CHARS = 1800
MIN_CHARS = 200
OVERLAP_CHARS = 200

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def split_sections(text):
    """Cut on headings, carrying the full heading path with each block."""
    lines = text.split("\n")
    path, buf, out = [], [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            out.append((" > ".join(path), body))

    for line in lines:
        m = HEADING.match(line)
        if m:
            flush()
            buf.clear()
            depth = len(m.group(1))
            path = path[: depth - 1]
            while len(path) < depth - 1:
                path.append("")
            path.append(m.group(2))
        else:
            buf.append(line)
    flush()
    return out


def _hard_split(para):
    """Last resort for a paragraph that is itself over the limit.

    MEASURED, NOT ASSUMED: the first version of this file split only on
    blank lines and produced a 8,576-char chunk from a 1,800 limit,
    because BLENDER_MASTER.md contains long unbroken blocks (command
    listings, tables) with no blank line inside them. One chunk that size
    averages ~11 chunks' worth of meaning into one 256-dim vector, which
    is how a retriever goes quietly blind on exactly the dense reference
    material you most want it to find. Split on line boundaries instead.
    """
    lines, pieces, cur = para.split("\n"), [], ""
    for ln in lines:
        if cur and len(cur) + len(ln) + 1 > MAX_CHARS:
            pieces.append(cur.strip())
            cur = ln
        else:
            cur = (cur + "\n" + ln) if cur else ln
    if cur.strip():
        pieces.append(cur.strip())
    return pieces


def split_long(body):
    """Split an oversized section on blank lines, with overlap."""
    if len(body) <= MAX_CHARS:
        return [body]
    paras = []
    for p in body.split("\n\n"):
        if not p.strip():
            continue
        paras.extend(_hard_split(p) if len(p) > MAX_CHARS else [p])
    pieces, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > MAX_CHARS:
            pieces.append(cur.strip())
            cur = cur[-OVERLAP_CHARS:] + "\n\n" + p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur.strip():
        pieces.append(cur.strip())
    return pieces


def chunk_file(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    chunks = []
    pending_heading, pending_body = None, ""
    for heading, body in split_sections(text):
        # merge a too-short section forward so a lone heading is not a chunk
        if len(body) < MIN_CHARS:
            if pending_heading is None:
                pending_heading = heading
            pending_body += ("\n\n" + body) if pending_body else body
            continue
        if pending_body:
            body = pending_body + "\n\n" + body
            heading = pending_heading or heading
            pending_heading, pending_body = None, ""
        for piece in split_long(body):
            chunks.append({"heading": heading, "text": piece})
    if pending_body:
        chunks.append({"heading": pending_heading or "", "text": pending_body})
    return chunks


def embed_text(heading, text):
    """The heading travels INTO the vector, not just the metadata."""
    return f"{heading}\n\n{text}" if heading else text


def build(corpus_paths, db_path):
    model = StaticModel.from_pretrained(MODEL_NAME)
    rows = []
    for p in corpus_paths:
        for c in chunk_file(p):
            c["source"] = str(p)
            rows.append(c)

    vecs = model.encode([embed_text(r["heading"], r["text"]) for r in rows])
    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms  # store unit vectors so cosine is a dot product

    db = sqlite3.connect(db_path)
    db.execute("DROP TABLE IF EXISTS chunks")
    db.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, source TEXT, "
        "heading TEXT, text TEXT, vec BLOB)"
    )
    db.executemany(
        "INSERT INTO chunks (id, source, heading, text, vec) VALUES (?,?,?,?,?)",
        [
            (i, r["source"], r["heading"], r["text"], vecs[i].tobytes())
            for i, r in enumerate(rows)
        ],
    )
    db.commit()

    lens = [len(r["text"]) for r in rows]
    print(f"indexed {len(rows)} chunks from {len(corpus_paths)} file(s) -> {db_path}")
    print(f"chunk chars: min {min(lens)} / median {int(np.median(lens))} / max {max(lens)}")
    print(f"vector dim: {vecs.shape[1]}")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="+")
    ap.add_argument("--db", default="index.db")
    a = ap.parse_args()
    build([Path(p) for p in a.corpus], a.db)
