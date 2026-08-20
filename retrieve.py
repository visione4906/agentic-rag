"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion.

WHY BOTH AND NOT JUST EMBEDDINGS
Dense retrieval is good at paraphrase and bad at rare literal tokens. Ask
this corpus for "cc1" or "bpy" or "0.001" and a 256-dim vector has
smeared those into nothing, while BM25 hits them exactly. Ask it "how do
I make chrome look scratched" and BM25 has nothing to match while the
vectors do. Each covers the other's blind spot.

WHY RRF AND NOT A WEIGHTED SCORE BLEND
BM25 scores are unbounded and corpus-dependent; cosine sits in [-1,1].
Blending them means inventing a scale factor and re-tuning it whenever
the corpus changes. RRF throws the magnitudes away and fuses RANKS, so
there is no weight to tune and no scale to get wrong.
"""
import math
import re
import sqlite3
from collections import Counter

import numpy as np
from model2vec import StaticModel

MODEL_NAME = "minishlab/potion-base-8M"
RRF_K = 60  # standard damping constant; rank 1 scores 1/61, rank 2 1/62 ...

TOKEN = re.compile(r"[a-z0-9_.]+")


def tokenize(s):
    return TOKEN.findall(s.lower())


class Index:
    def __init__(self, db_path="index.db"):
        db = sqlite3.connect(db_path)
        rows = db.execute(
            "SELECT id, source, heading, text, vec FROM chunks ORDER BY id"
        ).fetchall()
        db.close()
        if not rows:
            raise SystemExit(f"{db_path} has no chunks. Run ingest.py first.")

        self.ids = [r[0] for r in rows]
        self.source = [r[1] for r in rows]
        self.heading = [r[2] for r in rows]
        self.text = [r[3] for r in rows]
        self.vecs = np.vstack(
            [np.frombuffer(r[4], dtype=np.float32) for r in rows]
        )

        self.docs = [tokenize(f"{h} {t}") for h, t in zip(self.heading, self.text)]
        self.lens = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avglen = float(self.lens.mean())
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {
            t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = StaticModel.from_pretrained(MODEL_NAME)
        return self._model

    def bm25(self, query, k1=1.5, b=0.75):
        q = tokenize(query)
        scores = np.zeros(len(self.docs), dtype=np.float32)
        for t in q:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if not f:
                    continue
                denom = f + k1 * (1 - b + b * self.lens[i] / self.avglen)
                scores[i] += idf * (f * (k1 + 1)) / denom
        return scores

    def dense(self, query):
        v = np.asarray(self.model.encode([query])[0], dtype=np.float32)
        n = np.linalg.norm(v)
        if n:
            v = v / n
        return self.vecs @ v  # stored vectors are already unit length

    def search(self, query, k=5, pool=30):
        bm = self.bm25(query)
        dn = self.dense(query)
        bm_rank = np.argsort(-bm)[:pool]
        dn_rank = np.argsort(-dn)[:pool]

        fused = {}
        for rank, i in enumerate(bm_rank):
            if bm[i] > 0:
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, i in enumerate(dn_rank):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)

        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [
            {
                "id": int(self.ids[i]),
                "source": self.source[i],
                "heading": self.heading[i],
                "text": self.text[i],
                "rrf": round(float(fused[i]), 5),
                "bm25": round(float(bm[i]), 3),
                "cosine": round(float(dn[i]), 4),
            }
            for i in order
        ]


if __name__ == "__main__":
    import sys

    idx = Index()
    q = " ".join(sys.argv[1:]) or "why do blender scripts fail with an import error"
    print(f"query: {q}\n")
    for r in idx.search(q):
        print(f"[{r['id']}] rrf={r['rrf']} bm25={r['bm25']} cos={r['cosine']}")
        print(f"    {r['heading'][:100]}")
        print(f"    {r['text'][:160].replace(chr(10), ' ')}...\n")
