"""Shared BM25 utilities for ingest and query.

BM25 scoring is approximated exactly via Qdrant sparse dot products:
the document sparse vector carries the full BM25 term weight
(idf * tf-saturation), the query sparse vector is an indicator
(1.0 per query term). Dot product == BM25 score.
"""

import json
import math
import re

K1 = 1.5
B = 0.75

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because
been before being below between both but by can did do does doing down
during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more
most my myself no nor not of off on once only or other our ours ourselves
out over own same she should so some such than that the their theirs
themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would
you your yours yourself yourselves also may might must shall could ought
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    """Lowercase alphanumeric tokens, stopwords removed.

    Normalizes curly apostrophes (U+2018/U+2019) to straight ones so
    possessives like "Gotama's" stay one token; drops 1-char noise.
    """
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return [t for t in _TOKEN_RE.findall(text.lower())
            if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, k1=K1, b=B):
        self.k1 = k1
        self.b = b
        self.vocab = {}    # term -> int id
        self.df = {}       # term id -> document frequency
        self.n_docs = 0
        self.avg_dl = 0.0

    def fit(self, texts):
        """Build vocab/df/avgdl from a corpus of texts."""
        lengths = []
        for text in texts:
            terms = tokenize(text)
            lengths.append(len(terms))
            for term in set(terms):
                tid = self.vocab.setdefault(term, len(self.vocab))
                self.df[tid] = self.df.get(tid, 0) + 1
        self.n_docs = len(texts)
        self.avg_dl = sum(lengths) / len(lengths) if lengths else 0.0

    def idf(self, tid):
        """Lucene-style BM25 IDF (always positive)."""
        df = self.df.get(tid, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def sparse_vector(self, text):
        """BM25 document weights for one text -> (indices, values)."""
        terms = tokenize(text)
        dl = len(terms)
        tf = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        indices, values = [], []
        denom_norm = self.k1 * (1 - self.b + self.b * dl / self.avg_dl) \
            if self.avg_dl else self.k1
        for t, count in tf.items():
            tid = self.vocab.get(t)
            if tid is None:
                continue
            w = self.idf(tid) * count * (self.k1 + 1) / (count + denom_norm)
            indices.append(tid)
            values.append(w)
        return indices, values

    def query_vector(self, text):
        """Indicator vector for query terms -> (indices, values).

        Values are 1.0: the BM25 score comes from the document-side
        weights (idf * tf-saturation), so the dot product equals BM25.
        """
        indices = []
        for t in dict.fromkeys(tokenize(text)):  # unique, keep order
            tid = self.vocab.get(t)
            if tid is not None:
                indices.append(tid)
        return indices, [1.0] * len(indices)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({
                "vocab": self.vocab,
                "df": {str(k): v for k, v in self.df.items()},
                "n_docs": self.n_docs,
                "avg_dl": self.avg_dl,
                "k1": self.k1,
                "b": self.b,
            }, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        idx = cls(k1=d.get("k1", K1), b=d.get("b", B))
        idx.vocab = {k: int(v) for k, v in d["vocab"].items()}
        idx.df = {int(k): v for k, v in d["df"].items()}
        idx.n_docs = d["n_docs"]
        idx.avg_dl = d["avg_dl"]
        return idx