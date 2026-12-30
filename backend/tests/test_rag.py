"""Unit tests for the book RAG pipeline modules (AVA-35).

Pure-CPU coverage of the logic moved from the ~/rag-docs prototype:
BM25 tokenization/vocab behavior and heading-aware .docx chunking. No
Qdrant or Ollama needed — the retrieval path itself is verified live
against the compose services (AVA-35 acceptance criteria).
"""

import tempfile
import unittest
from pathlib import Path

import docx

from app.rag.bm25 import BM25Index, tokenize
from app.rag.ingest import build_chunks, slugify


class TestTokenize(unittest.TestCase):
    def test_stopwords_and_short_tokens_dropped(self):
        tokens = tokenize("The teaching of suffering")
        self.assertIn("teaching", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("of", tokens)

    def test_curly_apostrophe_keeps_possessive_one_token(self):
        tokens = tokenize("The Buddha\u2019s first sermon")
        self.assertIn("buddha's", tokens)


class TestBM25Index(unittest.TestCase):
    def setUp(self):
        self.idx = BM25Index()
        self.idx.fit(["the lord teaches suffering",
                      "suffering has a cause",
                      "the noble truth"])

    def test_idf_is_positive(self):
        for tid in self.idx.vocab.values():
            self.assertGreater(self.idx.idf(tid), 0.0)

    def test_query_vector_is_indicator_and_vocab_filtered(self):
        indices, values = self.idx.query_vector("suffering zzunknown")
        # only in-vocab terms survive; values are all 1.0 indicators
        self.assertEqual(values, [1.0] * len(indices))
        self.assertEqual(len(indices), 1)  # "zzunknown" not in vocab

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            self.idx.save(str(path))
            loaded = BM25Index.load(str(path))
        self.assertEqual(loaded.vocab, self.idx.vocab)
        self.assertEqual(loaded.n_docs, self.idx.n_docs)
        self.assertAlmostEqual(loaded.avg_dl, self.idx.avg_dl)


class TestSlugify(unittest.TestCase):
    def test_title_to_slug(self):
        self.assertEqual(
            slugify("The Buddha for Modern Minds"),
            "the-buddha-for-modern-minds")
        self.assertEqual(slugify("  Hello, World!  "), "hello-world")


class TestBuildChunks(unittest.TestCase):
    def _make_docx(self, path):
        doc = docx.Document()
        doc.add_paragraph("Root", style="Heading 1")
        doc.add_paragraph("Chapter One", style="Heading 2")
        # ~301 chars each: three paragraphs cross MAX_CHUNK (900) -> flush
        for i in range(3):
            doc.add_paragraph("word " * 60 + str(i))
        doc.add_paragraph("Chapter Two", style="Heading 2")
        doc.add_paragraph("Another section body.")
        doc.save(str(path))

    def test_heading_boundaries_and_size_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.docx"
            self._make_docx(path)
            chunks = build_chunks(str(path))
        # Heading flush splits at "Chapter Two"; size flush kept chunk 1
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["heading_path"], "Root > Chapter One")
        self.assertEqual(chunks[1]["heading_path"], "Root > Chapter Two")
        self.assertEqual([c["order"] for c in chunks], [0, 1])
        # chunk 1 crossed MAX_CHUNK via paragraph accumulation
        self.assertGreater(len(chunks[0]["text"]), 900)
        self.assertLess(len(chunks[1]["text"]), 100)

    def test_tables_become_pipe_joined_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.docx"
            doc = docx.Document()
            doc.add_paragraph("Intro")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "a"
            table.cell(0, 1).text = "b"
            table.cell(1, 0).text = "c"
            table.cell(1, 1).text = "d"
            doc.save(str(path))
            chunks = build_chunks(str(path))
        self.assertEqual(len(chunks), 1)
        self.assertIn("a | b", chunks[0]["text"])
        self.assertIn("c | d", chunks[0]["text"])


if __name__ == "__main__":
    unittest.main()