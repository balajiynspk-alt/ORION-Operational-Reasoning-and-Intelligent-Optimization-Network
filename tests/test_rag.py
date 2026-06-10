"""
tests/test_rag.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for the RAG layer.

All Ollama HTTP calls and ChromaDB persistence are mocked so:
  • Tests run without a running Ollama instance.
  • Tests run without writing to disk.
"""

import math
import unittest
from unittest.mock import MagicMock, patch
from typing import List

from src.rag.embedder import Embedder, _l2_normalize
from src.rag.vector_store import VectorStore, Document, SearchResult
from src.rag.rag_engine import RAGEngine, _chunk_text


# ──────────────────────── helpers ────────────────────────────────────────────

def _unit_vec(dim: int = 4) -> List[float]:
    """Returns a normalised vector of given dimension."""
    raw = [1.0] * dim
    return _l2_normalize(raw)


def _mock_embedder(dim: int = 4) -> Embedder:
    """Returns an Embedder whose embed() always returns the same unit vector."""
    emb = MagicMock(spec=Embedder)
    emb.embed.return_value = _unit_vec(dim)
    emb.embed_batch.side_effect = lambda texts: [_unit_vec(dim)] * len(texts)
    emb.dimension.return_value = dim
    return emb


def _mock_store() -> VectorStore:
    """Returns a VectorStore mock with controllable search output."""
    store = MagicMock(spec=VectorStore)
    store.count.return_value = 1
    return store


# ──────────────────────── Embedder tests ─────────────────────────────────────

class TestL2Normalize(unittest.TestCase):
    def test_unit_vector_unchanged(self):
        vec = [1.0, 0.0, 0.0]
        result = _l2_normalize(vec)
        self.assertAlmostEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 0.0)

    def test_normalised_magnitude_is_one(self):
        vec = [3.0, 4.0]  # magnitude = 5
        result = _l2_normalize(vec)
        mag = math.sqrt(sum(x * x for x in result))
        self.assertAlmostEqual(mag, 1.0, places=6)

    def test_zero_vector_passthrough(self):
        vec = [0.0, 0.0]
        result = _l2_normalize(vec)
        self.assertEqual(result, [0.0, 0.0])


class TestEmbedderMocked(unittest.TestCase):
    """Tests Embedder HTTP logic without a real Ollama server."""

    @patch("src.rag.embedder.requests.post")
    def test_embed_returns_normalised_vector(self, mock_post):
        raw_vec = [3.0, 4.0]   # magnitude 5 → normalised [0.6, 0.8]
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"embedding": raw_vec}
        )
        emb = Embedder(model="nomic-embed-text")
        result = emb.embed("hello world")

        mag = math.sqrt(sum(x * x for x in result))
        self.assertAlmostEqual(mag, 1.0, places=5)
        self.assertAlmostEqual(result[0], 0.6, places=5)
        self.assertAlmostEqual(result[1], 0.8, places=5)

    @patch("src.rag.embedder.requests.post")
    def test_embed_caches_identical_inputs(self, mock_post):
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"embedding": [1.0, 0.0]}
        )
        emb = Embedder()
        emb.embed("test text")
        emb.embed("test text")   # second call — should hit cache
        # HTTP post should only be called once due to LRU cache
        self.assertEqual(mock_post.call_count, 1)

    @patch("src.rag.embedder.requests.post")
    def test_embed_batch_returns_list(self, mock_post):
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"embedding": [1.0, 0.0]}
        )
        emb = Embedder()
        results = emb.embed_batch(["text A", "text B", "text A"])
        self.assertEqual(len(results), 3)


# ──────────────────────── _chunk_text tests ───────────────────────────────────

class TestChunkText(unittest.TestCase):
    def test_short_text_returns_single_chunk(self):
        result = _chunk_text("Hello!", max_chars=100)
        self.assertEqual(result, ["Hello!"])

    def test_long_text_produces_multiple_chunks(self):
        text = "A" * 600
        result = _chunk_text(text, max_chars=200, overlap=50)
        self.assertTrue(len(result) > 1)

    def test_empty_text_returns_empty_list(self):
        result = _chunk_text("   ", max_chars=100)
        self.assertEqual(result, [])

    def test_overlap_creates_shared_characters(self):
        text = "0123456789"
        # max_chars=6, overlap=2 → chunks start at 0, 4, 8
        result = _chunk_text(text, max_chars=6, overlap=2)
        # chunk[0]="012345", chunk[1]="4567 89" → overlap at "45"
        self.assertTrue(result[0].endswith("45") or result[1].startswith("45"))


# ──────────────────────── VectorStore tests ───────────────────────────────────

class TestVectorStoreInMemory(unittest.TestCase):
    """Tests VectorStore using a real ephemeral ChromaDB in-memory client."""

    def _fresh_store(self) -> VectorStore:
        """Returns a VectorStore wired to a brand-new EphemeralClient with a unique collection."""
        import uuid
        import chromadb
        client = chromadb.EphemeralClient()
        name = f"col_{uuid.uuid4().hex[:8]}"
        store = VectorStore.__new__(VectorStore)
        store.persist_dir = ":memory:"
        store.collection_name = name
        store._client = client
        store._collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        return store

    def test_upsert_and_count(self):
        store = self._fresh_store()
        doc = Document(text="Python is great", metadata={"source": "test"}, doc_id="d1")
        store.upsert([doc], [_unit_vec(4)])
        self.assertEqual(store.count(), 1)

    def test_upsert_is_idempotent(self):
        store = self._fresh_store()
        doc = Document(text="Same text", metadata={"source": "test"}, doc_id="d1")
        store.upsert([doc], [_unit_vec(4)])
        store.upsert([doc], [_unit_vec(4)])  # same id → replace
        self.assertEqual(store.count(), 1)

    def test_delete_removes_document(self):
        store = self._fresh_store()
        doc = Document(text="To delete", metadata={"source": "test"}, doc_id="d_del")
        store.upsert([doc], [_unit_vec(4)])
        store.delete(["d_del"])
        self.assertEqual(store.count(), 0)

    def test_search_returns_results(self):
        store = self._fresh_store()
        doc = Document(text="Python tutorial", metadata={"source_type": "document"}, doc_id="d2")
        store.upsert([doc], [_unit_vec(4)])
        results = store.search(_unit_vec(4), top_k=3)
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], SearchResult)
        self.assertGreater(results[0].score, 0.0)

    def test_search_score_threshold_filters_results(self):
        store = self._fresh_store()
        doc = Document(text="Unrelated topic", metadata={"source": "x"}, doc_id="d3")
        store.upsert([doc], [_unit_vec(4)])
        # Threshold > 1.0 → no result can satisfy it
        results = store.search(_unit_vec(4), top_k=5, score_threshold=1.1)
        self.assertEqual(len(results), 0)

    def test_clear_resets_collection(self):
        store = self._fresh_store()
        doc = Document(text="To clear", metadata={"source": "x"}, doc_id="d4")
        store.upsert([doc], [_unit_vec(4)])
        store.clear()
        self.assertEqual(store.count(), 0)


# ──────────────────────── RAGEngine tests ────────────────────────────────────

class TestRAGEngine(unittest.TestCase):

    def _build_engine(self, search_results=None) -> RAGEngine:
        """Creates an RAGEngine with mocked embedder and store."""
        embedder = _mock_embedder()
        store = _mock_store()
        store.search.return_value = search_results or []
        engine = RAGEngine(embedder=embedder, vector_store=store, score_threshold=0.0)
        return engine

    def test_ingest_text_calls_upsert(self):
        engine = self._build_engine()
        n = engine.ingest_text("Hello world. " * 20, source="doc1")
        self.assertGreater(n, 0)
        self.assertTrue(engine.store.upsert.called)

    def test_ingest_empty_text_returns_zero(self):
        engine = self._build_engine()
        n = engine.ingest_text("   ")
        self.assertEqual(n, 0)
        engine.store.upsert.assert_not_called()

    def test_retrieve_returns_empty_when_store_empty(self):
        engine = self._build_engine()
        engine.store.count.return_value = 0
        results = engine.retrieve("some query")
        self.assertEqual(results, [])

    def test_retrieve_calls_search(self):
        sr = SearchResult("d1", "passage text", {"source": "test"}, 0.1, 0.9)
        engine = self._build_engine(search_results=[sr])
        results = engine.retrieve("my query")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].doc_id, "d1")

    def test_build_context_block_empty_results(self):
        engine = self._build_engine()
        block = engine.build_context_block([])
        self.assertEqual(block, "")

    def test_build_context_block_contains_passage(self):
        sr = SearchResult("d1", "Python is great for AI.", {"source": "doc.txt", "source_type": "document"}, 0.05, 0.95)
        engine = self._build_engine()
        block = engine.build_context_block([sr])
        self.assertIn("Python is great for AI.", block)
        self.assertIn("doc.txt", block)
        self.assertIn("95%", block)

    def test_augment_system_prompt_no_results(self):
        engine = self._build_engine(search_results=[])
        engine.store.count.return_value = 1
        augmented, results = engine.augment_system_prompt("Base prompt.", "query")
        self.assertEqual(augmented, "Base prompt.")
        self.assertEqual(results, [])

    def test_augment_system_prompt_appends_context(self):
        sr = SearchResult("d1", "Key fact here.", {"source": "s", "source_type": "document"}, 0.1, 0.9)
        engine = self._build_engine(search_results=[sr])
        augmented, results = engine.augment_system_prompt("Base.", "query")
        self.assertIn("Key fact here.", augmented)
        self.assertIn("Base.", augmented)

    def test_ingest_memory_uses_deterministic_id(self):
        engine = self._build_engine()
        engine.ingest_memory(42, "preference", "User likes Python", "python, code", 4)
        call_args = engine.store.upsert.call_args
        docs: List[Document] = call_args[0][0]
        self.assertEqual(docs[0].doc_id, "mem_42")

    def test_delete_memory_removes_correct_id(self):
        engine = self._build_engine()
        engine.delete_memory(42)
        engine.store.delete.assert_called_once_with(["mem_42"])


if __name__ == "__main__":
    unittest.main()
