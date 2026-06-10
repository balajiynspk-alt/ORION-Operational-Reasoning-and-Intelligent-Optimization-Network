"""
tests/test_graph_memory.py — Unit tests for the Knowledge Graph Memory System.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.agent.graph_memory import GraphMemorySystem


class TestGraphMemorySystem(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persistence_path = os.path.join(self.temp_dir, "test_gm.json")
        self.system = GraphMemorySystem(persistence_path=self.persistence_path)

    def tearDown(self):
        if os.path.exists(self.persistence_path):
            try:
                os.remove(self.persistence_path)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_add_nodes_and_edges(self):
        """Verifies nodes and edges registration."""
        self.system.add_node("m-1", "Query details", "memory")
        self.system.add_node("e-1", "John", "entity")
        self.system.add_edge("m-1", "e-1", "mentions", weight=2.0)

        neighbors = self.system.get_neighbors("m-1")
        self.assertEqual(len(neighbors), 1)
        self.assertEqual(neighbors[0][0], "e-1")
        self.assertEqual(neighbors[0][1], "mentions")
        self.assertEqual(neighbors[0][2], 2.0)

    def test_hybrid_search_traversal_hops(self):
        """Checks N-hop query neighborhood traverser returns transitive paths."""
        # m-1 -> e-1 -> e-2
        self.system.add_edge("m-1", "e-1", "mentions")
        self.system.add_edge("e-1", "e-2", "works_with")

        # 1-hop search from m-1 should include e-1, but not e-2
        results_1 = self.system.hybrid_search(["m-1"], hops=1)
        self.assertIn("m-1", results_1)
        self.assertIn("e-1", results_1)
        self.assertNotIn("e-2", results_1)

        # 2-hop search should expand to include e-2
        results_2 = self.system.hybrid_search(["m-1"], hops=2)
        self.assertIn("m-1", results_2)
        self.assertIn("e-1", results_2)
        self.assertIn("e-2", results_2)

    def test_save_and_load_persistence(self):
        """Checks graph state saves and restores correctly from persistence schema."""
        self.system.add_edge("n-1", "n-2", "connected")
        self.system.save_graph()

        # Load into new system instance
        new_system = GraphMemorySystem(persistence_path=self.persistence_path)
        new_system.load_graph()
        
        neighbors = new_system.get_neighbors("n-1")
        self.assertEqual(len(neighbors), 1)
        self.assertEqual(neighbors[0][0], "n-2")
        self.assertEqual(neighbors[0][1], "connected")

    def test_llm_triple_extraction_mock(self):
        """Verifies json parsing of Ollama outputs into triples."""
        mock_ollama = MagicMock()
        mock_ollama.generate_chat_response.return_value = (
            '[{"subject": "DeepMind", "relation": "released", "object": "Orion"}]'
        )

        triples = self.system.extract_triples_llm(mock_ollama, "DeepMind released Orion.")
        self.assertEqual(len(triples), 1)
        self.assertEqual(triples[0], ("DeepMind", "released", "Orion"))


if __name__ == "__main__":
    unittest.main()
