"""
src/agent/graph_memory.py
──────────────────────────────────────────────────────────────────────────────
Knowledge Graph Memory System.
Integrates vector store search with graph traversal (NetworkX) to provide
highly context-aware, relation-linked local memories.
"""

import json
import os
import logging
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class GraphMemorySystem:
    """Manages an entity-relationship graph utilizing NetworkX with vector-store hooks."""

    def __init__(self, persistence_path: str = "data/graph_memory.json"):
        self.persistence_path = persistence_path
        self._graph = None
        self._networkx_loaded = False
        self._fallback_graph: Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]] = {}
        
        # Initialize graph
        self._get_graph()
        self.load_graph()

    def _get_graph(self) -> Any:
        """Lazy loads NetworkX Graph structure."""
        if self._graph is not None:
            return self._graph
        try:
            import networkx as nx
            self._graph = nx.MultiDiGraph()
            self._networkx_loaded = True
            return self._graph
        except ImportError:
            logger.warning("networkx library not found. Running in dictionary fallback mode.")
            self._networkx_loaded = False
            return None

    def add_node(self, node_id: str, label: str, node_type: str, metadata: Dict[str, Any] = None) -> None:
        """Adds a node to the graph database."""
        g = self._get_graph()
        meta = metadata or {}
        meta.update({"label": label, "type": node_type})

        if self._networkx_loaded:
            g.add_node(node_id, **meta)
        else:
            self._fallback_graph.setdefault(node_id, {"attrs": {}, "edges": {}})
            self._fallback_graph[node_id]["attrs"] = meta

    def add_edge(self, source: str, target: str, relation: str, weight: float = 1.0) -> None:
        """Adds a relation edge between source and target nodes."""
        g = self._get_graph()
        
        # Verify nodes exist
        self.add_node(source, source, "concept")
        self.add_node(target, target, "concept")

        if self._networkx_loaded:
            g.add_edge(source, target, key=relation, relation=relation, weight=weight)
        else:
            edges = self._fallback_graph[source].setdefault("edges", {})
            edges.setdefault(target, []).append((relation, {"weight": weight}))

    def extract_triples_llm(self, ollama_client: Any, text: str, model: str = "llama3") -> List[Tuple[str, str, str]]:
        """Asks Ollama to extract entity triples: (Subject, Relation, Object)."""
        system_prompt = (
            "You are a Knowledge Graph Extractor. Extract entity-relation triples from the input text.\n"
            "Output JSON format only: [{\"subject\": \"...\", \"relation\": \"...\", \"object\": \"...\"}]"
        )
        try:
            res = ollama_client.generate_chat_response(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Extract triples: {text}"}
                ],
                model=model
            )
            # Parse response
            data = json.loads(res.strip())
            triples = []
            for item in data:
                subj = item.get("subject")
                rel = item.get("relation")
                obj = item.get("object")
                if subj and rel and obj:
                    triples.append((subj.strip(), rel.strip(), obj.strip()))
            return triples
        except Exception as exc:
            logger.error("Failed to extract triples via LLM: %s", exc)
            # Heuristic fallback parsing: find simple "A is B" patterns
            return []

    def link_memory_node(self, memory_id: str, content: str, entities: List[str]) -> None:
        """Links a text memory block ID to extracted entity nodes."""
        self.add_node(memory_id, content[:40], "memory", {"content": content})
        for ent in entities:
            ent_id = f"entity_{ent.lower().replace(' ', '_')}"
            self.add_node(ent_id, ent, "entity")
            self.add_edge(memory_id, ent_id, "references")

    def get_neighbors(self, node_id: str) -> List[Tuple[str, str, float]]:
        """Retrieves neighbor tuples: (neighbor_id, relation, weight)."""
        g = self._get_graph()
        neighbors = []

        if self._networkx_loaded:
            if not g.has_node(node_id):
                return []
            # Gather out edges
            for u, v, key, data in g.out_edges(node_id, keys=True, data=True):
                neighbors.append((v, data.get("relation", key), data.get("weight", 1.0)))
            # Gather in edges
            for u, v, key, data in g.in_edges(node_id, keys=True, data=True):
                neighbors.append((u, data.get("relation", key), data.get("weight", 1.0)))
        else:
            if node_id not in self._fallback_graph:
                return []
            edges = self._fallback_graph[node_id].get("edges", {})
            for target, edge_list in edges.items():
                for rel, attrs in edge_list:
                    neighbors.append((target, rel, attrs.get("weight", 1.0)))
            
            # Traversal for in-edges in fallback dict
            for source, data in self._fallback_graph.items():
                edges_dict = data.get("edges", {})
                if node_id in edges_dict:
                    for rel, attrs in edges_dict[node_id]:
                        neighbors.append((source, rel, attrs.get("weight", 1.0)))

        return list(set(neighbors))

    def hybrid_search(self, seed_nodes: List[str], hops: int = 1) -> Set[str]:
        """
        Traverses hops starting from seed nodes.
        Returns a set of related nodes/facts.
        """
        visited: Set[str] = set()
        queue = [(node, 0) for node in seed_nodes]

        while queue:
            current, current_hop = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)

            if current_hop < hops:
                for neighbor, rel, w in self.get_neighbors(current):
                    if neighbor not in visited:
                        queue.append((neighbor, current_hop + 1))

        return visited

    def save_graph(self) -> None:
        """Serializes node and edge mappings to a local JSON file."""
        os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
        
        data_to_save = {}
        if self._networkx_loaded:
            g = self._get_graph()
            nodes = {n: g.nodes[n] for n in g.nodes}
            edges = []
            for u, v, key, data in g.edges(keys=True, data=True):
                edges.append({"source": u, "target": v, "relation": data.get("relation", key), "weight": data.get("weight", 1.0)})
            data_to_save = {"nodes": nodes, "edges": edges}
        else:
            data_to_save = {"fallback_graph": self._fallback_graph}

        with open(self.persistence_path, "w", encoding="utf-8") as f:
            json.dump(data_to_save, f, indent=2)
            logger.info("Saved knowledge graph memory system data.")

    def load_graph(self) -> None:
        """Deserializes nodes and edges from persistence file."""
        if not os.path.exists(self.persistence_path):
            return
        
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if self._networkx_loaded:
                g = self._get_graph()
                g.clear()
                # Load nodes
                for n_id, attrs in data.get("nodes", {}).items():
                    g.add_node(n_id, **attrs)
                # Load edges
                for edge in data.get("edges", []):
                    g.add_edge(
                        edge["source"], 
                        edge["target"], 
                        key=edge["relation"], 
                        relation=edge["relation"], 
                        weight=edge["weight"]
                    )
            else:
                self._fallback_graph = data.get("fallback_graph", {})
            logger.info("Loaded knowledge graph memory system data.")
        except Exception as exc:
            logger.error("Failed to load persistence graph data: %s", exc)
