# 🔱 ORION: Autonomous AI Operating System (AI-OS)

ORION is a state-of-the-art, offline-first Autonomous AI Operating System. It integrates cooperative multi-agent teams, hybrid vector-graph cognitive memory networks, screen vision perception, runtime plugin hot-reloading, self-improving prompt optimization, and a centralized control center.

---

## 🚀 Key Capabilities

1. **💬 Control Center Dashboard**: A multi-tab Streamlit dashboard managing interactive conversations, autonomous task pipelines, runtime plugins, SQLite long-term memories, agent statistics, and real-time logs tailing.
2. **👥 AI Team Collaboration**: CTO, Backend, Frontend, QA, DevOps, and ML Engineer agents delegate tasks and exchange deliverables via a thread-safe Shared Blackboard.
3. **🧠 Hybrid Vector-Graph Memory**: Combines semantic embeddings with NetworkX graph structures to query $N$-hop conceptual relations missing from cosine similarity.
4. **⚙️ Computer Use & Vision**: Captures screenshots, detects UI coordinate offsets via OpenCV, locates elements using OCR, controls cursor inputs via PyAutoGUI, and runs self-verification outcome loops.
5. **📈 Self-Improvement Engine**: Logs task successes and failures in SQLite, using the LLM to automatically refine system prompts and tool guidelines for failed runs.
6. **📂 Personal Data Lake**: Indexes browser history logs, notes, emails, and PDFs, exposing unified SQL keyword queries and extraction metrics.

---

## 📁 Project Structure

```
d:/self/
├── config/
│   └── config.yaml           # Core system configurations
├── data/
│   ├── assistant.db          # Main SQLite storage (chat session history, LTM, habits)
│   └── logs/
│       └── assistant.log     # Real-time console logs
├── src/
│   ├── agent/                # Agents (Orchestrator, Planner, Coding, Research, AI Team, Twin)
│   ├── plugins/              # Dynamic marketplace plugins registry
│   ├── rag/                  # Cognitive memory (RAG, Knowledge Graph, Data Lake)
│   ├── tools/                # Hardwar drivers (Browser, Scraper, OS executor, Vision, Trainer)
│   └── ui/
│       └── app.py            # Streamlit Control Center application
└── tests/                    # 299+ Unit and Integration test modules
```

---

## 🛠️ Getting Started

### 1. Install Dependencies
Verify you have Python 3.13 installed, then install workspace requirements:
```bash
pip install -r requirements.txt
```

### 2. Launch the Control Center
Ensure Ollama service is active (`ollama serve`), then run:
```bash
streamlit run src/ui/app.py
```

### 3. Run the Test Suite
Validate the entire workspace build (299 tests) using unittest:
```bash
python -m unittest discover tests -v
```
