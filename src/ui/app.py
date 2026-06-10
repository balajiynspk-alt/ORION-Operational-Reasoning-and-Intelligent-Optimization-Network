import os
import uuid
import logging
import streamlit as st

from src.utils.logger import setup_logger
from src.database.db import DBManager
from src.agent.ollama_client import OllamaClient
from src.agent.memory import MemoryManager
from src.agent.orchestrator import AgentOrchestrator
from src.plugins.base import PluginContext, Permission
from src.plugins.manager import PluginManager
from src.agent.goal_executor import GoalExecutor

# Initialize production logging
setup_logger()
logger = logging.getLogger(__name__)

# Initialize core services
@st.cache_resource
def get_services():
    db = DBManager()
    ollama = OllamaClient()
    memory = MemoryManager(db)
    
    # Initialize RAG Engine dynamically
    try:
        from src.rag.rag_engine import RAGEngine
        rag = RAGEngine(ollama)
    except Exception as exc:
        logger.warning("RAGEngine failed to initialize: %s", exc)
        rag = None

    orchestrator = AgentOrchestrator(ollama, memory, db, rag_engine=rag)
    
    # Plugin Context
    plugin_ctx = PluginContext(db_manager=db, ollama_client=ollama, rag_engine=rag)
    plugin_mgr = PluginManager(context=plugin_ctx)
    plugin_mgr.load_all()
    
    # Goal Executor
    goal_executor = GoalExecutor(registry=orchestrator.registry, ollama_client=ollama)
    
    return db, ollama, memory, orchestrator, rag, plugin_mgr, goal_executor

db, ollama, memory, orchestrator, rag, plugin_mgr, goal_executor = get_services()

# --- Page Setup & Vanilla CSS Injection ---
st.set_page_config(
    page_title="ORION Control Center",
    page_icon="🔱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling sheet
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background-color: #0b0c10;
        color: #c5c6c7;
    }
    
    /* Control Center Title Header */
    .app-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1f4068, #162447, #e43f5a);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    
    .app-subtitle {
        font-size: 0.95rem;
        color: #8f94fb;
        margin-bottom: 1.5rem;
    }
    
    /* Sidebar containers */
    .sidebar-section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #ffffff;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 0.2rem;
    }
    
    /* Metrics box */
    .metric-card {
        padding: 0.6rem;
        background: rgba(31, 40, 51, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 6px;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
    }
    
    .metric-value {
        font-size: 1.05rem;
        font-weight: bold;
        color: #66fcf1;
    }
    
    /* Logs Console */
    .console-logs {
        font-family: 'Courier New', Courier, monospace;
        background-color: #1a1a1a;
        color: #00ff00;
        padding: 1rem;
        border-radius: 5px;
        height: 300px;
        overflow-y: scroll;
        font-size: 0.85rem;
        white-space: pre-wrap;
    }
    
    /* Chat bubbles */
    .chat-bubble {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.8rem;
        line-height: 1.6;
        border: 1px solid transparent;
        font-size: 0.95rem;
    }
    
    .chat-bubble-user {
        background-color: rgba(102, 252, 241, 0.08);
        border-color: rgba(102, 252, 241, 0.15);
        color: #e0fcfb;
    }
    
    .chat-bubble-assistant {
        background-color: rgba(31, 40, 51, 0.7);
        border-color: rgba(255, 255, 255, 0.03);
        color: #f1f5f9;
    }
</style>
""", unsafe_allow_html=True)

# Connection Check
ollama_online = ollama.check_connection()

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("<h2 style='font-size:1.4rem; font-weight:700; margin-bottom:1rem; color:#ffffff;'>🔱 ORION System</h2>", unsafe_allow_html=True)
    
    # 1. Connection Status
    if ollama_online:
        st.markdown('<span style="color:#10b981; font-weight:600;">🟢 Ollama Server Online</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#ef4444; font-weight:600;">🔴 Ollama Server Offline</span>', unsafe_allow_html=True)
        st.info("Start Ollama service on your local machine (`ollama serve`) to connect.")

    # 2. Model selector
    available_models = ollama.get_available_models() if ollama_online else []
    if available_models:
        selected_model = st.selectbox("Select Model", options=available_models, index=0)
    else:
        selected_model = st.selectbox("Select Model", options=["No models available"], disabled=True)

    # 3. Quick System Info
    st.markdown('<div class="sidebar-section-header">📈 System Info</div>', unsafe_allow_html=True)
    db_size_kb = 0.0
    if os.path.exists("data/assistant.db"):
        db_size_kb = os.path.getsize("data/assistant.db") / 1024.0
    st.markdown(f"**SQLite Database**: {db_size_kb:.1f} KB")
    st.markdown(f"**Total Memories**: {len(db.get_all_memories())}")
    st.markdown(f"**Active Plugins**: {len(plugin_mgr.loaded_plugins)}")

    # 4. Voice Controls Toggle
    st.markdown('<div class="sidebar-section-header">🎙️ Voice Commands</div>', unsafe_allow_html=True)
    voice_active = st.checkbox("Enable Wake-Word Listening")
    if voice_active:
        st.info("Continuous voice assistant listening active... Say 'Hey ORION' to command.")
    else:
        st.caption("Voice triggers disabled.")

# --- Main Tabs ---
tab_chat, tab_tasks, tab_plugins, tab_memory, tab_agents, tab_logs = st.tabs([
    "💬 Chat Center",
    "📋 Task Manager",
    "🛠️ Plugin Manager",
    "🧠 Memory Viewer",
    "📈 Agent Monitor",
    "📝 Logs Console"
])

# ────────────────── 1. CHAT CENTER ──────────────────
with tab_chat:
    st.subheader("Interactive Assistant Chat")
    
    # Session Selector
    sessions = db.get_all_sessions()
    if sessions:
        if "active_session" not in st.session_state:
            st.session_state["active_session"] = sessions[0]["id"]
        
        session_id = st.session_state["active_session"]
        
        # New Session Button
        if st.button("➕ Start New Chat Session"):
            new_id = str(uuid.uuid4())
            db.create_session(new_id, f"Session {len(sessions) + 1}")
            st.session_state["active_session"] = new_id
            st.rerun()

        # Render Messages
        chat_history = db.fetch_chat_history(session_id)
        for msg in chat_history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.markdown(f'<div class="chat-bubble chat-bubble-user"><b>You:</b><br>{content}</div>', unsafe_allow_html=True)
            elif role == "assistant":
                st.markdown(f'<div class="chat-bubble chat-bubble-assistant"><b>Assistant:</b><br>{content}</div>', unsafe_allow_html=True)

        # Chat input
        if user_input := st.chat_input("Ask ORION anything...", key="chat_input_key", disabled=not ollama_online):
            st.markdown(f'<div class="chat-bubble chat-bubble-user"><b>You:</b><br>{user_input}</div>', unsafe_allow_html=True)
            
            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""
                for chunk in orchestrator.process_prompt_stream(
                    session_id=session_id, 
                    prompt=user_input, 
                    model=selected_model
                ):
                    full_response += chunk
                    response_placeholder.markdown(full_response)
            st.rerun()
    else:
        st.info("No active chat sessions. Click '➕ Start New Chat Session' to begin.")
        if st.button("➕ Start First Chat Session"):
            new_id = str(uuid.uuid4())
            db.create_session(new_id, "Session 1")
            st.session_state["active_session"] = new_id
            st.rerun()

# ────────────────── 2. TASK MANAGER ──────────────────
with tab_tasks:
    st.subheader("Autonomous Goal Execution System")
    goal_input = st.text_input("Enter a complex goal (e.g., 'Scrape wiki on AI and review coding preferences')")
    
    if st.button("🚀 Execute Goal", use_container_width=True):
        if not goal_input:
            st.warning("Please enter a goal statement.")
        else:
            st.markdown("### Execution Progress Log")
            progress_area = st.empty()
            full_log = ""
            for step_log in goal_executor.run_goal_stream(goal_input):
                full_log += step_log
                progress_area.text(full_log)
            st.success("Autonomous goal execution run completed.")

# ────────────────── 3. PLUGIN MANAGER ──────────────────
with tab_plugins:
    st.subheader("Runtime Skills & Plugins")
    discovered = plugin_mgr.discover_plugins()
    
    if not discovered:
        st.info("No plugins discovered in src/plugins/active/")
    else:
        for p_name in discovered:
            col1, col2, col3 = st.columns([0.6, 0.2, 0.2])
            is_loaded = p_name in [p.lower() for p in plugin_mgr.loaded_plugins.keys()]
            
            with col1:
                st.markdown(f"**📦 {p_name.upper()}** (Status: {'🟢 Active' if is_loaded else '🔴 Inactive'})")
                
            with col2:
                if is_loaded:
                    if st.button("Disable", key=f"disable_{p_name}"):
                        plugin_mgr.unload_plugin(p_name)
                        st.rerun()
                else:
                    if st.button("Enable", key=f"enable_{p_name}"):
                        plugin_mgr.load_plugin(p_name)
                        st.rerun()
            with col3:
                if st.button("Hot-Reload", key=f"reload_{p_name}"):
                    # Relocate class name
                    c_name = [k for k in plugin_mgr.loaded_plugins.keys() if k.lower() == p_name]
                    if c_name:
                        plugin_mgr.reload_plugin(c_name[0], p_name)
                    else:
                        plugin_mgr.load_plugin(p_name)
                    st.success(f"{p_name} reloaded.")
                    st.rerun()

# ────────────────── 4. MEMORY VIEWER ──────────────────
with tab_memory:
    st.subheader("Long-Term & Semantic Memory Records")
    memories = db.get_all_memories()
    if memories:
        for idx, m in enumerate(memories):
            st.markdown(
                f"**Memory #{idx+1}** [{m['category'].upper()}] - {m['content']}"
            )
    else:
        st.info("No long-term memories stored in database yet.")

# ────────────────── 5. AGENT MONITOR ──────────────────
with tab_agents:
    st.subheader("Multi-Agent Collaborative Network Monitor")
    
    agents = [
        {"role": "Planner Coordinator", "status": "🟢 Idle", "description": "Decomposes goals and routes queries."},
        {"role": "Coding Agent", "status": "🟢 Idle", "description": "Generates, reviews, and documents Python/C++/Java code."},
        {"role": "Memory Agent", "status": "🟢 Idle", "description": "Reads and persists SQLite long-term preferences."},
        {"role": "Browser Agent", "status": "🟢 Idle", "description": "Executes Selenium script automations."},
        {"role": "Scraper Agent", "status": "🟢 Idle", "description": "Extracts tables and headlines using BeautifulSoup."},
        {"role": "Vision Agent", "status": "🟢 Idle", "description": "OCR, button detection, and screenshot understanding."},
        {"role": "Voice Agent", "status": "🟢 Idle", "description": "Whisper STT and SAPI5 TTS listener."}
    ]
    
    for agent in agents:
        col1, col2, col3 = st.columns([0.3, 0.2, 0.5])
        with col1:
            st.markdown(f"**👤 {agent['role']}**")
        with col2:
            st.markdown(agent["status"])
        with col3:
            st.markdown(agent["description"])

# ────────────────── 6. LOGS CONSOLE ──────────────────
with tab_logs:
    st.subheader("Real-Time System Log Tailing")
    log_file_path = "data/logs/assistant.log"
    
    if os.path.exists(log_file_path):
        with open(log_file_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
            # Tail the last 50 lines
            tail = "".join(lines[-50:])
        st.markdown(f'<div class="console-logs">{tail}</div>', unsafe_allow_html=True)
    else:
        st.info("Log file 'data/logs/assistant.log' not found yet.")
