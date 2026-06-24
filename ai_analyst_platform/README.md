# AI Analyst Platform

A production-ready Python project demonstrating integration of:
- **Model Serving** – Anthropic Claude API with streaming
- **Retrieval (RAG)** – Vector-based document search with FAISS
- **Agentic Workflows** – Tool-using agents with memory and planning
- **Analyst-Facing Components** – Structured reports, dashboards, and data analysis

## Architecture

```
ai_analyst_platform/
├── src/
│   ├── serving/        # Model serving layer
│   │   ├── model_client.py      # Claude API client with retry/streaming
│   │   └── prompt_templates.py  # Structured prompt management
│   ├── retrieval/      # RAG pipeline
│   │   ├── vector_store.py      # FAISS-based vector store
│   │   ├── embedder.py          # Text embedding (sentence-transformers)
│   │   └── retriever.py         # Hybrid retrieval (dense + keyword)
│   ├── agent/          # Agentic components
│   │   ├── tools.py             # Tool definitions (calculator, search, code)
│   │   ├── planner.py           # ReAct-style planning loop
│   │   └── memory.py            # Conversation + episodic memory
│   └── analyst/        # Analyst-facing outputs
│       ├── report_generator.py  # Structured markdown/JSON reports
│       ├── data_analyzer.py     # Pandas-based data analysis
│       └── dashboard.py         # CLI dashboard with rich
├── data/
│   └── sample_docs.json         # Sample knowledge base
├── tests/
│   ├── test_retrieval.py
│   ├── test_agent.py
│   └── test_serving.py
├── main.py                      # Entry point – interactive analyst
├── requirements.txt
└── .env.example
```

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
python main.py
```

## Key Concepts Demonstrated

| Component | Technology | File |
|-----------|-----------|------|
| Model Serving | Anthropic SDK + streaming | `src/serving/model_client.py` |
| Embeddings | sentence-transformers | `src/retrieval/embedder.py` |
| Vector Search | FAISS | `src/retrieval/vector_store.py` |
| RAG Pipeline | Hybrid retrieval | `src/retrieval/retriever.py` |
| Tool Use | Custom tools + Claude | `src/agent/tools.py` |
| ReAct Agent | Plan-Act-Observe loop | `src/agent/planner.py` |
| Memory | In-memory + file persistence | `src/agent/memory.py` |
| Data Analysis | Pandas + NumPy | `src/analyst/data_analyzer.py` |
| Reports | Structured markdown output | `src/analyst/report_generator.py` |
