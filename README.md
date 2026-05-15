---
title: AI Research Copilot 2025
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.14.0
python_version: '3.13'
app_file: app.py
pinned: true
tags:
- ml-intern
- langgraph
- rag
- groq
- arxiv
- research-assistant
- agentic-rag
short_description: Agentic RAG over arXiv with LangGraph + Groq
---

# 🧠 AI Research Copilot 2025

An **agentic research assistant** built with LangGraph, Corrective RAG (CRAG), and Groq's free-tier LLMs. Ask any research question and get a comprehensive briefing synthesized from real arXiv papers.

## ✨ Features

- **5-Node Agent Graph** — Retrieve → Grade → Rewrite → Rerank → Synthesize
- **Corrective RAG (CRAG)** — Self-correcting retrieval with automatic query rewriting
- **Real-time arXiv Search** — Live access to scientific papers
- **Dual LLM Strategy** — Llama-3.3-70B primary + Llama-3.1-8B fallback (both free via Groq)
- **No API Key Quick Search** — Browse arXiv papers without any key

## 🏗️ Architecture

```
User Query → [Retrieve] → [Grade] → [Rewrite?] → [Rerank] → [Synthesize] → Research Briefing
                                        ↓
                             (if <2 relevant papers)
                                        ↓
                           [Rewrite Query] → [Retrieve Again]
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph (StateGraph) |
| Primary LLM | Groq Llama-3.3-70B-Versatile |
| Fallback LLM | Groq Llama-3.1-8B-Instant |
| Retrieval | arXiv API |
| Pattern | Corrective RAG (CRAG) |
| UI | Gradio |

## 🚀 Getting Started

### Option 1: Use the Space directly
1. Go to the **Settings** tab
2. Enter your free Groq API key (get one at [console.groq.com](https://console.groq.com))
3. Ask a research question!

### Option 2: Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY="gsk_your_key_here"
python app.py
```

## 📝 How It Works

1. **RETRIEVE**: Queries arXiv API with the user's question. Returns up to 8 papers with full metadata.
2. **GRADE**: LLM evaluates each paper's relevance using structured JSON output.
3. **REWRITE** (conditional): If fewer than 2 papers pass grading, the LLM reformulates the query with better academic keywords.
4. **RERANK**: LLM scores and reorders papers by relevance to the specific question.
5. **SYNTHESIZE**: Generates a comprehensive research briefing with citations, key findings, and reading recommendations.

## 🔑 API Keys

- **Groq**: Free tier, no credit card required. Get yours at [console.groq.com](https://console.groq.com)
  - Llama-3.3-70B: ~30 req/min, 1,000 req/day
  - Llama-3.1-8B: ~30 req/min, 14,400 req/day

## 📄 License

MIT
