"""
AI Research Copilot 2025 — Gradio Interface
============================================
Agentic research assistant with LangGraph + Corrective RAG over arXiv.
Uses Groq (Llama-3.3-70B-Versatile) as primary LLM with Llama-3.1-8B-Instant fallback.
"""

import os
import gradio as gr
from research_copilot import build_research_graph, search_arxiv


# ─────────────────────────────────────────────────────────────────────────────
# Streaming Research Interface
# ─────────────────────────────────────────────────────────────────────────────

def run_research(question: str, progress=gr.Progress(track_tqdm=False)):
    """Run the research copilot and stream status updates."""
    if not question.strip():
        return "Please enter a research question.", "⚠️ No question provided"

    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return "❌ **GROQ_API_KEY not set.** Please add your Groq API key in the Settings tab or set it as a Space secret.", "❌ Missing API key"

    graph = build_research_graph()

    initial_state = {
        "question": question.strip(),
        "refined_query": "",
        "papers": [],
        "graded_papers": [],
        "reranked_papers": [],
        "generation": "",
        "retry_count": 0,
        "status": "🚀 Starting research..."
    }

    statuses = ["🚀 Starting research..."]
    final_generation = ""

    try:
        for chunk in graph.stream(initial_state, stream_mode="values"):
            if "status" in chunk and chunk["status"] and chunk["status"] not in statuses:
                statuses.append(chunk["status"])
            if "generation" in chunk and chunk["generation"]:
                final_generation = chunk["generation"]
    except Exception as e:
        error_msg = str(e)
        if "rate_limit" in error_msg.lower() or "429" in error_msg:
            return "⚠️ **Rate limit reached on Groq free tier.** Please wait 1-2 minutes and try again. The free tier allows ~30 requests/minute.", "\n".join(statuses + [f"❌ Rate limited: {error_msg}"])
        return f"❌ **Error:** {error_msg}\n\nPlease check your API key and try again.", "\n".join(statuses + [f"❌ Error: {error_msg}"])

    status_log = "\n".join(statuses)
    return final_generation or "No results generated.", status_log


def quick_search(query: str):
    """Quick arXiv search without full agent pipeline (no API key needed)."""
    if not query.strip():
        return "Please enter a search query."
    
    papers = search_arxiv(query.strip(), max_results=10)
    if not papers:
        return "No papers found. Try different keywords."
    
    result = f"## 🔍 Found {len(papers)} papers for: *{query}*\n\n"
    for i, paper in enumerate(papers, 1):
        result += f"### {i}. {paper.title}\n"
        result += f"**Authors:** {paper.authors}\n\n"
        result += f"**Published:** {paper.published}\n\n"
        result += f"**Abstract:** {paper.summary[:300]}{'...' if len(paper.summary) > 300 else ''}\n\n"
        result += f"🔗 [{paper.url}]({paper.url})\n\n---\n\n"
    
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

DESCRIPTION = """
# 🧠 AI Research Copilot 2025

An **agentic research assistant** powered by:
- 🔗 **LangGraph** — Multi-node agent graph with Corrective RAG (CRAG) pattern
- 📄 **arXiv API** — Real-time access to scientific papers
- ⚡ **Groq** (Llama-3.3-70B-Versatile) — Ultra-fast inference as primary LLM
- 🔄 **Llama-3.1-8B-Instant** — Automatic fallback for rate limit resilience

### 🏗️ Agent Architecture
```
User Query → [Retrieve] → [Grade] → [Rewrite?] → [Rerank] → [Synthesize] → Research Briefing
                                         ↓
                              (if <2 relevant papers)
                                         ↓
                            [Rewrite Query] → [Retrieve Again]
```

The agent performs **5-stage Corrective RAG**:
1. **Retrieve** — Searches arXiv for relevant papers
2. **Grade** — LLM evaluates each paper's relevance to your question
3. **Rewrite** — If too few papers pass grading, reformulates the query
4. **Rerank** — Sorts remaining papers by relevance score
5. **Synthesize** — Generates a comprehensive research briefing with citations
"""

def create_demo():
    with gr.Blocks(title="AI Research Copilot 2025") as demo:
        gr.Markdown(DESCRIPTION)
        
        with gr.Tabs():
            # ── Tab 1: Full Agent Research ──
            with gr.TabItem("🧠 Deep Research (Agent)", id="agent"):
                gr.Markdown("### Ask a research question and the agent will retrieve, grade, rerank, and synthesize arXiv papers.")
                
                with gr.Row():
                    with gr.Column(scale=4):
                        question_input = gr.Textbox(
                            label="Research Question",
                            placeholder="e.g., What are the latest advances in agentic RAG systems?",
                            lines=2,
                        )
                    with gr.Column(scale=1):
                        research_btn = gr.Button("🔬 Research", variant="primary", size="lg")
                
                with gr.Row():
                    with gr.Column(scale=3):
                        output = gr.Markdown(label="Research Briefing", value="*Enter a question and click Research...*")
                    with gr.Column(scale=1):
                        status_output = gr.Textbox(
                            label="Agent Status Log",
                            lines=12,
                            interactive=False,
                        )
                
                gr.Examples(
                    examples=[
                        ["What are the latest advances in agentic RAG systems?"],
                        ["How does RLHF compare to DPO for LLM alignment?"],
                        ["What are state-of-the-art methods for long context in transformers?"],
                        ["Latest research on multimodal large language models 2024-2025"],
                        ["What techniques improve reasoning in small language models?"],
                        ["Survey of graph neural networks for drug discovery"],
                    ],
                    inputs=question_input,
                )
                
                research_btn.click(
                    fn=run_research,
                    inputs=question_input,
                    outputs=[output, status_output],
                )
                question_input.submit(
                    fn=run_research,
                    inputs=question_input,
                    outputs=[output, status_output],
                )

            # ── Tab 2: Quick arXiv Search ──
            with gr.TabItem("🔍 Quick Search (No API Key)", id="search"):
                gr.Markdown("### Direct arXiv paper search — no Groq API key needed.")
                
                with gr.Row():
                    with gr.Column(scale=4):
                        search_input = gr.Textbox(
                            label="Search Query",
                            placeholder="e.g., transformer attention mechanisms",
                            lines=1,
                        )
                    with gr.Column(scale=1):
                        search_btn = gr.Button("🔍 Search", variant="primary", size="lg")
                
                search_output = gr.Markdown(label="Search Results", value="*Enter keywords and click Search...*")
                
                gr.Examples(
                    examples=[
                        ["LangGraph multi-agent systems"],
                        ["retrieval augmented generation 2025"],
                        ["vision language models"],
                        ["diffusion models image generation"],
                    ],
                    inputs=search_input,
                )
                
                search_btn.click(fn=quick_search, inputs=search_input, outputs=search_output)
                search_input.submit(fn=quick_search, inputs=search_input, outputs=search_output)

            # ── Tab 3: Settings ──
            with gr.TabItem("⚙️ Settings", id="settings"):
                gr.Markdown("""
### 🔑 API Key Configuration

This app requires a **free Groq API key** for the Deep Research agent tab.

**How to get your free Groq API key:**
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (no credit card required)
3. Navigate to API Keys → Create new key
4. Paste it below

**Free tier limits:**
- Llama-3.3-70B: ~30 req/min, 1,000 req/day
- Llama-3.1-8B (fallback): ~30 req/min, 14,400 req/day

*Note: The Quick Search tab works without any API key.*
                """)
                
                api_key_input = gr.Textbox(
                    label="Groq API Key",
                    type="password",
                    placeholder="gsk_...",
                    value=os.environ.get("GROQ_API_KEY", ""),
                )
                save_btn = gr.Button("💾 Save API Key", variant="secondary")
                save_status = gr.Textbox(label="Status", interactive=False)
                
                def save_api_key(key):
                    if key and key.startswith("gsk_"):
                        os.environ["GROQ_API_KEY"] = key
                        return "✅ API key saved successfully!"
                    elif key:
                        os.environ["GROQ_API_KEY"] = key
                        return "⚠️ Key saved, but it doesn't start with 'gsk_'. Make sure it's correct."
                    else:
                        return "❌ No key provided."
                
                save_btn.click(fn=save_api_key, inputs=api_key_input, outputs=save_status)

            # ── Tab 4: Architecture ──
            with gr.TabItem("📐 Architecture", id="arch"):
                gr.Markdown("""
## 🏗️ System Architecture

### Agent Graph (LangGraph)

```
                    ┌─────────────────────────────────────────────┐
                    │                                             │
                    ▼                                             │
┌──────┐    ┌──────────┐    ┌───────┐    ┌──────────┐    ┌─────────────┐
│START │───▶│ RETRIEVE │───▶│ GRADE │───▶│  RERANK  │───▶│ SYNTHESIZE  │───▶ END
└──────┘    └──────────┘    └───┬───┘    └──────────┘    └─────────────┘
                                │
                                │ (if <2 relevant papers & retry<1)
                                ▼
                          ┌──────────┐
                          │ REWRITE  │
                          └──────────┘
                                │
                                └──── (back to RETRIEVE) ────┘
```

### Components

| Component | Technology | Role |
|-----------|-----------|------|
| **Orchestration** | LangGraph | Multi-node stateful agent graph |
| **Primary LLM** | Groq Llama-3.3-70B-Versatile | Grading, reranking, synthesis |
| **Fallback LLM** | Groq Llama-3.1-8B-Instant | Rate limit resilience |
| **Retrieval** | arXiv API | Real-time scientific paper search |
| **Pattern** | Corrective RAG (CRAG) | Self-correcting retrieval with query rewriting |
| **UI** | Gradio | Interactive web interface |

### Node Details

1. **RETRIEVE**: Queries arXiv API with the user's question (or refined query). Returns up to 8 papers with metadata.

2. **GRADE**: LLM evaluates each paper's relevance to the original question. Uses structured JSON output for reliable parsing.

3. **REWRITE** (conditional): If fewer than 2 papers pass grading, the LLM reformulates the query with better academic keywords. Limited to 1 retry to prevent loops.

4. **RERANK**: LLM scores and reorders the relevant papers by how well they address the specific question. Selects top 6.

5. **SYNTHESIZE**: LLM generates a comprehensive research briefing with direct answers, key findings, methodological insights, and reading recommendations.

### Design Decisions

- **Free-tier optimized**: Uses Groq's free tier with automatic fallback to the 8B model when rate-limited
- **Corrective RAG**: Handles vague queries by automatically refining them for better retrieval
- **No vector DB needed**: Uses arXiv's native search API (BM25-based) — no embedding overhead
- **Streaming status**: Real-time agent status updates show which node is currently active
                """)
        
        gr.Markdown("""
---
<center>
Built with ❤️ using LangGraph, Groq, arXiv API, and Gradio | 
<a href="https://github.com/langchain-ai/langgraph">LangGraph</a> | 
<a href="https://groq.com">Groq</a> | 
<a href="https://arxiv.org">arXiv</a>
</center>
        """)

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
