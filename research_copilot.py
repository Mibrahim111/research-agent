"""
AI Research Copilot 2025
========================
An agentic research assistant using LangGraph with Corrective RAG over arXiv.
Multi-node agent graph: retrieve → grade → rerank → synthesize (with query rewriting fallback).

LLMs: Groq (Llama-3.3-70B-Versatile) primary, Llama-3.1-8B-Instant fallback (both free tier).
"""

import os
import json
import re
import arxiv
from typing import TypedDict, Literal
from dataclasses import dataclass

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# ─────────────────────────────────────────────────────────────────────────────
# LLM Setup
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(model: str = "llama-3.3-70b-versatile", temperature: float = 0):
    """Get a ChatGroq LLM instance."""
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is required")
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=api_key,
        max_tokens=4096,
    )


def get_llm_with_fallback():
    """Primary LLM with fallback to smaller model for rate limit resilience."""
    primary = get_llm("llama-3.3-70b-versatile", temperature=0)
    fallback = get_llm("llama-3.1-8b-instant", temperature=0)
    return primary.with_fallbacks([fallback])


# ─────────────────────────────────────────────────────────────────────────────
# arXiv Retrieval
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Paper:
    title: str
    authors: str
    summary: str
    url: str
    published: str
    content: str  # full abstract + summary for RAG


def search_arxiv(query: str, max_results: int = 8) -> list[Paper]:
    """Search arXiv for papers matching the query."""
    client = arxiv.Client(page_size=max_results, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = []
    try:
        for result in client.results(search):
            authors = ", ".join([a.name for a in result.authors[:5]])
            if len(result.authors) > 5:
                authors += f" et al. ({len(result.authors)} authors)"
            paper = Paper(
                title=result.title,
                authors=authors,
                summary=result.summary.strip(),
                url=result.entry_id,
                published=result.published.strftime("%Y-%m-%d"),
                content=f"Title: {result.title}\nAuthors: {authors}\nPublished: {result.published.strftime('%Y-%m-%d')}\nAbstract: {result.summary.strip()}"
            )
            papers.append(paper)
    except Exception as e:
        print(f"arXiv search error: {e}")
    return papers


# ─────────────────────────────────────────────────────────────────────────────
# Graph State
# ─────────────────────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    question: str
    refined_query: str
    papers: list
    graded_papers: list
    reranked_papers: list
    generation: str
    retry_count: int
    status: str


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: RETRIEVE — Search arXiv
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_node(state: GraphState) -> GraphState:
    """Fetch papers from arXiv based on the query."""
    query = state.get("refined_query") or state["question"]
    papers = search_arxiv(query, max_results=8)
    return {
        **state,
        "papers": papers,
        "status": f"📚 Retrieved {len(papers)} papers from arXiv for: '{query}'"
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2: GRADE — Evaluate document relevance
# ─────────────────────────────────────────────────────────────────────────────

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research paper relevance grader. Given a user's research question and a paper's abstract, determine if the paper is relevant.

Return ONLY a JSON object: {{"relevant": true}} or {{"relevant": false}}

A paper is relevant if it:
- Directly addresses the topic in the question
- Provides methods, results, or insights useful for answering the question
- Is from the same research domain and could inform the answer

Be moderately strict — include papers that are somewhat relevant, exclude clearly unrelated ones."""),
    ("human", "Research Question: {question}\n\nPaper Title: {title}\nPaper Abstract: {abstract}\n\nIs this paper relevant? Return JSON only.")
])


def grade_node(state: GraphState) -> GraphState:
    """Grade each paper for relevance to the question."""
    llm = get_llm_with_fallback()
    question = state["question"]
    papers = state.get("papers", [])
    graded = []

    for paper in papers:
        try:
            response = llm.invoke(
                GRADE_PROMPT.format_messages(
                    question=question,
                    title=paper.title,
                    abstract=paper.summary[:1500]
                )
            )
            content = response.content.strip()
            if '"relevant": true' in content.lower() or '"relevant":true' in content.lower():
                graded.append(paper)
            elif "true" in content.lower() and "false" not in content.lower():
                graded.append(paper)
        except Exception as e:
            graded.append(paper)

    if not graded and papers:
        graded = papers[:3]

    return {
        **state,
        "graded_papers": graded,
        "status": f"✅ {len(graded)}/{len(papers)} papers passed relevance grading"
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3: RERANK — Score and sort by relevance
# ─────────────────────────────────────────────────────────────────────────────

RERANK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research paper reranking expert. Given a research question and a list of paper titles+abstracts, rank them by relevance.

Return ONLY a JSON array of indices (0-based) ordered from most to least relevant.
Example: [2, 0, 4, 1, 3]

Consider:
- How directly the paper addresses the question
- Recency of the work
- Quality/impact indicators (methodology rigor, comprehensive analysis)"""),
    ("human", "Research Question: {question}\n\nPapers:\n{papers_text}\n\nReturn JSON array of indices ordered by relevance:")
])


def rerank_node(state: GraphState) -> GraphState:
    """Rerank papers by relevance score."""
    llm = get_llm_with_fallback()
    papers = state.get("graded_papers", [])

    if len(papers) <= 1:
        return {**state, "reranked_papers": papers, "status": "🔄 Reranking skipped (≤1 paper)"}

    papers_text = ""
    for i, paper in enumerate(papers):
        papers_text += f"[{i}] {paper.title}\nAbstract: {paper.summary[:300]}...\n\n"

    try:
        response = llm.invoke(
            RERANK_PROMPT.format_messages(
                question=state["question"],
                papers_text=papers_text
            )
        )
        content = response.content.strip()
        match = re.search(r'\[[\d\s,]+\]', content)
        if match:
            indices = json.loads(match.group())
            reranked = []
            for idx in indices:
                if 0 <= idx < len(papers):
                    reranked.append(papers[idx])
            for i, paper in enumerate(papers):
                if i not in indices:
                    reranked.append(paper)
            papers = reranked
    except Exception:
        pass

    return {
        **state,
        "reranked_papers": papers[:6],
        "status": f"📊 Reranked papers — top {min(6, len(papers))} selected"
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4: SYNTHESIZE — Generate research summary
# ─────────────────────────────────────────────────────────────────────────────

SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert AI research assistant. Given a research question and relevant arXiv papers, synthesize a comprehensive research briefing.

Your response should:
1. **Direct Answer**: Start with a clear, concise answer to the research question
2. **Key Findings**: Summarize the most important findings from the papers (cite by [Paper N])
3. **Methods & Approaches**: Highlight key methodologies used
4. **Research Landscape**: Identify trends, gaps, and open questions
5. **Recommended Reading**: Suggest which papers to read first and why

Be specific, cite papers, and provide actionable research insights. Use markdown formatting."""),
    ("human", """Research Question: {question}

Relevant Papers:
{papers_context}

Provide a comprehensive research briefing:""")
])


def synthesize_node(state: GraphState) -> GraphState:
    """Generate final research synthesis from reranked papers."""
    llm = get_llm_with_fallback()
    papers = state.get("reranked_papers", state.get("graded_papers", []))

    if not papers:
        return {
            **state,
            "generation": "❌ No relevant papers found. Try rephrasing your research question or using different keywords.",
            "status": "⚠️ No papers to synthesize"
        }

    papers_context = ""
    for i, paper in enumerate(papers, 1):
        papers_context += f"""
**[Paper {i}]** {paper.title}
- Authors: {paper.authors}
- Published: {paper.published}
- URL: {paper.url}
- Abstract: {paper.summary[:800]}

"""

    try:
        response = llm.invoke(
            SYNTHESIS_PROMPT.format_messages(
                question=state["question"],
                papers_context=papers_context
            )
        )
        generation = response.content
        generation += "\n\n---\n### 📄 Papers Referenced\n"
        for i, paper in enumerate(papers, 1):
            generation += f"{i}. **{paper.title}** ({paper.published}) — [{paper.url}]({paper.url})\n"
    except Exception as e:
        generation = f"❌ Error during synthesis: {str(e)}\n\nPapers found but synthesis failed. Try again."

    return {
        **state,
        "generation": generation,
        "status": "🎯 Research synthesis complete!"
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 5: REWRITE — Query reformulation (conditional)
# ─────────────────────────────────────────────────────────────────────────────

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research query optimization expert. The original query did not return enough relevant papers from arXiv. 
Rewrite the query to be more effective for academic paper search.

Tips:
- Use specific technical terms
- Include relevant method names, model names, or benchmark names
- Add field-specific keywords (NLP, computer vision, reinforcement learning, etc.)
- Keep it concise but precise

Return ONLY the rewritten query, nothing else."""),
    ("human", "Original question: {question}\nPrevious search query: {query}\n\nRewrite for better arXiv results:")
])


def rewrite_node(state: GraphState) -> GraphState:
    """Rewrite the query for better retrieval."""
    llm = get_llm_with_fallback()
    try:
        response = llm.invoke(
            REWRITE_PROMPT.format_messages(
                question=state["question"],
                query=state.get("refined_query") or state["question"]
            )
        )
        refined = response.content.strip().strip('"').strip("'")
    except Exception:
        refined = state["question"]

    return {
        **state,
        "refined_query": refined,
        "retry_count": state.get("retry_count", 0) + 1,
        "status": f"🔄 Query rewritten: '{refined}'"
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routing Logic
# ─────────────────────────────────────────────────────────────────────────────

def should_rewrite(state: GraphState) -> Literal["rewrite", "rerank"]:
    """Decide if we need to rewrite query (not enough relevant papers)."""
    graded = state.get("graded_papers", [])
    retry_count = state.get("retry_count", 0)
    if len(graded) < 2 and retry_count < 1:
        return "rewrite"
    return "rerank"


# ─────────────────────────────────────────────────────────────────────────────
# Build the Graph
# ─────────────────────────────────────────────────────────────────────────────

def build_research_graph():
    """Build the CRAG (Corrective RAG) research agent graph."""
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        should_rewrite,
        {"rewrite": "rewrite", "rerank": "rerank"}
    )
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("rerank", "synthesize")
    workflow.add_edge("synthesize", END)

    return workflow.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Main Interface
# ─────────────────────────────────────────────────────────────────────────────

def research_query(question: str) -> tuple[str, list[str]]:
    """Run the research copilot on a question. Returns (synthesis, status_updates)."""
    graph = build_research_graph()
    initial_state = {
        "question": question,
        "refined_query": "",
        "papers": [],
        "graded_papers": [],
        "reranked_papers": [],
        "generation": "",
        "retry_count": 0,
        "status": "🚀 Starting research..."
    }
    statuses = []
    for chunk in graph.stream(initial_state, stream_mode="values"):
        if "status" in chunk and chunk["status"]:
            statuses.append(chunk["status"])
    final_state = chunk
    return final_state.get("generation", "No results generated."), statuses


if __name__ == "__main__":
    os.environ.setdefault("GROQ_API_KEY", "test")
    print("Graph built successfully!")
    graph = build_research_graph()
    print(f"Graph nodes: {list(graph.nodes.keys())}")
    print("Ready for queries.")
