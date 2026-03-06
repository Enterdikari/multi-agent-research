import asyncio
import os
from datetime import datetime
from tavily import AsyncTavilyClient
from state import ResearchState


async def _search_one(client: AsyncTavilyClient, question: str) -> tuple[str, list[dict]]:
    """Run Tavily search for one sub-question and return clean results."""
    response = await client.search(
        query=question,
        search_depth="advanced",
        max_results=4,
        include_answer=True,
        include_raw_content=False,
    )

    sources = []
    for r in response.get("results", []):
        sources.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", "")[:1500],  # cap per source
            "score": round(r.get("score", 0), 3),
        })

    # Prepend Tavily's synthesised answer if available
    if response.get("answer"):
        sources.insert(0, {
            "title": "Synthesised Answer",
            "url": "",
            "content": response["answer"],
            "score": 1.0,
        })

    return question, sources


async def _run_parallel_research(questions: list[str]) -> dict:
    """Search all sub-questions in parallel."""
    client = AsyncTavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    tasks = [_search_one(client, q) for q in questions]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    research = {}
    for r in results:
        if isinstance(r, Exception):
            continue
        question, sources = r
        research[question] = sources

    return research


def researcher_node(state: ResearchState) -> dict:
    """
    Run all sub-questions as parallel web searches.
    Merges new results into any existing research_results (for re-research iterations).
    """
    questions = state["sub_questions"]
    iteration = state.get("iteration", 0)

    logs = [{
        "agent": "Researcher",
        "message": f"Searching {len(questions)} questions in parallel...",
        "detail": "\n".join(f"• {q}" for q in questions),
        "timestamp": datetime.now().isoformat(),
        "status": "working"
    }]

    results = asyncio.run(_run_parallel_research(questions))

    source_count = sum(len(v) for v in results.values())
    logs.append({
        "agent": "Researcher",
        "message": f"Found {source_count} sources across {len(results)} questions",
        "detail": "\n".join(f"• {q}: {len(v)} sources" for q, v in results.items()),
        "timestamp": datetime.now().isoformat(),
        "status": "done"
    })

    # Merge with existing results (for re-research iterations)
    existing = state.get("research_results", {})
    merged = {**existing, **results}

    return {
        "research_results": merged,
        "logs": logs,
        "iteration": iteration + 1,
    }
