from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from state import ResearchState
from datetime import datetime
import os
import json


class Critique(BaseModel):
    quality_score: int           # 0-100
    gaps: list[str]              # missing angles not yet researched
    contradictions: list[str]    # conflicting info found across sources
    strengths: list[str]         # what's well covered
    needs_more_research: bool    # whether to trigger another research round
    follow_up_questions: list[str]  # specific questions to fill gaps


def get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )


def _summarise_research(research_results: dict) -> str:
    """Build a compact summary of all research for the critic to evaluate."""
    lines = []
    for question, sources in research_results.items():
        lines.append(f"\n## Sub-question: {question}")
        for i, s in enumerate(sources[:3], 1):
            lines.append(f"  Source {i}: {s['title']}")
            lines.append(f"  Content: {s['content'][:400]}...")
    return "\n".join(lines)


def critic_node(state: ResearchState) -> dict:
    """
    Evaluate the quality of research gathered so far.
    Identify gaps and decide if another research round is needed.
    """
    llm = get_llm().with_structured_output(Critique)

    research_summary = _summarise_research(state["research_results"])

    messages = [
        SystemMessage(content="""You are a critical research analyst.
Evaluate the research gathered and identify:
1. Quality: How well does it answer the original query? (0-100 score)
2. Gaps: What important angles are missing or too shallow?
3. Contradictions: Where do sources disagree or give conflicting info?
4. Strengths: What is well covered?
5. Decision: Should we research more? Only recommend more research if score < 70 AND this is iteration 1.

Be strict — a score above 70 means we have enough to write a good report.
Only set needs_more_research=True if there are critical gaps that would make the report misleading."""),
        HumanMessage(content=f"""Original query: {state['query']}
Iteration: {state['iteration']}

Research gathered:
{research_summary}""")
    ]

    result = llm.invoke(messages)

    status = "needs more research" if result.needs_more_research else "sufficient"
    logs = [{
        "agent": "Critic",
        "message": f"Quality score: {result.quality_score}/100 — {status}",
        "detail": (
            f"Strengths: {', '.join(result.strengths[:2])}\n"
            f"Gaps: {', '.join(result.gaps[:2]) if result.gaps else 'None'}\n"
            f"Contradictions: {', '.join(result.contradictions[:2]) if result.contradictions else 'None'}"
        ),
        "timestamp": datetime.now().isoformat(),
        "status": "done"
    }]

    return {
        "critique": {
            "quality_score": result.quality_score,
            "gaps": result.gaps,
            "contradictions": result.contradictions,
            "strengths": result.strengths,
            "needs_more_research": result.needs_more_research,
            "follow_up_questions": result.follow_up_questions,
        },
        "sub_questions": result.follow_up_questions if result.needs_more_research else state["sub_questions"],
        "logs": logs,
    }


def should_continue_research(state: ResearchState) -> str:
    """Routing function: go back to research or proceed to writing."""
    critique = state.get("critique", {})
    iteration = state.get("iteration", 0)

    if critique.get("needs_more_research") and iteration < 2:
        return "researcher"
    return "writer"
