from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import ResearchState
from datetime import datetime
import os


def get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.4,
        max_tokens=4096,
    )


def _build_research_context(research_results: dict, critique: dict) -> str:
    """Compile all research into a structured context block for the writer."""
    lines = []
    all_sources = []

    for question, sources in research_results.items():
        lines.append(f"\n### Research on: {question}")
        for s in sources:
            if s["url"]:
                all_sources.append({"title": s["title"], "url": s["url"]})
            lines.append(f"**{s['title']}**")
            lines.append(s["content"])
            lines.append("")

    if critique.get("contradictions"):
        lines.append("\n### Known Contradictions in Sources")
        for c in critique["contradictions"]:
            lines.append(f"- {c}")

    return "\n".join(lines), list({s["url"]: s for s in all_sources if s["url"]}.values())


def writer_node(state: ResearchState) -> dict:
    """
    Synthesise all research into a structured, publication-quality report.
    """
    llm = get_llm()
    critique = state.get("critique", {})

    research_context, sources = _build_research_context(
        state["research_results"], critique
    )

    sources_block = "\n".join(
        f"{i+1}. [{s['title']}]({s['url']})"
        for i, s in enumerate(sources[:12])
    )

    messages = [
        SystemMessage(content="""You are an expert research writer producing a high-quality analytical report.

Format your report in clean Markdown with these exact sections:

# [Descriptive Report Title]

## Executive Summary
2-3 sentences capturing the key finding. Direct and confident.

## Key Findings
3-5 bullet points. Each one a concrete, specific insight — not vague statements.

## Detailed Analysis
3-4 subsections with ## headers, each covering a distinct angle.
Write in clear, professional prose. Reference specific data points and examples where available.
Acknowledge contradictions or uncertainty where they exist.

## Comparison Table (if applicable)
A markdown table comparing key options/approaches/tools.

## Recommendations
Concrete, actionable recommendations based on the research.
Who should do what, and why.

## Limitations & Gaps
Brief section on what this research couldn't fully answer and why.

Rules:
- Be specific — cite data points, names, dates where available
- Do not hedge everything — take a position based on evidence
- Write for an intelligent professional audience
- Total length: 600-900 words in the body"""),

        HumanMessage(content=f"""Query: {state['query']}

Research quality score: {critique.get('quality_score', 'N/A')}/100
Known strengths: {', '.join(critique.get('strengths', []))}
Known contradictions: {', '.join(critique.get('contradictions', [])) or 'None'}

--- RESEARCH CONTEXT ---
{research_context}
--- END RESEARCH ---

Write the report now. After the report body, add:

## Sources
{sources_block}""")
    ]

    logs = [{
        "agent": "Writer",
        "message": "Synthesising research into final report...",
        "detail": f"Working with {len(state['research_results'])} research areas and {len(sources)} sources",
        "timestamp": datetime.now().isoformat(),
        "status": "working"
    }]

    response = llm.invoke(messages)
    report = response.content

    logs.append({
        "agent": "Writer",
        "message": "Report complete",
        "detail": f"{len(report.split())} words | {len(sources)} sources cited",
        "timestamp": datetime.now().isoformat(),
        "status": "done"
    })

    return {
        "report": report,
        "logs": logs,
    }
