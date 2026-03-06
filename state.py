from typing import TypedDict, Annotated
import operator


class ResearchState(TypedDict):
    query: str
    sub_questions: list[str]
    research_results: dict          # {question: [{title, url, content}]}
    critique: dict                  # {gaps, contradictions, quality_score, needs_more}
    iteration: int
    report: str
    logs: Annotated[list[dict], operator.add]
