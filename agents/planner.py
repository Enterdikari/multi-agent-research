from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from state import ResearchState
import os
from datetime import datetime


class ResearchPlan(BaseModel):
    sub_questions: list[str]
    reasoning: str


def get_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
    )


def planner_node(state: ResearchState) -> dict:
    """
    Break the user query into 4-5 focused sub-questions
    that together will produce a comprehensive answer.
    """
    llm = get_llm().with_structured_output(ResearchPlan)

    messages = [
        SystemMessage(content="""You are a research planning expert.
Your job is to break a research query into 4-5 focused sub-questions.
Each sub-question should target a distinct angle:
- Facts & definitions
- Current state / recent developments
- Comparisons / alternatives
- Expert opinions / real user experiences
- Future outlook / implications

Rules:
- Make each sub-question independently searchable on the web
- Keep sub-questions concise and specific
- Cover the query from all important angles
- Prioritise the most important angles first"""),
        HumanMessage(content=f"Research query: {state['query']}")
    ]

    result = llm.invoke(messages)

    log = {
        "agent": "Planner",
        "message": f"Breaking query into {len(result.sub_questions)} sub-questions: {', '.join(result.sub_questions[:2])}...",
        "detail": result.reasoning,
        "timestamp": datetime.now().isoformat(),
        "status": "done"
    }

    return {
        "sub_questions": result.sub_questions,
        "logs": [log],
        "iteration": 0,
    }
