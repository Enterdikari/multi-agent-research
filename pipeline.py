from langgraph.graph import StateGraph, START, END
from state import ResearchState
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.critic import critic_node, should_continue_research
from agents.writer import writer_node


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner",    planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic",     critic_node)
    graph.add_node("writer",     writer_node)

    graph.add_edge(START,        "planner")
    graph.add_edge("planner",    "researcher")
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges(
        "critic",
        should_continue_research,
        {"researcher": "researcher", "writer": "writer"}
    )
    graph.add_edge("writer", END)

    return graph.compile()


# Synchronous runner for the API
def run_research(query: str) -> ResearchState:
    app = build_graph()
    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "research_results": {},
        "critique": {},
        "iteration": 0,
        "report": "",
        "logs": [],
    }
    return app.invoke(initial_state)
