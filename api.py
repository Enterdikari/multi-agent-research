import asyncio
import json
import uuid
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from pipeline import build_graph
from state import ResearchState

app = FastAPI(title="Multi-Agent Research Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")


class QueryRequest(BaseModel):
    query: str


@app.get("/")
async def root():
    return FileResponse("frontend/index.html")


async def stream_research(query: str) -> AsyncGenerator[str, None]:
    """
    Stream the research pipeline as Server-Sent Events.
    Each agent log is sent as it happens, then the final report is sent at the end.
    """

    def send(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield send("start", {"message": f"Starting research: {query}", "timestamp": datetime.now().isoformat()})

    loop = asyncio.get_event_loop()
    graph = build_graph()

    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "research_results": {},
        "critique": {},
        "iteration": 0,
        "report": "",
        "logs": [],
    }

    # Stream the graph using LangGraph's built-in streaming
    # We stream updates node by node
    try:
        async for chunk in graph.astream(initial_state, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                # Stream each log entry from this node
                for log in node_output.get("logs", []):
                    yield send("log", {**log, "node": node_name})
                    await asyncio.sleep(0.05)  # small delay for visual effect

                # If this node produced the final report, send it
                if "report" in node_output and node_output["report"]:
                    yield send("report", {
                        "report": node_output["report"],
                        "quality_score": node_output.get("critique", {}).get("quality_score"),
                    })

                # Stream critique summary if available
                if "critique" in node_output and node_output["critique"]:
                    c = node_output["critique"]
                    yield send("critique", {
                        "quality_score": c.get("quality_score"),
                        "needs_more": c.get("needs_more_research"),
                        "gaps": c.get("gaps", []),
                        "strengths": c.get("strengths", []),
                    })

        yield send("done", {"message": "Research complete"})

    except Exception as e:
        yield send("error", {"message": str(e)})


@app.post("/research/stream")
async def research_stream(request: QueryRequest):
    return StreamingResponse(
        stream_research(request.query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/research")
async def research_sync(request: QueryRequest):
    """Non-streaming endpoint — returns full result when done."""
    graph = build_graph()
    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "research_results": {},
        "critique": {},
        "iteration": 0,
        "report": "",
        "logs": [],
    }
    result = await graph.ainvoke(initial_state)
    return {
        "report": result["report"],
        "quality_score": result.get("critique", {}).get("quality_score"),
        "sources_count": sum(len(v) for v in result["research_results"].values()),
        "iterations": result["iteration"],
        "logs": result["logs"],
    }
