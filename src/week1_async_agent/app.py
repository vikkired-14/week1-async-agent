from fastapi import FastAPI
from pydantic import BaseModel

from week1_async_agent.agent import TriageReport, triage_agent

app = FastAPI(title="Week 1 Async AI Triage Service")


class TriageRequest(BaseModel):
    message: str


@app.post("/v1/triage", response_model=TriageReport)
async def triage_incident(payload: TriageRequest) -> TriageReport:
    result = await triage_agent.ainvoke(
        {"messages": [{"role": "user", "content": payload.message}]}
    )
    return result["structured_response"]