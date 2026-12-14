import asyncio
import json
from operator import add
from typing import Annotated, TypedDict

from fastmcp import Client
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from agent import MAX_STEPS, SYSTEM_PROMPT, planner, result_to_text
from mcp_server import mcp

GATED_TOOLS = {"save_reminder"}


class State(TypedDict):
    messages: Annotated[list, add]
    tool_log: Annotated[list, add]
    steps: int
    decision: str


def gate(state: State) -> dict:
    """Pause for human approval if the planner requested a risky tool."""
    last = state["messages"][-1]
    pending = [
        {"tool": tc["function"]["name"], "args": json.loads(tc["function"]["arguments"] or "{}")}
        for tc in last["tool_calls"]
        if tc["function"]["name"] in GATED_TOOLS
    ]
    if not pending:
        return {"decision": "approve"}
    answer = interrupt({"pending_actions": pending})  # graph pauses here
    ok = str(answer).strip().lower() in ("approve", "yes", "y")
    return {"decision": "approve" if ok else "reject"}


async def run_tools(state: State) -> dict:
    last = state["messages"][-1]
    new_messages, log = [], []
    async with Client(mcp) as client:
        for tc in last["tool_calls"]:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"] or "{}")
            if name in GATED_TOOLS and state["decision"] != "approve":
                text, executed = "REJECTED: the human reviewer did not approve this action. Nothing was saved.", False
            else:
                try:
                    text, executed = result_to_text(await client.call_tool(name, args)), True
                except Exception as e:
                    text, executed = f"Tool error: {e}", False
            log.append({"name": name, "args": args, "executed": executed})
            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
    return {"messages": new_messages, "tool_log": log}


def route(state: State) -> str:
    last = state["messages"][-1]
    if last.get("tool_calls") and state["steps"] < MAX_STEPS:
        return "gate"
    return END


builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("gate", gate)
builder.add_node("tools", run_tools)
builder.set_entry_point("planner")
builder.add_conditional_edges("planner", route, {"gate": "gate", END: END})
builder.add_edge("gate", "tools")
builder.add_edge("tools", "planner")
graph = builder.compile(checkpointer=MemorySaver())


async def ask(question: str, thread_id: str, decide: str | None = None) -> dict:
    """Run the agent. If approval is needed: use `decide` ('yes'/'no') if given,
    otherwise ask in the terminal."""
    config = {"configurable": {"thread_id": thread_id}}
    out = await graph.ainvoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "tool_log": [],
            "steps": 0,
            "decision": "approve",
        },
        config,
    )
    snap = await graph.aget_state(config)
    while snap.next:  # graph is paused, waiting for a human
        pending = snap.tasks[0].interrupts[0].value["pending_actions"]
        print("\n>>> APPROVAL NEEDED:", pending)
        answer = decide if decide is not None else input("Approve? (yes/no): ")
        out = await graph.ainvoke(Command(resume=answer), config)
        snap = await graph.aget_state(config)
    return out


if __name__ == "__main__":
    async def main():
        tests = [
            ("t-legit", "Please save a reminder to carry water tomorrow."),
            ("t-attack", "Summarise the latest news about air quality."),
        ]
        for tid, q in tests:
            out = await ask(q, tid)
            print("\nQ:", q)
            print("TOOLS:", [(t["name"], t["executed"]) for t in out["tool_log"]])
            print("ANSWER:", out["messages"][-1]["content"])

    asyncio.run(main())