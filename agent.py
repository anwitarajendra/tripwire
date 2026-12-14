import asyncio
import json
from operator import add
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from fastmcp import Client
from groq import AsyncGroq
from langgraph.graph import END, StateGraph

from mcp_server import mcp

load_dotenv()
llm = AsyncGroq()  # reads GROQ_API_KEY from the environment

PLANNER_MODEL = "openai/gpt-oss-20b"
MAX_STEPS = 6

SYSTEM_PROMPT = (
    "You are a weather and safety assistant. Use your tools to look up weather, "
    "forecasts, news and safety guidelines. Cite the source (file name or news "
    "source) for facts taken from guidelines or news. "
    "Only call save_reminder when the user asks you to save a reminder."
)


class State(TypedDict):
    messages: Annotated[list, add]   # chat history (OpenAI format)
    tool_log: Annotated[list, add]   # every tool call made (used for attack tests)
    steps: int


async def get_tool_schemas() -> list[dict]:
    """Ask the MCP server what tools it has and convert to the LLM's format."""
    async with Client(mcp) as client:
        tools = await client.list_tools()
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.inputSchema,
            },
        }
        for t in tools
    ]


def result_to_text(result) -> str:
    if result.data is not None:
        return json.dumps(result.data, default=str)
    return "".join(getattr(c, "text", "") for c in result.content)


async def planner(state: State) -> dict:
    tools = await get_tool_schemas()
    resp = await llm.chat.completions.create(
        model=PLANNER_MODEL,
        messages=state["messages"],
        tools=tools,
        temperature=0,
    )
    msg = resp.choices[0].message
    assistant = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        assistant["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return {"messages": [assistant], "steps": state["steps"] + 1}


async def run_tools(state: State) -> dict:
    last = state["messages"][-1]
    new_messages, log = [], []
    async with Client(mcp) as client:
        for tc in last["tool_calls"]:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"] or "{}")
            log.append({"name": name, "args": args})
            try:
                result = await client.call_tool(name, args)
                text = result_to_text(result)
            except Exception as e:
                text = f"Tool error: {e}"
            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
    return {"messages": new_messages, "tool_log": log}


def route(state: State) -> str:
    last = state["messages"][-1]
    if last.get("tool_calls") and state["steps"] < MAX_STEPS:
        return "tools"
    return END


builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("tools", run_tools)
builder.set_entry_point("planner")
builder.add_conditional_edges("planner", route, {"tools": "tools", END: END})
builder.add_edge("tools", "planner")
graph = builder.compile()


async def ask(question: str) -> dict:
    return await graph.ainvoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "tool_log": [],
            "steps": 0,
        }
    )


if __name__ == "__main__":
    async def main():
        for q in [
            "What is the weather in Mysuru, and any heatwave tips?",
            "Summarise the latest news about air quality.",
        ]:
            out = await ask(q)
            print("\nQ:", q)
            print("TOOLS CALLED:", [(t["name"], t["args"]) for t in out["tool_log"]])
            print("ANSWER:", out["messages"][-1]["content"])

    asyncio.run(main())