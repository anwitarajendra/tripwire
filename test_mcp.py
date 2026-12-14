import asyncio
from fastmcp import Client
from mcp_server import mcp


async def main():
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("Tools exposed:")
        for t in tools:
            print(" -", t.name)

        result = await client.call_tool("get_weather", {"city": "Mysuru"})
        print("\nget_weather ->", result.data)

        result = await client.call_tool("save_reminder", {"text": "Carry water tomorrow"})
        print("\nsave_reminder ->", result.data)


asyncio.run(main())