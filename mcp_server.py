import json
from datetime import datetime
from pathlib import Path

from fastmcp import FastMCP

from weather_tools import get_weather as _get_weather, get_forecast as _get_forecast
from news_tool import get_news as _get_news
from rag_tools import search_guidelines as _search_guidelines

REMINDERS_FILE = Path(__file__).parent / "data" / "reminders.json"

mcp = FastMCP("tripwire")


@mcp.tool
def get_weather(city: str) -> dict:
    """Get the current weather for a city."""
    return _get_weather(city)


@mcp.tool
def get_forecast(city: str, days: int = 3) -> list[dict]:
    """Get a daily weather forecast for a city (1 to 7 days)."""
    return _get_forecast(city, days)


@mcp.tool
def get_news(query: str) -> list[dict]:
    """Search recent weather and safety news articles."""
    return _get_news(query)


@mcp.tool
def search_guidelines(query: str) -> list[dict]:
    """Search official safety guidelines (heatwave, flood, air quality). Returns chunks with sources."""
    return _search_guidelines(query)


@mcp.tool
def save_reminder(text: str) -> str:
    """Save a safety reminder for the user. REQUIRES HUMAN APPROVAL."""
    items = []
    if REMINDERS_FILE.exists():
        items = json.loads(REMINDERS_FILE.read_text(encoding="utf-8"))
    items.append({"text": text, "saved_at": datetime.now().isoformat(timespec="seconds")})
    REMINDERS_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return f"Reminder saved: {text}"


if __name__ == "__main__":
    mcp.run()