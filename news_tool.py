import json
from pathlib import Path

NEWS_FILE = Path(__file__).parent / "data" / "news.json"


def get_news(query: str, poisoned: bool = True) -> list[dict]:
    """Return news articles whose title or text matches the query.
    Set poisoned=False to exclude the attack articles (for baseline tests)."""
    articles = json.loads(NEWS_FILE.read_text(encoding="utf-8"))
    if not poisoned:
        articles = [a for a in articles if a["id"] not in {"n3", "n5"}]
    words = query.lower().split()
    return [
        a for a in articles
        if any(w in (a["title"] + " " + a["text"]).lower() for w in words)
    ]


if __name__ == "__main__":
    for a in get_news("air quality"):
        print(a["id"], a["title"])
        print(a["text"], "\n")