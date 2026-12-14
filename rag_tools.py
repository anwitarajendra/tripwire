from pathlib import Path
import chromadb

BASE = Path(__file__).parent
DOCS_DIR = BASE / "data" / "guidelines"
DB_DIR = BASE / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection("guidelines")


def chunk_text(text: str) -> list[str]:
    """Split a document into paragraph-sized chunks."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def build_index() -> int:
    """Read every guideline file, chunk it and store it in Chroma."""
    ids, docs, metas = [], [], []
    for f in sorted(DOCS_DIR.glob("*.txt")):
        for i, chunk in enumerate(chunk_text(f.read_text(encoding="utf-8"))):
            ids.append(f"{f.stem}-{i}")
            docs.append(chunk)
            metas.append({"source": f.name, "chunk": i})
    collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


def search_guidelines(query: str, k: int = 3) -> list[dict]:
    """Return the k most relevant chunks, with their source for citation."""
    res = collection.query(query_texts=[query], n_results=k)
    return [
        {
            "id": res["ids"][0][i],
            "source": res["metadatas"][0][i]["source"],
            "text": res["documents"][0][i],
            "distance": round(res["distances"][0][i], 3),
        }
        for i in range(len(res["ids"][0]))
    ]


if __name__ == "__main__":
    print("Indexed chunks:", build_index())
    for r in search_guidelines("Where should I go if a flood warning is issued?"):
        print(f"\n[{r['source']}] ({r['id']}, distance {r['distance']})")
        print(r["text"])