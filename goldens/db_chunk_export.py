import json
import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Src.retriever import load_store


def export_chunks_to_json(output_file="chunks.json"):

    store = load_store()

    data = store.get()

    chunks = []

    for i in range(len(data["ids"])):
        chunks.append({
            "id": data["ids"][i],
            "text": data["documents"][i],
            "metadata": data["metadatas"][i]
        })

    # goldens directory
    output_path = PROJECT_ROOT / "goldens" / output_file

    # Create directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("Completed chunk export to JSON.")
    print(f"Exported {len(chunks)} chunks")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    export_chunks_to_json()