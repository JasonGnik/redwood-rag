"""Test the retrieval tool. Answer generation and agent decisions come later."""

import argparse
from pathlib import Path

from supabase_store import make_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Omit to enter questions interactively")
    parser.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    parser.add_argument("--vector-weight", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=Path)
    args = parser.parse_args()
    retriever = make_retriever(args.index_dir)
    print(f"Loaded {retriever.manifest['document_count']} documents; retrieval only.")
    try:
        while True:
            question = args.question or input("\nQuestion (or 'quit'): ").strip()
            if question.lower() in {"quit", "exit"}:
                break
            if not question:
                continue
            for rank, result in enumerate(retriever.search(
                question, args.mode, args.top_k, args.vector_weight
            ), 1):
                print(f"\n{rank}. {result['title']}\n{result['chunk_id']} | score={result['score']:.5f}")
                print(result["text"])
            if args.question:
                break
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        retriever.tracer.flush()


if __name__ == "__main__":
    main()
