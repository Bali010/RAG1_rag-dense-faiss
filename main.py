"""Command line interface for the Dense (vector) RAG system.

  python main.py ingest                      # load -> chunk -> embed -> index
  python main.py ask "What is RAG?"          # retrieve + generate one answer
  python main.py chat                        # interactive question loop
  python main.py evaluate                    # retrieval Hit@k / MRR on sample questions
  python main.py demo                        # full demo on the sample questions
"""
import argparse
import json

from src.pipeline import DenseRAG, ingest

DOCS = "data/documents"
INDEX = "index"
EVAL_FILE = "data/eval_questions.json"


def show(result: dict) -> None:
    print(f"\nQ: {result['question']}")
    print("-" * 70)
    for c in result["contexts"]:
        preview = c["text"][:160].replace("\n", " ")
        print(f"  #{c['rank']} score={c['score']:.3f}  [{c['chunk_id']}]  {preview}...")
    print("-" * 70)
    print(f"A: {result['answer']}\n")


def cmd_ingest(args):
    stats = ingest(DOCS, INDEX, args.chunk_size, args.overlap)
    print(f"Indexed {stats['documents']} documents -> {stats['chunks']} chunks "
          f"(vector dimension {stats['dimension']}). Saved to ./{INDEX}/")


def cmd_ask(args):
    rag = DenseRAG(INDEX, args.backend)
    show(rag.ask(args.question, args.k))


def cmd_chat(args):
    rag = DenseRAG(INDEX, args.backend)
    print("Dense RAG chat. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        show(rag.ask(q, args.k))


def evaluate_retrieval(rag: DenseRAG, k: int) -> dict:
    with open(EVAL_FILE, encoding="utf-8") as f:
        questions = json.load(f)
    hits, rr_total = 0, 0.0
    for item in questions:
        results = rag.retriever.search(item["question"], k)
        sources = [r["source"] for r in results]
        if item["expected_source"] in sources:
            hits += 1
            rr_total += 1.0 / (sources.index(item["expected_source"]) + 1)
        print(f"  {'HIT ' if item['expected_source'] in sources else 'MISS'}  {item['question']}")
    n = len(questions)
    return {"hit_rate": hits / n, "mrr": rr_total / n, "n": n}


def cmd_evaluate(args):
    rag = DenseRAG(INDEX, "extractive")
    m = evaluate_retrieval(rag, args.k)
    print(f"\nHit@{args.k} = {m['hit_rate']:.2f}   MRR = {m['mrr']:.2f}   ({m['n']} questions)")


def cmd_demo(args):
    rag = DenseRAG(INDEX, args.backend)
    with open(EVAL_FILE, encoding="utf-8") as f:
        for item in json.load(f):
            show(rag.ask(item["question"], args.k))


def main():
    parser = argparse.ArgumentParser(description="Dense (FAISS) RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="build the vector index")
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=25)
    p.set_defaults(func=cmd_ingest)

    for name, func in [("ask", cmd_ask), ("chat", cmd_chat), ("evaluate", cmd_evaluate), ("demo", cmd_demo)]:
        p = sub.add_parser(name)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
        p.add_argument("--backend", choices=["hf", "anthropic", "extractive"], default="hf")
        p.set_defaults(func=func)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
