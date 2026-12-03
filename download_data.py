from pathlib import Path

from datasets import load_dataset


DATASET_ID = "onyx-dot-app/EnterpriseRAG-Bench"
ALLOWED_SOURCES = {"jira", "confluence"}
DATA_DIR = Path(__file__).resolve().parent / "data"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_dataset(DATASET_ID, "documents", split="test")
    docs = docs.filter(lambda doc: doc["source_type"] in ALLOWED_SOURCES)
    docs.to_pandas().to_parquet(DATA_DIR / "docs.parquet", index=False)

    questions = load_dataset(DATASET_ID, "questions", split="test")
    questions = questions.filter(
        lambda question: bool(question["source_types"])
        and set(question["source_types"]).issubset(ALLOWED_SOURCES)
    )
    questions.to_pandas().to_json(
        DATA_DIR / "eval_questions.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )


if __name__ == "__main__":
    main()
