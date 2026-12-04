"""Prepare a local parent search index using existing MiniLM chunk embeddings."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from parent_retrieval import BACKEND, OnnxTextModel, create_lexical_index
from retrieval import DATA_DIR, MODEL, chunk_documents, fingerprint


MODELS = {
    "bge": ("Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3",
            "onnx/model_quantized.onnx"),
    "reranker": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a",
                 "onnx/model_quint8_avx2.onnx"),
}


def prepare(target, vectors_dir):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Index path already exists: {target}")
    docs_path = DATA_DIR / "docs.parquet"
    source_sha256 = fingerprint(docs_path)
    table = pq.read_table(docs_path, columns=["doc_id", "title", "source_type", "content"])
    documents = table.to_pylist()
    with (vectors_dir / "chunk_meta.jsonl").open() as source:
        metadata = [json.loads(line) for line in source]
    chunk_parents = np.asarray([item["source_row"] for item in metadata], dtype=np.int32)
    embeddings = vectors_dir / "chunk_embeddings.npy"
    vectors = np.load(embeddings, mmap_mode="r")
    if vectors.dtype != np.float32 or vectors.shape != (len(metadata), 384) or not metadata:
        raise ValueError("Expected aligned float32 MiniLM vectors and metadata from this corpus.")
    tokenizer = Tokenizer.from_file(str(vectors_dir / "onnx" / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    expected_chunks = chunk_documents(table.to_pandas(), tokenizer)
    keys = ("chunk_id", "doc_id", "source_row")
    with (vectors_dir / "chunks.jsonl").open() as chunks:
        for line, item, expected in zip(chunks, metadata, expected_chunks, strict=True):
            exported = json.loads(line)
            if (any(exported[key] != expected[key] or item[key] != expected[key] for key in keys)
                    or exported["text"] != expected["text"]):
                raise ValueError(f"Saved chunk differs from the corpus: {expected['chunk_id']}")
    with TemporaryDirectory(prefix=".prepare-parent-", dir=target.parent) as temporary:
        path = Path(temporary) / "index"
        path.mkdir()
        shutil.copyfile(embeddings, path / embeddings.name)
        np.save(path / "chunk_parents.npy", chunk_parents)
        (path / "minilm").mkdir()
        for name in ("tokenizer.json", "model.onnx"):
            shutil.copyfile(vectors_dir / "onnx" / name, path / "minilm" / name)
        for name, (repo, revision, model) in MODELS.items():
            (path / name).mkdir()
            for filename in ("tokenizer.json", model):
                source = hf_hub_download(repo, filename, revision=revision)
                shutil.copyfile(source, path / name / ("model.onnx" if filename == model else filename))
        create_lexical_index(path / "lexical.sqlite", documents)
        bge = OnnxTextModel(path / "bge", 144, pool="cls")
        batches = [
            bge.encode([f"{doc['title'] or ''}\n{(doc['content'] or '')[:1600]}" for doc in
                        documents[start:start + 32]])
            for start in range(0, len(documents), 32)
        ]
        np.save(path / "parent_embeddings.npy", np.vstack(batches))
        manifest = {
            "backend": BACKEND, "source_sha256": source_sha256,
            "document_count": len(documents), "chunk_count": len(metadata),
            "embedding_model": MODEL, "parent_embedding_model": MODELS["bge"][0],
            "reranker_model": MODELS["reranker"][0], "full_corpus": True,
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if fingerprint(docs_path) != source_sha256:
            raise ValueError("Documents changed while preparing the index. Retry with a matching export.")
        path.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=DATA_DIR / "parent-index")
    arguments = parser.parse_args()
    prepare(arguments.index_dir, arguments.vectors_dir)
