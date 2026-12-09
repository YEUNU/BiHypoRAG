"""Prepare unified full-split pure-text corpora & queries for HotpotQA, 2WikiMultiHopQA, and MuSiQue."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests


DATASET_PARQUET_APIS = {
    "hotpotqa": "https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/validation",
    "2wikimultihopqa": "https://huggingface.co/api/datasets/framolfese/2WikiMultihopQA/parquet/default/validation",
    "musique": "https://huggingface.co/api/datasets/bdsaglam/musique/parquet/answerable/validation",
}


def _safe_filename(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")[:80] or "doc"
    digest = hashlib.md5(title.encode("utf-8")).hexdigest()[:8]
    return f"{slug}__{digest}.txt"


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    return list(val)


def _load_records(dataset: str, input_file: Optional[Path]) -> list[dict[str, Any]]:
    if input_file is not None:
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        if input_file.suffix.lower() == ".parquet":
            return pd.read_parquet(input_file).to_dict(orient="records")
        raw = input_file.read_text(encoding="utf-8")
        stripped = raw.lstrip()
        if stripped.startswith("["):
            data = json.loads(raw)
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON array for {dataset}")
            return data
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    api_url = DATASET_PARQUET_APIS[dataset]
    resp = requests.get(api_url, timeout=60)
    resp.raise_for_status()
    parquet_urls = resp.json()
    if not isinstance(parquet_urls, list) or not parquet_urls:
        raise ValueError(f"No parquet files returned from {api_url}")

    frames: list[pd.DataFrame] = []
    for url in parquet_urls:
        part = requests.get(url, timeout=180)
        part.raise_for_status()
        frames.append(pd.read_parquet(io.BytesIO(part.content)))
    df = pd.concat(frames, ignore_index=True)
    return df.to_dict(orient="records")


def _iter_context_pairs(raw_context: Any) -> list[tuple[str, list[str]]]:
    pairs: list[tuple[str, list[str]]] = []
    if isinstance(raw_context, dict):
        titles = _to_list(raw_context.get("title"))
        sent_lists = _to_list(raw_context.get("sentences"))
        for title, sentences in zip(titles, sent_lists, strict=False):
            t = str(title or "").strip()
            sents = [str(s).strip() for s in _to_list(sentences) if str(s).strip()]
            if t and sents:
                pairs.append((t, sents))
        return pairs

    for entry in _to_list(raw_context):
        pair = _to_list(entry)
        if len(pair) < 2:
            continue
        t = str(pair[0] or "").strip()
        sents = [str(s).strip() for s in _to_list(pair[1]) if str(s).strip()]
        if t and sents:
            pairs.append((t, sents))
    return pairs


def _iter_supporting_facts(raw_facts: Any) -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    if isinstance(raw_facts, dict):
        titles = _to_list(raw_facts.get("title"))
        sent_ids = _to_list(raw_facts.get("sent_id"))
        for title, sid in zip(titles, sent_ids, strict=False):
            t = str(title or "").strip()
            if t:
                items.append((t, int(sid)))
        return items

    for entry in _to_list(raw_facts):
        pair = _to_list(entry)
        if len(pair) < 2:
            continue
        t = str(pair[0] or "").strip()
        if t:
            items.append((t, int(pair[1])))
    return items


def normalize_hotpot_or_2wiki(records: list[dict[str, Any]], dataset: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    corpus: dict[str, str] = {}
    queries: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        context_map: dict[str, list[str]] = {}
        for title, sents in _iter_context_pairs(rec.get("context")):
            context_map[title] = sents
            corpus.setdefault(title, "\n".join(sents))

        supp_docs: list[str] = []
        supp_facts: list[str] = []
        for doc_title, sent_idx in _iter_supporting_facts(rec.get("supporting_facts")):
            if doc_title not in supp_docs:
                supp_docs.append(doc_title)
            sents = context_map.get(doc_title, [])
            if 0 <= sent_idx < len(sents):
                supp_facts.append(sents[sent_idx])

        queries.append({
            "id": str(rec.get("_id") or rec.get("id") or f"{dataset}_{idx}"),
            "dataset": dataset,
            "question_type": str(rec.get("type") or "multi_hop"),
            "query": str(rec["question"]).strip(),
            "ground_truth": str(rec["answer"]).strip(),
            "supporting_docs": supp_docs,
            "supporting_facts": supp_facts,
        })
    return corpus, queries


def normalize_musique(records: list[dict[str, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    corpus: dict[str, str] = {}
    queries: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        supp_docs: list[str] = []
        supp_facts: list[str] = []
        for para in _to_list(rec.get("paragraphs")):
            if not isinstance(para, dict):
                continue
            title = str(para.get("title") or "").strip()
            text = str(para.get("paragraph_text") or "").strip()
            if not title or not text:
                continue
            if title not in corpus:
                corpus[title] = text
            elif text not in corpus[title]:
                corpus[title] = f"{corpus[title]}\n{text}"
            if para.get("is_supporting"):
                if title not in supp_docs:
                    supp_docs.append(title)
                supp_facts.append(text)

        qid = str(rec.get("id") or f"musique_{idx}")
        qtype = qid.split("__", 1)[0] if "__" in qid else "multi_hop"
        aliases = [str(a).strip() for a in _to_list(rec.get("answer_aliases")) if str(a).strip()]
        row: dict[str, Any] = {
            "id": qid,
            "dataset": "musique",
            "question_type": qtype,
            "query": str(rec["question"]).strip(),
            "ground_truth": str(rec["answer"]).strip(),
            "supporting_docs": supp_docs,
            "supporting_facts": supp_facts,
        }
        if aliases:
            row["answer_aliases"] = aliases
        queries.append(row)
    return corpus, queries


def prepare_dataset(
    dataset: str,
    out_root: Path,
    input_file: Optional[Path] = None,
) -> tuple[Path, Path]:
    records = _load_records(dataset, input_file)
    if dataset == "musique":
        corpus, queries = normalize_musique(records)
    elif dataset in ("hotpotqa", "2wikimultihopqa"):
        corpus, queries = normalize_hotpot_or_2wiki(records, dataset)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    ds_dir = out_root / dataset
    corpus_dir = ds_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for title, body in corpus.items():
        (corpus_dir / _safe_filename(title)).write_text(f"Title: {title}\n{body}\n", encoding="utf-8")

    queries_path = ds_dir / "queries.json"
    queries_path.write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    return corpus_dir, queries_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare full MuSiQue / 2WikiMultiHopQA / HotpotQA benchmarks.")
    ap.add_argument("--dataset", choices=["hotpotqa", "2wikimultihopqa", "musique", "all"], required=True)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--input-file", default=None, help="Optional local raw JSON/JSONL/Parquet file path (single dataset only).")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    targets = ["hotpotqa", "2wikimultihopqa", "musique"] if args.dataset == "all" else [args.dataset]
    if args.input_file and len(targets) > 1:
        raise ValueError("--input-file can only be used with a single --dataset.")

    for ds in targets:
        cdir, qpath = prepare_dataset(
            dataset=ds,
            out_root=out_root,
            input_file=Path(args.input_file) if args.input_file else None,
        )
        print(f"[{ds}] corpus={cdir} queries={qpath}")


if __name__ == "__main__":
    main()
