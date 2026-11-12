"""检索评测工具。

子命令：
  tokens    检查 chunk 是否超过向量模型的词元上限
  pool      合并多种检索方法的结果，生成待标注的候选池（不标明来自哪种方法）
  review-sheet  用候选池和预标结果生成复核表
  apply     把复核后的 CSV 转成 gold
  evaluate  用 gold 比较各检索方法
  tune      在默认方案上比较不同候选数
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from deep_research_agent.ingest import ingest_directory
from deep_research_agent.retrieval import PaperRetriever, RetrievalConfig, SearchMode
from deep_research_agent.retrieval.local_models import CrossEncoderReranker, SentenceTransformerEncoder
from deep_research_agent.retrieval.retriever import index_text

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "eval" / "retrieval_queries.json"
GOLD = ROOT / "eval" / "retrieval_gold.json"
REVIEW = ROOT / "eval" / "retrieval_gold_review.csv"
POOL_DEPTH = 5
POOL_MODES = (SearchMode.BM25, SearchMode.VECTOR, SearchMode.RRF, SearchMode.RRF_RERANK)
REVIEW_FIELDS = ["query_key", "query", "chunk_id", "page", "section", "kind", "text", "prelabel", "reason", "your_label", "note"]


def load_retrievers(papers_dir: str, cache_root: Path, with_reranker: bool = True):
    result = ingest_directory(papers_dir)
    if result.failures:
        raise SystemExit(f"解析失败：{result.failures}")
    encoder = SentenceTransformerEncoder()
    reranker = CrossEncoderReranker() if with_reranker else None
    retrievers = {
        paper.paper_id: PaperRetriever(paper.chunks, encoder, reranker, cache_dir=cache_root / paper.paper.doc_id)
        for paper in result.papers
    }
    return result.papers, retrievers, encoder


def load_queries(paper_ids: list[str]) -> list[dict]:
    templates = json.loads(QUERIES.read_text(encoding="utf-8"))["templates"]
    return [
        {"key": f"{paper_id}.{template['id']}", "paper_id": paper_id, "query": template["query"]}
        for paper_id in paper_ids
        for template in templates
    ]


def command_tokens(args) -> int:
    papers, _, encoder = load_retrievers(args.papers, ROOT / args.cache, with_reranker=False)
    limit = encoder.max_seq_length
    print(f"模型 {encoder.name}，上限 {limit} 词元")
    counts_all: list[int] = []
    for paper in papers:
        chunks = [chunk for chunk in paper.chunks if chunk.retrievable]
        counts = [encoder.token_count(index_text(chunk)) for chunk in chunks]
        counts_all.extend(counts)
        over = sum(count > limit for count in counts)
        lost = sum(max(count - limit, 0) for count in counts) / max(sum(counts), 1)
        print(
            f"{paper.paper_id}: chunks={len(chunks)} 中位={int(statistics.median(counts))} 最大={max(counts)} "
            f"超限={over}（{over / len(chunks):.1%}），被截断词元占比={lost:.1%}"
        )
    over = sum(count > limit for count in counts_all)
    print(f"合计：{len(counts_all)} 个 chunk，超限 {over} 个（{over / len(counts_all):.1%}）")
    return 0


def command_pool(args) -> int:
    papers, retrievers, _ = load_retrievers(args.papers, ROOT / args.cache)
    chunks = {chunk.chunk_id: chunk for paper in papers for chunk in paper.chunks}
    rows = []
    for item in load_queries([paper.paper_id for paper in papers]):
        pooled: set[str] = set()
        for mode in POOL_MODES:
            result = retrievers[item["paper_id"]].search(item["query"], top_k=POOL_DEPTH, mode=mode)
            pooled.update(hit.chunk_id for hit in result.hits)
        # 按 chunk 顺序排列，标注时看不出来自哪种方法、排第几
        for chunk_id in sorted(pooled):
            chunk = chunks[chunk_id]
            rows.append(
                {
                    "query_key": item["key"],
                    "query": item["query"],
                    "chunk_id": chunk_id,
                    "page": chunk.page_start,
                    "section": chunk.section_title,
                    "kind": chunk.kind.value,
                    "text": chunk.text,
                }
            )
    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"候选池：{len(rows)} 对（查询，chunk），平均每个查询 {len(rows) / max(len({row['query_key'] for row in rows}), 1):.1f} 个，写入 {output}")
    return 0


def command_review_sheet(args) -> int:
    """用候选池和预标结果生成复核表。人工补充的 chunk 也会列入。"""
    papers, _, _ = load_retrievers(args.papers, ROOT / args.cache, with_reranker=False)
    chunks = {chunk.chunk_id: chunk for paper in papers for chunk in paper.chunks}
    queries = {item["key"]: item["query"] for item in load_queries([paper.paper_id for paper in papers])}
    pool = json.loads((ROOT / args.pool).read_text(encoding="utf-8"))
    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))

    pairs = {(row["query_key"], row["chunk_id"]) for row in pool}
    additions = [(key, chunk_id) for key, chunk_ids in labels["manual_additions"].items() for chunk_id in chunk_ids]
    unknown = [
        (key, chunk_id)
        for key, chunk_ids in labels["relevant"].items()
        for chunk_id in chunk_ids
        if (key, chunk_id) not in pairs and (key, chunk_id) not in additions
    ]
    if unknown:
        raise SystemExit(f"预标引用了候选池之外的 chunk：{unknown}")

    rows = sorted(pairs | set(additions), key=lambda pair: (pair[0], pair[1]))
    with REVIEW.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for key, chunk_id in rows:
            chunk = chunks[chunk_id]
            relevant = chunk_id in labels["relevant"].get(key, [])
            manual = (key, chunk_id) in additions
            writer.writerow(
                {
                    "query_key": key,
                    "query": queries[key],
                    "chunk_id": chunk_id,
                    "page": chunk.page_start,
                    "section": chunk.section_title,
                    "kind": chunk.kind.value,
                    "text": chunk.text,
                    "prelabel": "1" if relevant else "0",
                    "reason": "人工补充：检索未返回" if manual else "",
                    "your_label": "",
                    "note": "",
                }
            )
    positives = sum(len(value) for value in labels["relevant"].values())
    print(f"复核表：{len(rows)} 对，预标相关 {positives} 对，人工补充 {len(additions)} 对，写入 {REVIEW}")
    return 0


def command_apply(args) -> int:
    """your_label 留空表示同意预标。1 表示相关，0 表示不相关。"""
    gold: dict[str, list[str]] = {}
    total = changed = reviewed = 0
    with REVIEW.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            total += 1
            prelabel = row["prelabel"].strip()
            mine = row["your_label"].strip()
            if mine:
                reviewed += 1
                if mine not in ("0", "1"):
                    raise SystemExit(f"{row['query_key']} {row['chunk_id']} 的 your_label 只能是 0、1 或留空")
                changed += mine != prelabel
            final = mine or prelabel
            gold.setdefault(row["query_key"], [])
            if final == "1":
                gold[row["query_key"]].append(row["chunk_id"])
    document = {
        "prelabeled_by": "Claude",
        "reviewed_by": args.reviewer,
        "pairs": total,
        "changed_by_reviewer": changed,
        "explicitly_reviewed": reviewed,
        "review_note": args.note,
        "relevant": gold,
    }
    GOLD.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"gold 已写入：{total} 对，复核改动 {changed} 对（{changed / max(total, 1):.1%}）")
    return 0


def metrics_for(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = [chunk_id for chunk_id in top if chunk_id in relevant]
    reciprocal = next((1 / position for position, chunk_id in enumerate(ranked, start=1) if chunk_id in relevant), 0.0)
    return {
        "hit": float(bool(hits)),
        "recall": len(hits) / len(relevant) if relevant else 0.0,
        "precision": len(hits) / k,
        "mrr": reciprocal,
    }


def command_evaluate(args) -> int:
    document = json.loads(GOLD.read_text(encoding="utf-8"))
    print(f"gold：预标 {document['prelabeled_by']}，复核 {document['reviewed_by']}，复核改动 {document['changed_by_reviewer']}/{document['pairs']}")
    relevant = {key: set(value) for key, value in document["relevant"].items()}
    papers, retrievers, _ = load_retrievers(args.papers, ROOT / args.cache)
    queries = [item for item in load_queries([paper.paper_id for paper in papers]) if relevant.get(item["key"])]
    skipped = len(load_queries([paper.paper_id for paper in papers])) - len(queries)

    print(f"有相关 chunk 的查询：{len(queries)}，跳过无相关 chunk 的查询：{skipped}")
    print(f"{'模式':<16}{'Hit@' + str(args.k):>9}{'Recall@' + str(args.k):>11}{'P@' + str(args.k):>8}{'MRR':>8}")
    results = {}
    for mode in SearchMode:
        per_query = {}
        for item in queries:
            ranked = [hit.chunk_id for hit in retrievers[item["paper_id"]].search(item["query"], top_k=10, mode=mode).hits]
            per_query[item["key"]] = metrics_for(ranked, relevant[item["key"]], args.k)
        means = {name: statistics.mean(values[name] for values in per_query.values()) for name in ("hit", "recall", "precision", "mrr")}
        results[mode.value] = {"mean": means, "per_query": per_query}
        print(f"{mode.value:<16}{means['hit']:>9.3f}{means['recall']:>11.3f}{means['precision']:>8.3f}{means['mrr']:>8.3f}")
    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def command_tune(args) -> int:
    """在默认方案（RRF + 重排）上比较不同候选数。"""
    relevant = {key: set(value) for key, value in json.loads(GOLD.read_text(encoding="utf-8"))["relevant"].items()}
    papers, retrievers, _ = load_retrievers(args.papers, ROOT / args.cache)
    queries = [item for item in load_queries([paper.paper_id for paper in papers]) if relevant.get(item["key"])]
    print(f"{'每路候选':>8}{'进入重排':>8}{'Hit@' + str(args.k):>9}{'Recall@' + str(args.k):>11}{'P@' + str(args.k):>8}{'MRR':>8}{'重排耗时(s)':>13}")
    for per_path, to_rerank in [(10, 8), (10, 10), (20, 10), (20, 15), (20, 20), (20, 30), (30, 15), (30, 30), (40, 40)]:
        config = RetrievalConfig(bm25_candidates=per_path, vector_candidates=per_path, rerank_candidates=to_rerank)
        started = time.perf_counter()
        rows = []
        for item in queries:
            retriever = retrievers[item["paper_id"]]
            retriever.config = config
            ranked = [hit.chunk_id for hit in retriever.search(item["query"], top_k=10, mode=SearchMode.RRF_RERANK).hits]
            rows.append(metrics_for(ranked, relevant[item["key"]], args.k))
        elapsed = (time.perf_counter() - started) / max(len(queries), 1)
        means = {name: statistics.mean(row[name] for row in rows) for name in ("hit", "recall", "precision", "mrr")}
        print(f"{per_path:>10}{to_rerank:>10}{means['hit']:>9.3f}{means['recall']:>11.3f}{means['precision']:>8.3f}{means['mrr']:>8.3f}{elapsed:>13.3f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", default="data/papers")
    parser.add_argument("--cache", default="storage/index")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tokens").set_defaults(function=command_tokens)
    pool = commands.add_parser("pool")
    pool.add_argument("--out", default="outputs/eval/retrieval_pool.json")
    pool.set_defaults(function=command_pool)
    review = commands.add_parser("review-sheet")
    review.add_argument("--pool", default="outputs/eval/retrieval_pool.json")
    review.add_argument("--labels", default="eval/retrieval_prelabels.json")
    review.set_defaults(function=command_review_sheet)
    apply = commands.add_parser("apply")
    apply.add_argument("--reviewer", required=True)
    apply.add_argument("--note", default="")
    apply.set_defaults(function=command_apply)
    tune = commands.add_parser("tune")
    tune.add_argument("--k", type=int, default=5)
    tune.set_defaults(function=command_tune)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--out", default="outputs/eval/retrieval_results.json")
    evaluate.set_defaults(function=command_evaluate)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
