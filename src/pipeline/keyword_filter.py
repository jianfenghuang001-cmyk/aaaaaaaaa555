import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import IGNORE_PATTERNS, INTERIM_DIR, IPO_DOCUMENT_FILE, KEYWORD_FILE, MIN_PARAGRAPH_LENGTH
from src.utils.io_utils import ensure_parent, require_columns
from src.utils.text_utils import is_false_positive, keyword_counter, keyword_share, split_paragraphs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IPO 文本关键词识别与企业初筛。")
    parser.add_argument("--input", type=Path, default=IPO_DOCUMENT_FILE)
    parser.add_argument("--keywords", type=Path, default=KEYWORD_FILE)
    parser.add_argument("--passage-output", type=Path, default=INTERIM_DIR / "keyword_hits.csv")
    parser.add_argument("--firm-output", type=Path, default=INTERIM_DIR / "firm_level_keyword_summary.csv")
    return parser.parse_args()


def load_keywords(path: Path) -> list[str]:
    keyword_df = pd.read_csv(path)
    require_columns(keyword_df, ["keyword"], str(path))
    return keyword_df["keyword"].dropna().astype(str).drop_duplicates().tolist()


def build_passage_hits(doc_df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    records: list[dict] = []
    for row in doc_df.itertuples(index=False):
        paragraphs = split_paragraphs(row.text)
        for idx, paragraph in enumerate(paragraphs, start=1):
            if is_false_positive(paragraph, IGNORE_PATTERNS, MIN_PARAGRAPH_LENGTH):
                continue
            hits = keyword_counter(paragraph, keywords)
            if not hits:
                continue
            records.append(
                {
                    "firm_id": row.firm_id,
                    "firm_name": row.firm_name,
                    "stock_code": row.stock_code,
                    "board": row.board,
                    "industry": row.industry,
                    "ipo_year": row.ipo_year,
                    "document_type": row.document_type,
                    "document_title": row.document_title,
                    "document_date": row.document_date,
                    "passage_id": f"{row.firm_id}_{row.document_type}_{idx}",
                    "passage_order": idx,
                    "passage_text": paragraph,
                    "keyword_count": sum(hits.values()),
                    "keyword_hits": "|".join(f"{key}:{value}" for key, value in hits.items()),
                }
            )
    return pd.DataFrame(records)


def build_firm_summary(doc_df: pd.DataFrame, hit_df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    doc_summary = doc_df.copy()
    doc_summary["text_length"] = doc_summary["text"].fillna("").astype(str).str.len()
    doc_summary["keyword_share"] = doc_summary["text"].fillna("").astype(str).map(lambda value: keyword_share(value, keywords))

    doc_agg = (
        doc_summary.groupby("firm_id", as_index=False)
        .agg(
            firm_name=("firm_name", "first"),
            stock_code=("stock_code", "first"),
            board=("board", "first"),
            industry=("industry", "first"),
            ipo_year=("ipo_year", "first"),
            text_length=("text_length", "sum"),
            document_count=("document_type", "count"),
            avg_keyword_share=("keyword_share", "mean"),
        )
    )

    if hit_df.empty:
        doc_agg["related_paragraph_count"] = 0
        doc_agg["total_keyword_count"] = 0
        doc_agg["candidate_flag"] = 0
        return doc_agg

    hit_agg = (
        hit_df.groupby("firm_id", as_index=False)
        .agg(
            related_paragraph_count=("passage_id", "count"),
            total_keyword_count=("keyword_count", "sum"),
            max_passage_keyword_count=("keyword_count", "max"),
        )
    )

    merged = doc_agg.merge(hit_agg, on="firm_id", how="left").fillna(
        {"related_paragraph_count": 0, "total_keyword_count": 0, "max_passage_keyword_count": 0}
    )
    merged["candidate_flag"] = (
        (merged["related_paragraph_count"] >= 2)
        | (merged["total_keyword_count"] >= 3)
        | (merged["max_passage_keyword_count"] >= 2)
    ).astype(int)
    return merged


def main() -> None:
    args = parse_args()
    doc_df = pd.read_csv(args.input)
    require_columns(
        doc_df,
        [
            "firm_id",
            "firm_name",
            "stock_code",
            "board",
            "industry",
            "ipo_year",
            "document_type",
            "document_title",
            "document_date",
            "text",
        ],
        str(args.input),
    )
    keywords = load_keywords(args.keywords)

    hit_df = build_passage_hits(doc_df, keywords)
    firm_df = build_firm_summary(doc_df, hit_df, keywords)

    ensure_parent(args.passage_output)
    ensure_parent(args.firm_output)
    hit_df.to_csv(args.passage_output, index=False, encoding="utf-8-sig")
    firm_df.to_csv(args.firm_output, index=False, encoding="utf-8-sig")

    print(f"关键词命中段落: {len(hit_df)} 条")
    print(f"候选企业: {int(firm_df['candidate_flag'].sum())} 家")


if __name__ == "__main__":
    main()
