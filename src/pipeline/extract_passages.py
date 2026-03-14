import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import INTERIM_DIR, MAX_PASSAGES_PER_FIRM
from src.utils.io_utils import ensure_parent, require_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="为标注阶段抽取企业级关键段落。")
    parser.add_argument("--input", type=Path, default=INTERIM_DIR / "keyword_hits.csv")
    parser.add_argument("--firm-input", type=Path, default=INTERIM_DIR / "firm_level_keyword_summary.csv")
    parser.add_argument("--output", type=Path, default=INTERIM_DIR / "annotation_passages.csv")
    parser.add_argument("--sample-output", type=Path, default=INTERIM_DIR / "annotation_sample_firms.csv")
    parser.add_argument("--sample-size", type=int, default=120)
    return parser.parse_args()


def stratified_sample(candidate_df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if candidate_df.empty:
        return candidate_df
    sample_size = min(sample_size, len(candidate_df))
    if sample_size == len(candidate_df):
        return candidate_df.copy()
    grouped = candidate_df.groupby(["ipo_year", "industry"], group_keys=False)
    sampled = grouped.apply(lambda frame: frame.sample(n=max(1, round(sample_size * len(frame) / len(candidate_df))), random_state=42))
    sampled = sampled.drop_duplicates(subset=["firm_id"]).head(sample_size)
    return sampled.sort_values(["ipo_year", "industry", "firm_id"])


def main() -> None:
    args = parse_args()
    hit_df = pd.read_csv(args.input)
    firm_df = pd.read_csv(args.firm_input)
    require_columns(hit_df, ["firm_id", "passage_id", "passage_text", "keyword_count"], str(args.input))
    require_columns(firm_df, ["firm_id", "candidate_flag", "ipo_year", "industry"], str(args.firm_input))

    candidate_df = firm_df.loc[firm_df["candidate_flag"] == 1].copy()
    sample_firms = stratified_sample(candidate_df, args.sample_size)

    passage_df = hit_df.merge(sample_firms[["firm_id"]], on="firm_id", how="inner")
    passage_df = passage_df.sort_values(["firm_id", "keyword_count", "passage_order"], ascending=[True, False, True])
    passage_df = passage_df.groupby("firm_id", as_index=False, group_keys=False).head(MAX_PASSAGES_PER_FIRM)
    passage_df["annotation_priority"] = passage_df.groupby("firm_id").cumcount() + 1

    ensure_parent(args.output)
    ensure_parent(args.sample_output)
    passage_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    sample_firms.to_csv(args.sample_output, index=False, encoding="utf-8-sig")

    print(f"抽取标注企业: {len(sample_firms)} 家")
    print(f"标注段落: {len(passage_df)} 条")


if __name__ == "__main__":
    main()
