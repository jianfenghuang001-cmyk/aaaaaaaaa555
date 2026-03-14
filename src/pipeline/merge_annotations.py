import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import INTERIM_DIR
from src.utils.io_utils import ensure_parent, require_columns


SCORE_COLUMNS = [
    "mention_intensity_score",
    "scenario_specificity_score",
    "cautiousness_score",
    "packaging_score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 LLM 标注与人工复核结果。")
    parser.add_argument("--llm-input", type=Path, default=INTERIM_DIR / "llm_annotation.csv")
    parser.add_argument("--manual-input", type=Path, default=INTERIM_DIR / "manual_annotation.csv")
    parser.add_argument("--output", type=Path, default=INTERIM_DIR / "merged_annotation.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    llm_df = pd.read_csv(args.llm_input)
    manual_df = pd.read_csv(args.manual_input)

    require_columns(llm_df, ["firm_id", "passage_id", *SCORE_COLUMNS], str(args.llm_input))
    require_columns(manual_df, ["firm_id", "passage_id", *SCORE_COLUMNS], str(args.manual_input))

    merged = llm_df.merge(
        manual_df,
        on=["firm_id", "passage_id"],
        how="outer",
        suffixes=("_llm", "_manual"),
    )

    for score in SCORE_COLUMNS:
        merged[f"{score}_final"] = merged[f"{score}_manual"].combine_first(merged[f"{score}_llm"])
        merged[f"{score}_gap"] = (merged[f"{score}_manual"] - merged[f"{score}_llm"]).abs()

    merged["needs_review"] = merged[[f"{score}_gap" for score in SCORE_COLUMNS]].max(axis=1).fillna(0) >= 2

    ensure_parent(args.output)
    merged.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"合并标注完成，需重点复核片段: {int(merged['needs_review'].sum())} 条")


if __name__ == "__main__":
    main()
