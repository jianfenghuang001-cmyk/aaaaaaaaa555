import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import INTERIM_DIR, PROCESSED_DIR
from src.utils.io_utils import ensure_parent, require_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建企业级真实性与包装性指数。")
    parser.add_argument("--firm-input", type=Path, default=INTERIM_DIR / "firm_level_keyword_summary.csv")
    parser.add_argument("--annotation-input", type=Path, default=INTERIM_DIR / "merged_annotation.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "firm_indices.csv")
    return parser.parse_args()


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def build_mention_intensity(firm_df: pd.DataFrame) -> pd.DataFrame:
    firm_df = firm_df.copy()
    firm_df["mention_raw"] = (
        0.45 * zscore(firm_df["total_keyword_count"].fillna(0))
        + 0.35 * zscore(firm_df["related_paragraph_count"].fillna(0))
        + 0.20 * zscore(firm_df["avg_keyword_share"].fillna(0))
    )
    firm_df["mention_intensity_z"] = zscore(firm_df["mention_raw"])
    return firm_df


def main() -> None:
    args = parse_args()
    firm_df = pd.read_csv(args.firm_input)
    ann_df = pd.read_csv(args.annotation_input)

    require_columns(
        firm_df,
        [
            "firm_id",
            "firm_name",
            "stock_code",
            "board",
            "industry",
            "ipo_year",
            "related_paragraph_count",
            "total_keyword_count",
            "avg_keyword_share",
        ],
        str(args.firm_input),
    )
    require_columns(
        ann_df,
        [
            "firm_id",
            "scenario_specificity_score_final",
            "cautiousness_score_final",
            "packaging_score_final",
        ],
        str(args.annotation_input),
    )

    firm_df = build_mention_intensity(firm_df)
    ann_agg = (
        ann_df.groupby("firm_id", as_index=False)
        .agg(
            scenario_specificity_score=("scenario_specificity_score_final", "mean"),
            cautiousness_score=("cautiousness_score_final", "mean"),
            packaging_score=("packaging_score_final", "mean"),
        )
    )

    merged = firm_df.merge(ann_agg, on="firm_id", how="left")
    merged["scenario_specificity_z"] = zscore(merged["scenario_specificity_score"].fillna(0))
    merged["cautiousness_z"] = zscore(merged["cautiousness_score"].fillna(0))
    merged["packaging_z"] = zscore(merged["packaging_score"].fillna(0))

    merged["auth_index"] = (
        0.20 * merged["mention_intensity_z"]
        + 0.45 * merged["scenario_specificity_z"]
        + 0.35 * merged["cautiousness_z"]
    )
    merged["packaging_index"] = merged["packaging_z"]

    ensure_parent(args.output)
    merged.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"企业级指数文件已写入: {args.output}")


if __name__ == "__main__":
    main()
