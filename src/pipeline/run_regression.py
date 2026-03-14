import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import FINANCIAL_FILE, PROCESSED_DIR, TABLE_DIR
from src.utils.io_utils import ensure_parent, require_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行经营表现回归。")
    parser.add_argument("--index-input", type=Path, default=PROCESSED_DIR / "firm_indices.csv")
    parser.add_argument("--financial-input", type=Path, default=FINANCIAL_FILE)
    parser.add_argument("--coef-output", type=Path, default=TABLE_DIR / "regression_coefficients.csv")
    parser.add_argument("--summary-output", type=Path, default=TABLE_DIR / "regression_model_summaries.txt")
    return parser.parse_args()


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def main() -> None:
    try:
        import statsmodels.formula.api as smf
    except ImportError as exc:
        raise SystemExit("缺少 statsmodels，请先执行 `pip install -r requirements.txt`。") from exc

    args = parse_args()
    index_df = pd.read_csv(args.index_input)
    fin_df = pd.read_csv(args.financial_input)

    require_columns(index_df, ["firm_id", "auth_index", "packaging_index", "industry", "ipo_year"], str(args.index_input))
    require_columns(
        fin_df,
        [
            "firm_id",
            "roa",
            "revenue_growth",
            "asset_turnover",
            "total_assets",
            "leverage",
            "firm_age",
            "rd_intensity",
            "soe",
        ],
        str(args.financial_input),
    )

    df = index_df.merge(fin_df, on="firm_id", how="inner")
    df["ln_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["perf_index"] = (
        zscore(df["roa"].astype(float))
        + zscore(df["revenue_growth"].astype(float))
        + zscore(df["asset_turnover"].astype(float))
    ) / 3

    outcomes = ["roa", "revenue_growth", "asset_turnover", "perf_index"]
    controls = "ln_assets + leverage + firm_age + rd_intensity + soe + C(industry) + C(ipo_year)"
    coefficient_rows: list[dict] = []
    summary_blocks: list[str] = []

    for outcome in outcomes:
        formula = f"{outcome} ~ auth_index + packaging_index + {controls}"
        model = smf.ols(formula=formula, data=df).fit(cov_type="HC3")
        for variable in ["auth_index", "packaging_index"]:
            coefficient_rows.append(
                {
                    "outcome": outcome,
                    "variable": variable,
                    "coef": model.params.get(variable),
                    "std_err": model.bse.get(variable),
                    "t_value": model.tvalues.get(variable),
                    "p_value": model.pvalues.get(variable),
                    "n_obs": int(model.nobs),
                    "r_squared": model.rsquared,
                }
            )
        summary_blocks.append(f"===== {outcome} =====\n{model.summary().as_text()}\n")

    ensure_parent(args.coef_output)
    ensure_parent(args.summary_output)
    pd.DataFrame(coefficient_rows).to_csv(args.coef_output, index=False, encoding="utf-8-sig")
    args.summary_output.write_text("\n".join(summary_blocks), encoding="utf-8")
    print(f"回归完成，结果已输出到: {args.coef_output}")


if __name__ == "__main__":
    main()
