import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import INTERIM_DIR
from src.utils.io_utils import ensure_parent, require_columns


TASK_TEMPLATE = """你是一名管理学研究编码员。请根据以下 IPO 企业披露片段，对其 AI / 数字化披露进行评分。

评分维度：
1. 提及强度（0-4）
2. 场景具体性（0-4）
3. 表述审慎性（0-4）
4. 包装性（0-4）

要求：
- 提及强度高不等于真实性高。
- 重点判断是否存在具体业务场景、客观投入证据和边界清晰的表述。
- 请区分“已经落地”和“计划推进”。

请按 JSON 输出：
{{
  "mention_intensity_score": 0,
  "scenario_specificity_score": 0,
  "cautiousness_score": 0,
  "packaging_score": 0,
  "has_concrete_scenario": false,
  "has_objective_evidence": false,
  "future_promise_heavy": false,
  "regulator_questioned": false,
  "evidence_sentences": [],
  "reason": ""
}}

企业名称：{firm_name}
文档类型：{document_type}
段落编号：{passage_id}
原文片段：
{passage_text}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 LLM 批处理任务。")
    parser.add_argument("--input", type=Path, default=INTERIM_DIR / "annotation_passages.csv")
    parser.add_argument("--output", type=Path, default=INTERIM_DIR / "llm_tasks.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    passage_df = pd.read_csv(args.input)
    require_columns(passage_df, ["firm_id", "firm_name", "document_type", "passage_id", "passage_text"], str(args.input))

    ensure_parent(args.output)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in passage_df.itertuples(index=False):
            prompt = TASK_TEMPLATE.format(
                firm_name=row.firm_name,
                document_type=row.document_type,
                passage_id=row.passage_id,
                passage_text=row.passage_text,
            )
            payload = {
                "custom_id": row.passage_id,
                "firm_id": row.firm_id,
                "prompt": prompt,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(f"已导出 LLM 任务到: {args.output}")


if __name__ == "__main__":
    main()
