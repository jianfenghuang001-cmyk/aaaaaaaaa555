# 执行流程

## 一、准备数据

1. 将 IPO 文本数据放入 `data/raw/ipo_documents.csv`。
2. 将上市后财务数据放入 `data/raw/post_ipo_financials.csv`。

## 二、运行文本识别

```powershell
python src/pipeline/keyword_filter.py
python src/pipeline/extract_passages.py
python src/pipeline/export_llm_tasks.py
```

## 三、完成标注后整合

1. 将 LLM 输出整理为 `data/interim/llm_annotation.csv`。
2. 将人工复核结果整理为 `data/interim/manual_annotation.csv`。

```powershell
python src/pipeline/merge_annotations.py
python src/pipeline/build_index.py
```

## 四、运行回归

```powershell
python src/pipeline/run_regression.py
```

## 五、把结果填入论文

回归输出文件默认写入：

- `outputs/tables/regression_coefficients.csv`
- `outputs/tables/regression_model_summaries.txt`

随后把核心结果填入 `paper/sections/05_results.tex`。
