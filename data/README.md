# 数据目录说明

- `raw/`: 原始文本和原始财务数据。
- `interim/`: 文本抽取、关键词识别、LLM 初始标注等中间结果。
- `processed/`: 最终企业层面的分析样本。

建议的原始数据文件格式如下：

## 文本数据

文件名：`raw/ipo_documents.csv`

字段建议：

- `firm_id`: 企业唯一标识。
- `firm_name`: 企业名称。
- `stock_code`: 股票代码。
- `board`: 板块。
- `industry`: 行业。
- `ipo_year`: IPO 年份。
- `document_type`: `prospectus` 或 `inquiry_reply`。
- `document_title`: 文件标题。
- `document_date`: 文件日期。
- `text`: 文本全文。

## 财务数据

文件名：`raw/post_ipo_financials.csv`

字段建议：

- `firm_id`
- `ipo_year`
- `post_year`
- `roa`
- `revenue_growth`
- `asset_turnover`
- `total_assets`
- `leverage`
- `firm_age`
- `rd_intensity`
- `soe`
- `ipo_fundraising`
- `high_tech`

## 标注数据

文件名：`interim/manual_annotation.csv`

字段建议：

- `firm_id`
- `document_type`
- `passage_id`
- `mention_intensity_score`
- `scenario_specificity_score`
- `cautiousness_score`
- `packaging_score`
- `reviewer`
- `review_note`
