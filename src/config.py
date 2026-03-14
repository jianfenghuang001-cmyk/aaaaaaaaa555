from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
MATERIALS_DIR = BASE_DIR / "materials"

KEYWORD_FILE = MATERIALS_DIR / "01_keyword_dictionary.csv"
IPO_DOCUMENT_FILE = RAW_DIR / "ipo_documents.csv"
FINANCIAL_FILE = RAW_DIR / "post_ipo_financials.csv"

MIN_PARAGRAPH_LENGTH = 20
MAX_PASSAGES_PER_FIRM = 6

IGNORE_PATTERNS = [
    "目录",
    "释义",
    "声明",
    "重大事项提示",
    "风险提示",
    "本招股说明书",
]
