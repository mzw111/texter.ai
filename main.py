import re
import json
import os
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import pipeline
from transformers import DistilBertTokenizerFast, DistilBertForTokenClassification
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Texter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model Loading ─────────────────────────────────────────────────────────────
MODEL_DIR = "./final_model"
model_loaded = False
fixer = None

try:
    if os.path.exists(MODEL_DIR):
        print(f"Loading model from {MODEL_DIR} ...")
        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
        model = DistilBertForTokenClassification.from_pretrained(MODEL_DIR)
        fixer = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
        model_loaded = True
        print("Model loaded successfully!")
    else:
        print(f"Warning: {MODEL_DIR} not found. Run setup.py to download it.")
except Exception as e:
    print(f"Failed to load model: {e}")

# ── Proper Noun Dictionary (loaded from proper_nouns.json) ────────────────────
PROPER_NOUN_DICT: dict = {}
DICT_PATH = "./proper_nouns.json"

def load_proper_nouns():
    global PROPER_NOUN_DICT
    try:
        with open(DICT_PATH, encoding="utf-8") as f:
            sections = json.load(f)
        PROPER_NOUN_DICT = {}
        for key, value in sections.items():
            if isinstance(value, dict):   # grouped sections (tech, acronyms, ...)
                PROPER_NOUN_DICT.update(value)
        print(f"Loaded {len(PROPER_NOUN_DICT)} proper noun overrides from {DICT_PATH}")
    except FileNotFoundError:
        print(f"Note: {DICT_PATH} not found — running without dictionary post-processing.")
    except Exception as e:
        print(f"Failed to load proper nouns dictionary: {e}")

load_proper_nouns()

def apply_proper_noun_dict(text: str) -> str:
    """Replace words with their correct cased form using word-boundary matching."""
    for lower_form, correct_form in PROPER_NOUN_DICT.items():
        pattern = r'(?<![\w-])' + re.escape(lower_form) + r'(?![\w-])'
        text = re.sub(pattern, correct_form, text, flags=re.IGNORECASE)
    return text


def fix_text_logic(text: str) -> str:
    """
    Two-stage truecasing:
      Stage 1 — DistilBERT: sentence-level and proper noun capitalization.
      Stage 2 — Dictionary: CamelCase / acronym correction.
    """
    if not model_loaded or fixer is None:
        return text

    text_lower = text.lower()
    results = fixer(text_lower)
    chars   = list(text_lower)

    for r in results:
        label = r['entity_group']
        start, end = r['start'], r['end']

        if start < 0 or end > len(chars):
            continue

        if label == 'LABEL_1':
            # Capitalize first letter of every word in this span
            cap_next = True
            for i in range(start, end):
                if chars[i] == ' ':
                    cap_next = True
                elif cap_next and chars[i].isalpha():
                    chars[i] = chars[i].upper()
                    cap_next = False

        elif label == 'LABEL_2':
            for i in range(start, end):
                if chars[i].isalpha():
                    chars[i] = chars[i].upper()

    return apply_proper_noun_dict("".join(chars))


# ── API ───────────────────────────────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str

class TextResponse(BaseModel):
    original_text: str
    fixed_text: str


@app.post("/fix", response_model=TextResponse)
async def fix_text_endpoint(request: TextRequest):
    """Receives lowercase text and returns truecased text."""
    fixed = fix_text_logic(request.text)
    return TextResponse(original_text=request.text, fixed_text=fixed)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "proper_nouns_loaded": len(PROPER_NOUN_DICT),
    }


@app.post("/reload-dict")
async def reload_dict():
    """Hot-reload proper_nouns.json without restarting the server."""
    load_proper_nouns()
    return {"status": "ok", "entries_loaded": len(PROPER_NOUN_DICT)}
