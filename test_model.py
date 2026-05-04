"""
Texter — Comprehensive Truecasing Test Suite
Runs the fine-tuned DistilBERT model against 52 test cases across 10 categories.
Loads proper_nouns.json for dictionary post-processing (same as main.py).
"""

import sys
import re
import json
import time

import torch
from transformers import DistilBertTokenizerFast, DistilBertForTokenClassification, pipeline

MODEL_DIR       = "./final_model"
DICT_PATH       = "./proper_nouns.json"

# ── Test Categories ────────────────────────────────────────────────────────────
TEST_CATEGORIES = {

    "1. Basic / Pronoun 'I'": [
        "i am going to the store.",
        "i think i will go out today.",
        "i like to read books.",
        "can i help you with that?",
        "i don't know what i want to do.",
    ],

    "2. Proper Nouns — People": [
        "my name is john smith.",
        "she met elon musk at the conference.",
        "barack obama was the 44th president of the united states.",
        "albert einstein was a genius.",
        "sherlock holmes lived at 221b baker street.",
    ],

    "3. Proper Nouns — Cities & Countries": [
        "i visited paris last summer.",
        "london is the capital of england.",
        "she moved from new york to los angeles.",
        "india and china are neighboring countries.",
        "tokyo is one of the most populated cities in the world.",
    ],

    "4. Organizations & Companies": [
        "i work at google as a software engineer.",
        "microsoft and apple are huge tech companies.",
        "he applied for a job at amazon.",
        "the united nations held a meeting in geneva.",
        "i am studying at mit this year.",
    ],

    "5. Acronyms (ALL CAPS expected)": [
        "the fbi and cia are both intelligence agencies.",
        "he got his mba from harvard.",
        "please submit the report as a pdf.",
        "nasa launched a new rocket last week.",
        "the who issued a new health advisory.",
    ],

    "6. Days, Months & Dates": [
        "the meeting is scheduled for monday.",
        "i was born in january.",
        "she will arrive on friday, december 25th.",
        "the project deadline is next tuesday.",
        "we celebrated new year's eve in new york.",
    ],

    "7. Titles & Headings": [
        "the great gatsby is a famous novel.",
        "i watched the dark knight last night.",
        "harry potter and the sorcerer's stone is my favorite book.",
        "she is reading 'to kill a mockingbird'.",
        "breaking bad is considered one of the best tv shows.",
    ],

    "8. Multi-sentence Paragraphs": [
        "i went to stanford university. it is located in california.",
        "she works at spacex. elon musk is the ceo.",
        "he visited rome last year. the colosseum was breathtaking.",
        "i love python programming. it was created by guido van rossum.",
        "the amazon river is in south america. it is the largest river by discharge.",
    ],

    "9. Tricky / Mixed Cases": [
        "i met dr. smith at the hospital in boston.",
        "the new iphone was released by apple.",
        "the french revolution started in 1789 in paris.",
        "she graduated from the university of oxford.",
        "he drove his tesla from san francisco to los angeles.",
    ],

    "10. Edge Cases": [
        "",
        "hello.",
        "i.",
        "1234 5678",
        "ok.",
        "the quick brown fox jumps over the lazy dog.",
        "i i i i.",
    ],
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_proper_nouns(path: str) -> dict:
    """Load proper_nouns.json and flatten all sections into one dict."""
    try:
        with open(path, encoding="utf-8") as f:
            sections = json.load(f)
        merged = {}
        for value in sections.values():
            if isinstance(value, dict):
                merged.update(value)
        print(f"[OK] Loaded {len(merged)} proper noun overrides from {path}")
        return merged
    except FileNotFoundError:
        print(f"[WARN] {path} not found — skipping dictionary post-processing.")
        return {}


def apply_dict(text: str, noun_dict: dict) -> str:
    for lower_form, correct_form in noun_dict.items():
        pattern = r'(?<![\w-])' + re.escape(lower_form) + r'(?![\w-])'
        text = re.sub(pattern, correct_form, text, flags=re.IGNORECASE)
    return text


def fix_text(fixer, text: str, noun_dict: dict) -> str:
    """Model inference + dictionary post-processing."""
    if not text.strip():
        return text
    text_lower = text.lower()
    try:
        results = fixer(text_lower)
    except Exception as e:
        return f"[ERROR: {e}]"

    chars = list(text_lower)
    for r in results:
        label = r['entity_group']
        start, end = r['start'], r['end']
        if start < 0 or end > len(chars):
            continue
        if label == 'LABEL_1':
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

    return apply_dict("".join(chars), noun_dict)


def grade(input_text: str, output_text: str) -> str:
    """Heuristic grade: checks sentence-start cap and standalone 'I'."""
    if not input_text.strip():
        return "N/A (empty)"
    issues = []
    stripped = output_text.lstrip()
    if stripped and stripped[0].isalpha() and stripped[0].islower():
        issues.append("sentence start not capitalized")
    if re.search(r'\bi\b', output_text):
        issues.append("'I' not capitalized")
    return "[FAIL] " + "; ".join(issues) if issues else "[PASS]"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    out = sys.stdout

    print("=" * 65, file=out)
    print("  Texter — Comprehensive Truecasing Test Suite", file=out)
    print("=" * 65, file=out)
    print(f"\nLoading model from '{MODEL_DIR}' ...", file=out)

    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
        model     = DistilBertForTokenClassification.from_pretrained(MODEL_DIR)
        fixer     = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
        print("[OK] Model loaded!\n", file=out)
    except Exception as e:
        print(f"[ERROR] {e}", file=out)
        print(f"  Make sure '{MODEL_DIR}' exists.", file=out)
        sys.exit(1)

    noun_dict = load_proper_nouns(DICT_PATH)

    total = ok_count = 0

    for category, sentences in TEST_CATEGORIES.items():
        print("=" * 65, file=out)
        print(f"  CATEGORY: {category}", file=out)
        print("=" * 65, file=out)

        for sentence in sentences:
            total += 1
            t0      = time.time()
            output  = fix_text(fixer, sentence, noun_dict)
            elapsed = (time.time() - t0) * 1000

            grade_str = grade(sentence, output)
            if "[PASS]" in grade_str or "N/A" in grade_str:
                ok_count += 1

            print(f"  INPUT : {repr(sentence)}", file=out)
            print(f"  OUTPUT: {repr(output)}", file=out)
            print(f"  GRADE : {grade_str}  [{elapsed:.0f}ms]", file=out)
            print("-" * 65, file=out)

    print("\n" + "=" * 65, file=out)
    pct = (ok_count / total * 100) if total else 0
    print(f"  SUMMARY   : {ok_count}/{total} passed heuristic checks", file=out)
    print(f"  PASS RATE : {pct:.1f}%", file=out)
    print("=" * 65, file=out)
    print("\n  Note: heuristics only check sentence-start cap and 'I'.", file=out)
    print("  Visual review of names, acronyms and places is still needed.\n", file=out)


if __name__ == "__main__":
    main()
