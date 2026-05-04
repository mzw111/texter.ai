# texter.ai

A small AI-powered text fixing API that takes your sloppy, all-lowercase input and gives it back properly capitalized — sentence starts, proper nouns, acronyms, the works.

It uses a fine-tuned DistilBERT model trained on the WikiText-103 corpus for "truecasing" (that's the NLP term for putting the right letters in uppercase without changing anything else).

---

## What it does

- Takes text you type in all lowercase
- Figures out which words should be capitalized and which shouldn't
- Returns the corrected version via a simple REST API
- Handles:
  - Sentence-starting capitals ("i went to..." → "I went to...")
  - Proper nouns — names of people, cities, countries, organizations ("john went to london" → "John went to London")
  - Acronyms — FBI, NASA, MIT, WHO, etc.
  - Days and months — Monday, January, etc.
  - Well-known tech terms and CamelCase brands (via a `proper_nouns.json` dictionary, e.g. iPhone, YouTube, GitHub)
  - Multi-sentence paragraphs

There's also a web UI (`web_app.html`) you can open in a browser to test it out visually.

---

## What it can't do (yet)

- **It's not a grammar checker.** It only fixes capitalization — it won't fix punctuation, spelling, word order, or sentence structure.
- **It doesn't handle all proper nouns automatically.** If a name isn't in the training data or the `proper_nouns.json` dictionary, it might miss it.
- **Acronyms are hit or miss.** The model sometimes struggles with less common ones. The dictionary file helps but it's not exhaustive.
- **Long documents are slower.** There's no batching — it processes one text at a time.
- **The model isn't uploaded to HuggingFace yet.** `setup.py` has a placeholder for the HuggingFace repo ID. You need the `final_model/` folder locally to run it (not included in the repo because it's too large for GitHub).
- **No authentication.** The API is wide open — CORS is set to `*`. Fine for local use and demos, not for production.
- **English only.** The WikiText training data is English, so other languages are not supported.

---

## Project structure

```
.
├── main.py                    # FastAPI server — the main API
├── test_model.py              # Test suite (52 test cases, 10 categories)
├── setup.py                   # Downloads the trained model from HuggingFace
├── requirements.txt           # Python dependencies
├── web_app.html               # Simple browser UI to test the API
├── proper_nouns.json          # Dictionary of proper nouns / acronyms / brands
│                              # (create this yourself or leave it out)
├── final_model/               # Trained model weights — NOT in repo (too large)
│                              # Run setup.py to download, once it's on HuggingFace
└── texter_finetune_colab.ipynb  # Colab notebook used to train the model
```

---

## How to run it locally

**1. Clone the repo**
```bash
git clone https://github.com/mzw111/texter.ai
cd texter.ai
```

**2. Set up a virtual environment and install dependencies**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

**3. Get the model**

Update the `HF_REPO_ID` in `setup.py` with the actual HuggingFace repo (once it's uploaded), then run:
```bash
python setup.py
```

Or manually place your trained model files in a folder called `final_model/`.

**4. Start the server**
```bash
uvicorn main:app --reload
```

API will be live at `http://localhost:8000`.

**5. Try it out**

Send a POST to `/fix`:
```bash
curl -X POST http://localhost:8000/fix \
  -H "Content-Type: application/json" \
  -d '{"text": "i met elon musk at the fbi headquarters in washington dc."}'
```

Or just open `web_app.html` in your browser.

---

## API endpoints

| Method | Endpoint | What it does |
|--------|----------|--------------|
| POST | `/fix` | Takes `{"text": "..."}`, returns original + fixed text |
| GET | `/health` | Checks if the model is loaded |
| POST | `/reload-dict` | Hot-reloads `proper_nouns.json` without restarting the server |

---

## Training

The model was trained in Google Colab using the WikiText-103 dataset (`wiki.train.tokens`). The notebook (`texter_finetune_colab.ipynb`) has the full training pipeline — tokenization, label assignment, fine-tuning DistilBERT for token classification.

Three labels are used:
- `LABEL_0` — lowercase (no change)
- `LABEL_1` — title case (capitalize first letter of each word in span)
- `LABEL_2` — all caps (acronyms)

---

## Dependencies

- [FastAPI](https://fastapi.tiangolo.com/) — web framework
- [Transformers](https://huggingface.co/docs/transformers) — DistilBERT model
- [PyTorch](https://pytorch.org/) — model inference
- [Uvicorn](https://www.uvicorn.org/) — ASGI server

---

*Built as a part-time side project to explore NLP and fine-tuning transformers.*
