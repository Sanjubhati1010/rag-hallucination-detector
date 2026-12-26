# RAG Hallucination Detector (GroundCheck)

Flags sentences in a RAG answer that are not supported by the retrieved text, and highlights numbers that do not appear in the source passages.

## Features
- **Check answer tab:** Scores each answer sentence against the source passages, highlights flagged sentences and mismatched numbers, shows a **Closest text in source** snippet using word overlap (for comparison, not proof), and exports a formula-safe CSV report.
- **Document tab:** Upload a text-based PDF or TXT file, enter a question and AI answer, split the document into chunks, pick the closest chunks using TF-IDF, inspect the selected passages, and check the answer against them. Rejects empty, scanned, oversized, or invalid files with clear messages.
- **Batch tab:** Upload a CSV file with `question`, `passages`, and `answer` columns to view a summary table and download a formula-safe CSV report.
- **Performance tab:** Displays the benchmark chart and table comparing the NLI baseline and the fine-tuned ModernBERT model.
- **How it works tab:** Shows the pipeline flow from source and answer through sentence splitting, model scoring, number checking, and reporting, along with known limitations.
- **Number mismatch check (`checks.py`):** Detects digits and English number words in an answer sentence that do not appear anywhere in the source passages.

## Setup on Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MODEL_ID = "detector_v2"
python app.py
```

If NLTK data is needed on first run, download `punkt_tab` / `punkt` before launching `app.py`.

## Method
- Dataset: RAGTruth (sentence-level labels from annotated spans)
- Model: ModernBERT-base, fine-tuned for 2 epochs
- Training data: downsampled to 1 hallucinated : 2 supported
- Max length: 2048 tokens (longer inputs are truncated)
- Threshold: 0.52, chosen on validation data

## Results (hallucinated class, 3000 test sentences)
These metrics belong to the **final model**; `checkpoint-1250` has **not** been evaluated.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| NLI baseline (DeBERTa-v3) | 0.144 | 0.692 | 0.238 |
| Fine-tuned ModernBERT | 0.349 | 0.542 | 0.425 |

Full test set (19,019 sentences): precision 0.339, recall 0.540, F1 0.417

![Baseline vs fine-tuned model](results.png)

## Demo
![Demo](demo.png)

Note: the model flags the wrong opening hours but misses the changed book limit (three vs twenty).

## Limitations
- Misses about 46% of hallucinated sentences
- About two in three flags are false alarms
- English only; expects the RAGTruth prompt format
- Scanned image PDFs without selectable text are not supported (no OCR)
- Not suitable for production use
