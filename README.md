# RAG Hallucination Detector (GroundCheck)

Flags sentences in a RAG answer that may not be supported by the retrieved text, and highlights numbers that do not appear in the source passages.

![GroundCheck v2](demo_v2.png)

In this example the model scored the sentence below its 0.52 threshold, but the number check caught "twenty" (the source says "three").

## Features
- **Check answer:** scores each sentence, highlights flags and mismatched numbers, shows the closest source text (word overlap, not proof) and exports a formula-safe CSV.
- **Document:** upload a text-based PDF or TXT, pick the closest chunks with TF-IDF and check the answer against them.
- **Batch:** upload a CSV with `question`, `passages` and `answer` columns (up to 100 rows) and download a summary.
- **Performance** and **How it works:** benchmark comparison, pipeline and limitations.
- **Number check (`checks.py`):** finds digits and English number words that do not appear anywhere in the source.

## Setup on Windows (PowerShell)
The model files are not included in this repository. Put them in a `detector_v2` folder first.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:MODEL_ID = "./detector_v2"
.venv\Scripts\python app.py
```

## Method
- Dataset: RAGTruth (sentence-level labels from annotated spans)
- Model: ModernBERT-base, fine-tuned for 2 epochs
- Training data: downsampled to 1 hallucinated : 2 supported
- Max length: 2048 tokens (longer inputs are truncated)
- Threshold: 0.52, chosen on validation data

## Results (hallucinated class, 3000 test sentences)
These metrics belong to the **final model**, without the number check. The local demo screenshots use `checkpoint-1250`, which has **not** been evaluated.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| NLI baseline (DeBERTa-v3) | 0.144 | 0.692 | 0.238 |
| Fine-tuned ModernBERT | 0.349 | 0.542 | 0.425 |

Full test set (19,019 sentences): precision 0.339, recall 0.540, F1 0.417

![Baseline vs fine-tuned model](results.png)

## Earlier version (model only)
![Earlier demo](demo.png)

The model flags the wrong opening hours but misses the changed book limit (three vs twenty).

## Limitations
- The final model misses about 46% of hallucinated sentences
- About two in three of its flags are false alarms
- The number check has not been evaluated on the RAGTruth test set
- English only; expects the RAGTruth prompt format
- Scanned PDFs without selectable text are not supported (no OCR)
- Not suitable for production use
