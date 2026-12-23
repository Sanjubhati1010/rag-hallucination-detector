# RAG Hallucination Detector

Flags sentences in a RAG answer that are not supported by the retrieved text.

## Method
- Dataset: RAGTruth (sentence-level labels from annotated spans)
- Model: ModernBERT-base, fine-tuned for 2 epochs
- Training data: downsampled to 1 hallucinated : 2 supported
- Max length: 2048 tokens (longer inputs are truncated)
- Threshold: 0.52, chosen on validation data

## Results (hallucinated class, 3000 test sentences)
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
- Not suitable for production use
