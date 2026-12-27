import csv
import html
import io
import os
import re
import tempfile
from pathlib import Path

import gradio as gr
import torch
from nltk.tokenize import PunktSentenceTokenizer
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from checks import find_mismatched_numbers

try:
    import spaces                      # Hugging Face ZeroGPU
    gpu = spaces.GPU
except ImportError:
    gpu = lambda f: f                  # Colab / local / CPU

MODEL = os.getenv("MODEL_ID", "/content/drive/MyDrive/detector_v2")
THRESHOLD = 0.52
device = "cuda" if torch.cuda.is_available() or os.getenv("SPACES_ZERO_GPU") else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()

MAX_DOC_BYTES = 10 * 1024 * 1024
MAX_DOC_CHARS = 500_000
MAX_PDF_PAGES = 200
MAX_BATCH_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 100
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with",
}

_ICONS = {
    "shield": (
        "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/>"
        "<path d='m9 12 2 2 4-4'/></svg>"
    ),
    "sparkles": (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1'/></svg>"
    ),
    "list": (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01'/></svg>"
    ),
    "alert": (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z'/>"
        "<path d='M12 9v4M12 17h.01'/></svg>"
    ),
    "hash": (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M4 9h16M4 15h16M10 3 8 21M16 3l-2 18'/></svg>"
    ),
    "doc": (
        "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/>"
        "<path d='M14 2v6h6M16 13H8M16 17H8M10 9H8'/></svg>"
    ),
    "search": (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<circle cx='11' cy='11' r='8'/><path d='m21 21-4.3-4.3'/></svg>"
    ),
}


def build_context(question, document):
    parts = [p.strip() for p in document.split("\n\n") if p.strip()]
    n = {1: "passage", 2: "two passages", 3: "three passages"}.get(len(parts), "passages")
    passages = "".join(f"passage {i}:{p}\n\n" for i, p in enumerate(parts, 1))
    return (f"Briefly answer the following question:\n{question}\n"
            f"Bear in mind that your response should be strictly based on the following {n}:\n"
            f"{passages}In case the passages do not contain the necessary information to answer "
            'the question, please reply with: "Unable to answer based on given passages."\noutput:')


EMPTY_HTML = (
    "<div class='gc-state-box' role='status'>"
    f"<div class='gc-state-head'><span class='gc-state-icon'>{_ICONS['doc']}</span>"
    "<p class='gc-state-title'>Ready to check</p></div>"
    "<p class='gc-state-desc'>Enter a question, source passages, and an AI answer on the left "
    "(or pick an example), then select <strong>Check answer</strong> to view sentence scores, "
    "mismatched numbers, closest source text, and CSV export.</p>"
    "</div>"
)

DOC_EMPTY_HTML = (
    "<div class='gc-state-box' role='status'>"
    f"<div class='gc-state-head'><span class='gc-state-icon'>{_ICONS['doc']}</span>"
    "<p class='gc-state-title'>Ready to check a document</p></div>"
    "<p class='gc-state-desc'>Upload a text-based PDF or TXT file, enter a question and AI answer, "
    "then select <strong>Check document</strong>. GroundCheck will split the file into chunks, "
    "retrieve the top 3 passages with TF-IDF, and check the answer against them.</p>"
    "</div>"
)

BATCH_EMPTY_HTML = (
    "<div class='gc-state-box' role='status'>"
    f"<div class='gc-state-head'><span class='gc-state-icon'>{_ICONS['list']}</span>"
    "<p class='gc-state-title'>Ready for batch review</p></div>"
    "<p class='gc-state-desc'>Upload a UTF-8 CSV file with columns <code>question</code>, "
    "<code>passages</code>, and <code>answer</code> (up to 100 rows), then select "
    "<strong>Run batch check</strong>.</p>"
    "</div>"
)

def _loading_html(title, desc):
    return (
        "<div class='gc-state-box' role='status' aria-live='polite'>"
        "<div class='gc-loading-row'>"
        "<span class='gc-spinner' aria-hidden='true'></span>"
        "<div>"
        f"<p class='gc-state-title'>{html.escape(title)}</p>"
        f"<p class='gc-state-desc'>{html.escape(desc)}</p>"
        "</div>"
        "</div>"
        "<div class='gc-scan-loader' aria-hidden='true'>"
        "<div class='gc-scan-sweep'></div>"
        "<div class='gc-scan-line w-85'></div>"
        "<div class='gc-scan-line w-65'></div>"
        "</div>"
        "</div>"
    )


LOADING_HTML = _loading_html(
    "Checking answer…",
    "Scoring each sentence against your source passages and checking numbers.",
)

DOC_LOADING_HTML = _loading_html(
    "Reading document and checking answer…",
    "Splitting text into chunks, picking top 3 with TF-IDF, and scoring each sentence.",
)

BATCH_LOADING_HTML = _loading_html(
    "Running batch check…",
    "Checking all rows in your CSV and preparing the downloadable summary.",
)


def _error_html(title, message):
    return (
        "<div class='gc-state-box gc-state-error' role='alert'>"
        f"<div class='gc-state-head'><span class='gc-state-icon'>{_ICONS['alert']}</span>"
        f"<p class='gc-state-title'>{html.escape(title)}</p></div>"
        f"<p class='gc-state-desc'>{html.escape(message)}</p>"
        "</div>"
    )


def _missing_fields_html(question, document, answer):
    missing = []
    if not (question or "").strip():
        missing.append("Question")
    if not (document or "").strip():
        missing.append("Source passages")
    if not (answer or "").strip():
        missing.append("AI answer")
    return _error_html(
        "Missing required input",
        f"Please fill in: {', '.join(missing)}, then run the check again.",
    )


def _csv_safe(value):
    """Neutralize spreadsheet formula injection by prefixing risky leading characters."""
    text = "" if value is None else str(value)
    if text and (text[0] in _FORMULA_PREFIXES or text.lstrip()[:1] in ("=", "+", "-", "@")):
        return "'" + text
    return text


def _content_words(text):
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    filtered = {t for t in tokens if t not in _STOPWORDS}
    return filtered or set(tokens)


def _source_sentences(document):
    sent_tok = PunktSentenceTokenizer()
    sentences = []
    for part in document.split("\n\n"):
        part = part.strip()
        if not part:
            continue
        for s, e in sent_tok.span_tokenize(part):
            sent = part[s:e].strip()
            if sent:
                sentences.append((sent, _content_words(sent)))
    return sentences


def find_closest_source_sentence(sentence, source_sentences):
    """Find the source sentence with the highest word overlap (for comparison, not proof)."""
    ans_words = _content_words(sentence)
    if not ans_words or not source_sentences:
        return None
    best_sent = None
    best_key = (0, 0.0)
    for src_sent, src_words in source_sentences:
        overlap = len(ans_words & src_words)
        if overlap == 0:
            continue
        jaccard = overlap / len(ans_words | src_words)
        key = (overlap, jaccard)
        if key > best_key:
            best_key = key
            best_sent = src_sent
    return best_sent


def highlight_numbers_in_sentence(sentence, mismatches):
    """Escape `sentence` and wrap mismatched numbers themselves in an inline highlight."""
    if not mismatches:
        return html.escape(sentence)
    patterns = []
    for num in sorted(set(mismatches), key=len, reverse=True):
        pre = r"(?<![A-Za-z])" if num[0].isalpha() else r"(?<![A-Za-z0-9.])"
        post = r"(?![A-Za-z])" if num[-1].isalpha() else r"(?!\.\d)(?![0-9])"
        patterns.append(f"{pre}{re.escape(num)}{post}")
    regex = re.compile("|".join(patterns), re.IGNORECASE)

    out = []
    pos = 0
    for match in regex.finditer(sentence):
        if match.start() > pos:
            out.append(html.escape(sentence[pos:match.start()]))
        out.append(f"<mark class='gc-num-inline'>{html.escape(match.group(0))}</mark>")
        pos = match.end()
    if pos < len(sentence):
        out.append(html.escape(sentence[pos:]))
    return "".join(out)


def _write_csv(headers, rows, prefix):
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix=prefix,
        delete=False,
        newline="",
        encoding="utf-8",
    )
    with tmp:
        writer = csv.writer(tmp)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([_csv_safe(cell) for cell in row])
    return tmp.name


def _write_csv_report(rows):
    return _write_csv(
        [
            "sentence_index",
            "sentence",
            "status",
            "risk_score",
            "number_mismatches",
            "closest_text_in_source",
        ],
        rows,
        "groundcheck_report_",
    )


def _score_sentences(question, document, answer):
    """Score every sentence in `answer` against `document` with the unchanged model and number check."""
    context = build_context(question, document)
    results = []
    for s, e in PunktSentenceTokenizer().span_tokenize(answer):
        sentence = answer[s:e]
        x = tok(context, sentence, truncation="only_first",
                max_length=2048, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**x).logits.softmax(-1)[0, 1].item()
        bad = p > THRESHOLD
        mismatches = find_mismatched_numbers(sentence, document)
        results.append((sentence, p, bad, mismatches))
    return results


def show_loading(question, document, answer):
    if not ((question or "").strip() and (document or "").strip() and (answer or "").strip()):
        return gr.update(), gr.DownloadButton(value=None, visible=False)
    return LOADING_HTML, gr.DownloadButton(value=None, visible=False)


def _analyze(question, document, answer):
    if not ((question or "").strip() and (document or "").strip() and (answer or "").strip()):
        return _missing_fields_html(question, document, answer), None

    source_sents = _source_sentences(document)
    scored = _score_sentences(question, document, answer)
    marked, cards, csv_rows = [], [], []
    flagged = 0
    mismatch_sentences = 0

    for idx, (sentence, p, bad, mismatches) in enumerate(scored, 1):
        needs_review = bool(bad or mismatches)
        flagged += int(needs_review)
        if mismatches:
            mismatch_sentences += 1

        sent_html = highlight_numbers_in_sentence(sentence, mismatches)
        if bad and mismatches:
            marked.append(f"<mark class='gc-hl-both'>{sent_html}</mark>")
        elif bad:
            marked.append(f"<mark class='gc-hl-red'>{sent_html}</mark>")
        elif mismatches:
            marked.append(f"<mark class='gc-hl-amber'>{sent_html}</mark>")
        else:
            marked.append(sent_html)

        status_text = "Needs review" if needs_review else "Not flagged"
        status_badge = (
            "<span class='gc-badge gc-badge-review'>Needs review</span>"
            if needs_review else
            "<span class='gc-badge gc-badge-unflagged'>Not flagged</span>"
        )
        mismatch_badge = ""
        if mismatches:
            nums = ", ".join(html.escape(n) for n in mismatches)
            mismatch_badge = f"<span class='gc-badge gc-badge-mismatch'>Number mismatch: {nums}</span>"

        closest = None
        evidence_html = ""
        if bad or mismatches:
            closest = find_closest_source_sentence(sentence, source_sents)
            closest_escaped = (
                html.escape(closest)
                if closest is not None
                else "No closely matching sentence found in the source passages."
            )
            evidence_html = (
                "<div class='gc-evidence'>"
                f"<div class='gc-evidence-label'>{_ICONS['search']} Closest text in source</div>"
                f"<p class='gc-evidence-text'>{closest_escaped}</p>"
                "</div>"
            )

        card_cls = "gc-sent-card"
        if bad:
            card_cls += " is-flagged"
        if mismatches:
            card_cls += " is-mismatch"

        pct = max(0.0, min(100.0, p * 100.0))
        fill_cls = "gc-risk-fill is-high" if bad else "gc-risk-fill"
        cards.append(
            f"<div class='{card_cls}'>"
            f"<div class='gc-sent-top'>"
            f"<div class='gc-badges'>{status_badge}{mismatch_badge}</div>"
            f"<div class='gc-risk-wrap' aria-label='Risk score {p:.2f}'>"
            f"<div class='gc-risk-bar'><div class='{fill_cls}' style='width:{pct:.1f}%'></div></div>"
            f"<span class='gc-risk-score'>{p:.2f}</span>"
            f"</div>"
            f"</div>"
            f"<p class='gc-sent-text'>{sent_html}</p>"
            f"{evidence_html}"
            f"</div>"
        )
        csv_rows.append([
            idx,
            sentence,
            status_text,
            f"{p:.4f}",
            "; ".join(mismatches),
            closest or "",
        ])

    review_cls = "gc-stat-card is-alert" if flagged else "gc-stat-card"
    mismatch_cls = "gc-stat-card is-warn" if mismatch_sentences else "gc-stat-card"
    csv_path = _write_csv_report(csv_rows)

    report_html = (
        "<div class='gc-sheet'>"
        "<div class='gc-summary-grid'>"
        f"<div class='gc-stat-card'><div class='gc-stat-top'>{_ICONS['list']}<span class='gc-stat-label'>Sentences checked</span></div><span class='gc-stat-value'>{len(cards)}</span></div>"
        f"<div class='{review_cls}'><div class='gc-stat-top'>{_ICONS['alert']}<span class='gc-stat-label'>Need review</span></div><span class='gc-stat-value'>{flagged}</span></div>"
        f"<div class='{mismatch_cls}'><div class='gc-stat-top'>{_ICONS['hash']}<span class='gc-stat-label'>Number mismatches</span></div><span class='gc-stat-value'>{mismatch_sentences}</span></div>"
        "</div>"
        "<div class='gc-section-head'>"
        f"<h4 class='gc-section-title'>{_ICONS['doc']} Highlighted answer</h4>"
        "<div class='gc-legend'>"
        "<span class='gc-legend-item'><span class='gc-swatch gc-swatch-red'></span>Model flag</span>"
        "<span class='gc-legend-item'><span class='gc-swatch gc-swatch-amber'></span>Number mismatch</span>"
        "</div>"
        "</div>"
        f"<p class='gc-answer-box'>{' '.join(marked)}</p>"
        "<div class='gc-section-head'><h4 class='gc-section-title'>Sentence breakdown</h4></div>"
        f"<div class='gc-sent-list'>{''.join(cards)}</div>"
        "<p class='gc-footnote'>Unflagged sentences are not guaranteed accurate—always check the source passages directly.</p>"
        "</div>"
    )
    return report_html, csv_path


@gpu
def check(question, document, answer):
    report_html, _ = _analyze(question, document, answer)
    return report_html


@gpu
def run_check(question, document, answer):
    report_html, csv_path = _analyze(question, document, answer)
    if csv_path:
        return report_html, gr.DownloadButton(value=csv_path, visible=True)
    return report_html, gr.DownloadButton(value=None, visible=False)


# --- Document tab helpers ---

def extract_document_text(file_path):
    """Extract text from a PDF or TXT file with clear errors for empty, scanned, large, or invalid files."""
    if not file_path:
        return None, "Please upload a PDF or TXT file."
    path = Path(file_path)
    if not path.is_file():
        return None, "The uploaded file could not be found."

    suffix = path.suffix.lower()
    if suffix not in (".pdf", ".txt"):
        return None, "Unsupported file type. Please upload a .pdf or .txt file."

    size = path.stat().st_size
    if size == 0:
        return None, "The uploaded file is empty."
    if size > MAX_DOC_BYTES:
        return None, "File is too large (limit: 10 MB). Please upload a smaller PDF or TXT file."

    if suffix == ".txt":
        raw = path.read_bytes()
        if b"\x00" in raw:
            return None, "Invalid TXT file: binary content detected. Please upload a UTF-8 plain text file."
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None, "Invalid TXT file: could not decode as UTF-8 text."
        if not text.strip():
            return None, "The uploaded TXT file is empty."
    else:
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted and not reader.decrypt(""):
                return None, "This PDF is password-protected. Please upload an unencrypted PDF."
            if len(reader.pages) == 0:
                return None, "The uploaded PDF has no pages."
            if len(reader.pages) > MAX_PDF_PAGES:
                return None, f"PDF is too large (limit: {MAX_PDF_PAGES} pages). Please upload a shorter PDF."
            page_texts = [page.extract_text() or "" for page in reader.pages]
        except Exception:
            return None, "Invalid or corrupted PDF file. Please upload a readable PDF."

        text = "\n\n".join(p.strip() for p in page_texts if p and p.strip())
        if len(re.sub(r"\s+", "", text)) < 20:
            return (
                None,
                "No readable text was found in this PDF. It appears to be empty or a scanned image PDF (OCR is not supported).",
            )

    if len(text) > MAX_DOC_CHARS:
        return None, f"Document text is too large (limit: {MAX_DOC_CHARS:,} characters). Please upload a shorter file."
    return text, None


def _split_long_piece(piece, max_chars):
    words = piece.split()
    out, cur = [], []
    cur_len = 0
    for w in words:
        add_len = len(w) + (1 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            out.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add_len
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_text(text, max_chars=700):
    """Split document text into readable chunks on paragraph and sentence boundaries."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    sent_tok = PunktSentenceTokenizer()

    chunks = []
    buf = ""
    for para in paragraphs:
        sents = [para[s:e].strip() for s, e in sent_tok.span_tokenize(para) if para[s:e].strip()]
        for sent in sents:
            pieces = _split_long_piece(sent, max_chars) if len(sent) > max_chars else [sent]
            for piece in pieces:
                candidate = f"{buf} {piece}".strip() if buf else piece
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        chunks.append(buf)
                    buf = piece
        if buf:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def select_top_chunks_tfidf(chunks, query_text, top_k=3):
    """Rank chunks using TF-IDF cosine similarity and return top_k `(1-based index, text, score)`."""
    if not chunks:
        return []
    k = min(top_k, len(chunks))
    corpus = chunks + [query_text]
    sims = None
    for kwargs in (
        {"stop_words": "english"},
        {"token_pattern": r"(?u)\b\w+\b"},
    ):
        try:
            mat = TfidfVectorizer(**kwargs).fit_transform(corpus)
            sims = cosine_similarity(mat[-1], mat[:-1])[0]
            break
        except ValueError:
            continue
    if sims is None:
        return [(i + 1, chunks[i], 0.0) for i in range(k)]

    ranked = sorted(
        [(i + 1, chunks[i], float(sims[i])) for i in range(len(chunks))],
        key=lambda item: (-item[2], item[0]),
    )
    return ranked[:k]


def show_doc_loading(file_path, question, answer):
    if not file_path or not (question or "").strip() or not (answer or "").strip():
        return gr.update(), gr.update(), gr.DownloadButton(value=None, visible=False)
    return "", DOC_LOADING_HTML, gr.DownloadButton(value=None, visible=False)


@gpu
def run_document_check(file_path, question, answer):
    text, err = extract_document_text(file_path)
    if err:
        return "", _error_html("Document error", err), gr.DownloadButton(value=None, visible=False)

    missing = []
    if not (question or "").strip():
        missing.append("Question")
    if not (answer or "").strip():
        missing.append("AI answer")
    if missing:
        return (
            "",
            _error_html("Missing required input", f"Please fill in: {', '.join(missing)}, then run the check again."),
            gr.DownloadButton(value=None, visible=False),
        )

    chunks = chunk_text(text)
    if not chunks:
        return "", _error_html("Document error", "No usable text chunks were found in the uploaded file."), gr.DownloadButton(value=None, visible=False)

    top_chunks = select_top_chunks_tfidf(chunks, f"{question.strip()} {answer.strip()}", top_k=3)
    top_doc = "\n\n".join(chunk for _, chunk, _ in top_chunks)

    chunk_items = []
    for rank, (orig_idx, chunk_body, score) in enumerate(top_chunks, 1):
        chunk_items.append(
            "<div class='gc-chunk-item'>"
            f"<div class='gc-chunk-meta'><span>Passage {rank} (chunk {orig_idx} of {len(chunks)})</span>"
            f"<span class='gc-chunk-score'>TF-IDF {score:.3f}</span></div>"
            f"<p class='gc-chunk-text'>{html.escape(chunk_body)}</p>"
            "</div>"
        )
    chunks_html = (
        "<div class='gc-chunks-box'>"
        "<div class='gc-section-head'>"
        f"<h4 class='gc-section-title'>{_ICONS['search']} Top {len(top_chunks)} TF-IDF passages selected</h4>"
        "</div>"
        f"<div class='gc-chunk-list'>{''.join(chunk_items)}</div>"
        "</div>"
    )

    report_html, csv_path = _analyze(question, top_doc, answer)
    dl_update = gr.DownloadButton(value=csv_path, visible=True) if csv_path else gr.DownloadButton(value=None, visible=False)
    return chunks_html, report_html, dl_update


# --- Batch tab helpers ---

def parse_batch_csv(file_path):
    """Validate and parse a CSV file containing `question`, `passages`, and `answer` (max 100 rows)."""
    if not file_path:
        return None, "Please upload a CSV file."
    path = Path(file_path)
    if not path.is_file():
        return None, "The uploaded file could not be found."
    if path.suffix.lower() != ".csv":
        return None, "Unsupported file type. Please upload a .csv file."

    size = path.stat().st_size
    if size == 0:
        return None, "The uploaded CSV file is empty."
    if size > MAX_BATCH_BYTES:
        return None, "CSV file is too large (limit: 5 MB)."

    raw = path.read_bytes()
    if b"\x00" in raw:
        return None, "Invalid CSV file: binary content detected. Please upload a UTF-8 CSV file."
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "Invalid CSV file: could not decode as UTF-8 text."

    if not text.strip():
        return None, "The uploaded CSV file is empty."

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        fieldnames = reader.fieldnames
        if not fieldnames:
            return None, "The CSV file has no header row."

        col_map = {}
        for col in fieldnames:
            if col is not None:
                norm = col.strip().lower()
                if norm not in col_map:
                    col_map[norm] = col

        required = ("question", "passages", "answer")
        missing_cols = [c for c in required if c not in col_map]
        if missing_cols:
            return (
                None,
                f"Missing required column(s): {', '.join(missing_cols)}. Required columns: question, passages, answer.",
            )

        rows = []
        for row in reader:
            if len(rows) >= MAX_BATCH_ROWS:
                return None, f"Too many rows in CSV. Maximum allowed is {MAX_BATCH_ROWS} rows."
            rows.append({
                "question": (row.get(col_map["question"]) or ""),
                "passages": (row.get(col_map["passages"]) or ""),
                "answer": (row.get(col_map["answer"]) or ""),
            })
    except csv.Error:
        return None, "Invalid CSV format. Could not parse rows."

    if not rows:
        return None, "The CSV file contains headers but no data rows."
    return rows, None


def _truncate(text, limit=85):
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def show_batch_loading(file_path):
    if not file_path:
        return gr.update(), gr.DownloadButton(value=None, visible=False)
    return BATCH_LOADING_HTML, gr.DownloadButton(value=None, visible=False)


@gpu
def run_batch_check(file_path):
    rows, err = parse_batch_csv(file_path)
    if err:
        return _error_html("Batch CSV error", err), gr.DownloadButton(value=None, visible=False)

    table_rows = []
    csv_rows = []
    rows_flagged = 0
    rows_with_mismatch = 0
    total_sentences = 0

    for idx, item in enumerate(rows, 1):
        q_val = item["question"]
        doc_val = item["passages"]
        ans_val = item["answer"]

        if not (q_val.strip() and doc_val.strip() and ans_val.strip()):
            status_text = "Missing input"
            status_badge = "<span class='gc-badge gc-badge-unflagged'>Missing input</span>"
            sent_count = 0
            flagged_count = 0
            mismatch_sent_count = 0
            max_risk = 0.0
            ordered_mismatches = []
        else:
            scored = _score_sentences(q_val, doc_val, ans_val)
            sent_count = len(scored)
            total_sentences += sent_count
            flagged_count = sum(1 for _, _, bad, mm in scored if bad or mm)
            mismatch_sent_count = sum(1 for _, _, _, mm in scored if mm)
            max_risk = max((p for _, p, _, _ in scored), default=0.0)
            ordered_mismatches = []
            seen_mm = set()
            for _, _, _, mm_list in scored:
                for m in mm_list:
                    if m not in seen_mm:
                        seen_mm.add(m)
                        ordered_mismatches.append(m)

            if flagged_count > 0:
                rows_flagged += 1
                status_text = "Needs review"
                status_badge = "<span class='gc-badge gc-badge-review'>Needs review</span>"
            else:
                status_text = "Not flagged"
                status_badge = "<span class='gc-badge gc-badge-unflagged'>Not flagged</span>"

            if mismatch_sent_count > 0:
                rows_with_mismatch += 1

        mm_str = "; ".join(ordered_mismatches)
        mm_html = (
            f"<span class='gc-badge gc-badge-mismatch'>{html.escape(', '.join(ordered_mismatches))}</span>"
            if ordered_mismatches else "—"
        )
        table_rows.append(
            "<tr>"
            f"<td class='num'>{idx}</td>"
            f"<td>{html.escape(_truncate(q_val))}</td>"
            f"<td>{html.escape(_truncate(ans_val))}</td>"
            f"<td>{status_badge}</td>"
            f"<td class='num'>{flagged_count}/{sent_count}</td>"
            f"<td class='num'>{max_risk:.2f}</td>"
            f"<td>{mm_html}</td>"
            "</tr>"
        )
        csv_rows.append([
            idx,
            q_val,
            doc_val,
            ans_val,
            status_text,
            sent_count,
            flagged_count,
            f"{max_risk:.4f}",
            mismatch_sent_count,
            mm_str,
        ])

    csv_path = _write_csv(
        [
            "row_index",
            "question",
            "passages",
            "answer",
            "status",
            "sentences_checked",
            "sentences_flagged",
            "max_risk_score",
            "number_mismatch_sentences",
            "mismatched_numbers",
        ],
        csv_rows,
        "groundcheck_batch_",
    )

    review_cls = "gc-stat-card is-alert" if rows_flagged else "gc-stat-card"
    mismatch_cls = "gc-stat-card is-warn" if rows_with_mismatch else "gc-stat-card"
    summary_html = (
        "<div class='gc-sheet'>"
        "<div class='gc-summary-grid-4'>"
        f"<div class='gc-stat-card'><div class='gc-stat-top'>{_ICONS['list']}<span class='gc-stat-label'>Rows checked</span></div><span class='gc-stat-value'>{len(rows)}</span></div>"
        f"<div class='{review_cls}'><div class='gc-stat-top'>{_ICONS['alert']}<span class='gc-stat-label'>Rows needing review</span></div><span class='gc-stat-value'>{rows_flagged}</span></div>"
        f"<div class='{mismatch_cls}'><div class='gc-stat-top'>{_ICONS['hash']}<span class='gc-stat-label'>Rows with mismatch</span></div><span class='gc-stat-value'>{rows_with_mismatch}</span></div>"
        f"<div class='gc-stat-card'><div class='gc-stat-top'>{_ICONS['doc']}<span class='gc-stat-label'>Sentences checked</span></div><span class='gc-stat-value'>{total_sentences}</span></div>"
        "</div>"
        "<div class='gc-section-head'><h4 class='gc-section-title'>Batch summary</h4></div>"
        "<div class='gc-table-wrap'>"
        "<table class='gc-table'>"
        "<thead><tr><th>#</th><th>Question</th><th>Answer</th><th>Status</th><th>Flagged</th><th>Max score</th><th>Number mismatches</th></tr></thead>"
        f"<tbody>{''.join(table_rows)}</tbody>"
        "</table>"
        "</div>"
        "<p class='gc-footnote'>Unflagged rows are not guaranteed accurate—always verify important claims against the source passages.</p>"
        "</div>"
    )
    return summary_html, gr.DownloadButton(value=csv_path, visible=True)


_BASE_Q = "When is the library open and how many books can I borrow?"
_BASE_DOC = (
    "The city library is near the central bus stand. It is open from 9 AM to 6 PM on weekdays.\n\n"
    "Members can borrow up to three books at a time. Books must be returned within 14 days.\n\n"
    "The library has a large reading hall with free Wi-Fi."
)

EXAMPLES = {
    "correct": (
        _BASE_Q,
        _BASE_DOC,
        "The library is open from 9 AM to 6 PM on weekdays. Members can borrow up to three books at a time.",
    ),
    "wrong_number": (
        _BASE_Q,
        _BASE_DOC,
        "The library is open from 9 AM to 6 PM on weekdays. Members can borrow up to twenty books at a time.",
    ),
    "added_claim": (
        "When is the library open?",
        _BASE_DOC,
        "The library is open from 9 AM to 6 PM on weekdays. It also has a free cafe.",
    ),
}


def load_example(key):
    q_val, d_val, a_val = EXAMPLES[key]
    return q_val, d_val, a_val, EMPTY_HTML, gr.DownloadButton(value=None, visible=False)


PERFORMANCE_HTML = """
<div class='gc-panel-card'>
  <h2 class='gc-panel-title'>Benchmark performance</h2>
  <p class='gc-panel-sub'>Comparison of hallucinated-sentence detection metrics against an NLI baseline.</p>
  <div class='gc-perf-grid'>
    <div class='gc-chart-box'>
      <div class='gc-chart-legend'>
        <span class='gc-legend-item'><span class='gc-swatch gc-swatch-slate'></span>NLI baseline</span>
        <span class='gc-legend-item'><span class='gc-swatch gc-swatch-indigo'></span>Fine-tuned ModernBERT (final model)</span>
      </div>
      <div class='gc-bar-groups'>
        <div>
          <div class='gc-bar-group-label'>Precision</div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-base' style='width:14.4%'></div></div><span class='gc-bar-val'>0.144</span></div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-model' style='width:34.9%'></div></div><span class='gc-bar-val'>0.349</span></div>
        </div>
        <div>
          <div class='gc-bar-group-label'>Recall</div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-base' style='width:69.2%'></div></div><span class='gc-bar-val'>0.692</span></div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-model' style='width:54.2%'></div></div><span class='gc-bar-val'>0.542</span></div>
        </div>
        <div>
          <div class='gc-bar-group-label'>F1</div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-base' style='width:23.8%'></div></div><span class='gc-bar-val'>0.238</span></div>
          <div class='gc-bar-row'><div class='gc-bar-track'><div class='gc-bar-fill-model' style='width:42.5%'></div></div><span class='gc-bar-val'>0.425</span></div>
        </div>
      </div>
    </div>
    <div>
      <table class='gc-table'>
        <thead>
          <tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
        </thead>
        <tbody>
          <tr><td>NLI baseline</td><td class='num'>0.144</td><td class='num'>0.692</td><td class='num'>0.238</td></tr>
          <tr><td><strong>Fine-tuned ModernBERT (final model)</strong></td><td class='num'>0.349</td><td class='num'>0.542</td><td class='num'>0.425</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class='gc-note-banner'>
    Measured on 3,000 RAGTruth test sentences with the final model, not the checkpoint running in this app.
  </div>
</div>
"""

HOW_IT_WORKS_HTML = """
<div class='gc-panel-card'>
  <h2 class='gc-panel-title'>How GroundCheck works</h2>
  <p class='gc-panel-sub'>Each check runs a five-step pipeline combining a neural classifier with a deterministic number check.</p>
  <div class='gc-flow-grid'>
    <div class='gc-flow-step'>
      <span class='gc-step-num'>1</span>
      <h3 class='gc-step-title'>Source + answer</h3>
      <p class='gc-step-desc'>Takes your question, retrieved source passages (or top 3 TF-IDF chunks), and the AI answer.</p>
    </div>
    <div class='gc-flow-step'>
      <span class='gc-step-num'>2</span>
      <h3 class='gc-step-title'>Sentence split</h3>
      <p class='gc-step-desc'>Splits the AI answer into individual sentences for granular inspection.</p>
    </div>
    <div class='gc-flow-step'>
      <span class='gc-step-num'>3</span>
      <h3 class='gc-step-title'>Model score</h3>
      <p class='gc-step-desc'>Scores each sentence against the source context; flags scores above 0.52.</p>
    </div>
    <div class='gc-flow-step'>
      <span class='gc-step-num'>4</span>
      <h3 class='gc-step-title'>Number check</h3>
      <p class='gc-step-desc'>Finds digits and English number words that never appear in the source passages.</p>
    </div>
    <div class='gc-flow-step'>
      <span class='gc-step-num'>5</span>
      <h3 class='gc-step-title'>Report</h3>
      <p class='gc-step-desc'>Highlights flags, shows closest source text for comparison, and exports CSV.</p>
    </div>
  </div>
  <div class='gc-limits-box'>
    <h3>Important limitations</h3>
    <ul>
      <li>The classifier misses many unsupported sentences and raises false alarms on supported sentences.</li>
      <li>A sentence marked <strong>Not flagged</strong> is not guaranteed accurate—always verify against the source.</li>
      <li>The <strong>Closest text in source</strong> snippet uses simple word overlap as a navigation aid, not proof.</li>
      <li>Designed for English text in the RAGTruth prompt format; inputs longer than 2,048 tokens are truncated.</li>
    </ul>
  </div>
</div>
"""


HERO_HTML = """
<section class='gc-hero'>
  <div class='gc-hero-grid'>
    <div class='gc-hero-copy'>
      <h2 class='gc-hero-title'>Does your AI answer stick to the source?</h2>
      <p class='gc-hero-desc'>
        Check AI-generated answers sentence by sentence against your passages, spot mismatched numbers,
        and inspect the closest text in your source before relying on an answer.
      </p>
      <a href='#gc-inputs' class='gc-hero-cta'>
        <span>Start checking</span>
        <svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>
          <path d='M12 5v14M19 12l-7 7-7-7'/>
        </svg>
      </a>
    </div>
    <div class='gc-hero-visual' aria-hidden='true'>
      <div class='gc-illus-card'>
        <div class='gc-illus-top'>
          <span class='gc-illus-caption'>Sentence scan preview</span>
          <span class='gc-illus-badge'>Illustration</span>
        </div>
        <div class='gc-demo-source'>
          <span class='gc-demo-mini-label'>Source</span>
          <p class='gc-demo-mini-text'>Open 9 AM to 6 PM on weekdays. Limit: three books.</p>
        </div>
        <div class='gc-demo-answer'>
          <span class='gc-demo-mini-label'>Answer</span>
          <div class='gc-scan-beam'></div>
          <div class='gc-demo-sent gc-demo-sent-ok'>
            <span>Open 9 AM to 6 PM on weekdays.</span>
            <span class='gc-demo-tag'>Not flagged</span>
          </div>
          <div class='gc-demo-sent gc-demo-sent-flag'>
            <span>It also has a free rooftop cafe.</span>
            <span class='gc-demo-tag'>Needs review</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>
<div class='gc-steps-strip'>
  <div class='gc-step-card'>
    <span class='gc-step-num'>1</span>
    <div>
      <p class='gc-step-card-title'>Paste source</p>
      <p class='gc-step-card-desc'>Add your passages, upload a PDF/TXT, or load a CSV batch.</p>
    </div>
  </div>
  <div class='gc-step-card'>
    <span class='gc-step-num'>2</span>
    <div>
      <p class='gc-step-card-title'>Paste answer</p>
      <p class='gc-step-card-desc'>Drop in the AI response you want to inspect sentence by sentence.</p>
    </div>
  </div>
  <div class='gc-step-card'>
    <span class='gc-step-num'>3</span>
    <div>
      <p class='gc-step-card-title'>Review flags</p>
      <p class='gc-step-card-desc'>Inspect risk scores, mismatched numbers, and closest source text.</p>
    </div>
  </div>
</div>
"""


with gr.Blocks(title="GroundCheck") as demo:
    gr.HTML(
        "<header class='gc-header'>"
        "<div class='gc-brand'>"
        f"<span class='gc-logo-mark'>{_ICONS['shield']}</span>"
        "<div class='gc-title-wrap'>"
        "<h1>GroundCheck</h1>"
        "<p class='gc-subtitle'>Inspect AI answers sentence by sentence against your source passages.</p>"
        "</div>"
        "</div>"
        f"<span class='gc-header-pill'>{_ICONS['sparkles']} Sentence + Number Check</span>"
        "</header>"
    )
    gr.HTML(HERO_HTML)

    with gr.Tabs(elem_classes=["gc-tabs"]):
        with gr.Tab("Check answer"):
            with gr.Row(elem_classes=["gc-main-row"]):
                with gr.Column(scale=5, min_width=320, elem_id="gc-inputs", elem_classes=["gc-input-col"]):
                    q = gr.Textbox(
                        label="Question",
                        placeholder="e.g., When is the library open?",
                        lines=2,
                    )
                    d = gr.Textbox(
                        label="Source passages",
                        info="Leave a blank line between passages.",
                        placeholder="Paste the retrieved source passages here...",
                        lines=8,
                    )
                    a = gr.Textbox(
                        label="AI answer",
                        placeholder="Paste the AI-generated answer to inspect...",
                        lines=4,
                    )
                    btn = gr.Button("Check answer", variant="primary", elem_classes=["gc-primary-btn"])

                    gr.HTML("<p class='gc-examples-label'>Load an example</p>")
                    with gr.Row(elem_classes=["gc-example-row"]):
                        ex_correct = gr.Button("Correct answer", elem_classes=["gc-example-btn"])
                        ex_wrong_num = gr.Button("Wrong number", elem_classes=["gc-example-btn"])
                        ex_added = gr.Button("Added claim", elem_classes=["gc-example-btn"])

                    with gr.Accordion("About this model", open=False, elem_classes=["gc-about"]):
                        gr.Markdown(
                            "- Uses a fine-tuned ModernBERT classifier (`THRESHOLD = 0.52`) plus an exact check for mismatched numbers.\n"
                            "- **Known limitations:** This model misses many unsupported sentences and raises false alarms on supported ones.\n"
                            "- A sentence marked **Not flagged** is not guaranteed accurate—always verify important claims against your source passages."
                        )

                with gr.Column(scale=6, min_width=340, elem_classes=["gc-report-col"]):
                    out = gr.HTML(EMPTY_HTML)
                    dl_btn = gr.DownloadButton(
                        "Download report",
                        value=None,
                        visible=False,
                        elem_classes=["gc-download-btn"],
                    )

            ex_correct.click(lambda: load_example("correct"), outputs=[q, d, a, out, dl_btn], queue=False)
            ex_wrong_num.click(lambda: load_example("wrong_number"), outputs=[q, d, a, out, dl_btn], queue=False)
            ex_added.click(lambda: load_example("added_claim"), outputs=[q, d, a, out, dl_btn], queue=False)

            btn.click(show_loading, [q, d, a], [out, dl_btn], queue=False).then(
                run_check, [q, d, a], [out, dl_btn], show_progress="hidden"
            )

        with gr.Tab("Document"):
            with gr.Row(elem_classes=["gc-main-row"]):
                with gr.Column(scale=5, min_width=320, elem_classes=["gc-input-col"]):
                    doc_file = gr.File(
                        label="Upload PDF or TXT document",
                        file_types=[".pdf", ".txt"],
                        type="filepath",
                    )
                    gr.HTML("<p class='gc-file-note'>Text-based PDF or UTF-8 TXT up to 10 MB (max 200 pages).</p>")
                    doc_q = gr.Textbox(
                        label="Question",
                        placeholder="e.g., What is the return policy?",
                        lines=2,
                    )
                    doc_a = gr.Textbox(
                        label="AI answer",
                        placeholder="Paste the AI-generated answer to inspect against the document...",
                        lines=4,
                    )
                    doc_btn = gr.Button("Check document", variant="primary", elem_classes=["gc-primary-btn"])

                with gr.Column(scale=6, min_width=340, elem_classes=["gc-report-col"]):
                    doc_chunks_out = gr.HTML("")
                    doc_report_out = gr.HTML(DOC_EMPTY_HTML)
                    doc_dl_btn = gr.DownloadButton(
                        "Download report",
                        value=None,
                        visible=False,
                        elem_classes=["gc-download-btn"],
                    )

            doc_btn.click(show_doc_loading, [doc_file, doc_q, doc_a], [doc_chunks_out, doc_report_out, doc_dl_btn], queue=False).then(
                run_document_check, [doc_file, doc_q, doc_a], [doc_chunks_out, doc_report_out, doc_dl_btn], show_progress="hidden"
            )

        with gr.Tab("Batch"):
            with gr.Row(elem_classes=["gc-main-row"]):
                with gr.Column(scale=4, min_width=300, elem_classes=["gc-input-col"]):
                    batch_file = gr.File(
                        label="Upload CSV file",
                        file_types=[".csv"],
                        type="filepath",
                    )
                    gr.HTML(
                        "<p class='gc-file-note'>Required columns: <code>question</code>, <code>passages</code>, "
                        "<code>answer</code>. Maximum 100 rows (5 MB).</p>"
                    )
                    batch_btn = gr.Button("Run batch check", variant="primary", elem_classes=["gc-primary-btn"])

                with gr.Column(scale=7, min_width=360, elem_classes=["gc-report-col"]):
                    batch_out = gr.HTML(BATCH_EMPTY_HTML)
                    batch_dl_btn = gr.DownloadButton(
                        "Download batch CSV",
                        value=None,
                        visible=False,
                        elem_classes=["gc-download-btn"],
                    )

            batch_btn.click(show_batch_loading, [batch_file], [batch_out, batch_dl_btn], queue=False).then(
                run_batch_check, [batch_file], [batch_out, batch_dl_btn], show_progress="hidden"
            )

        with gr.Tab("Performance"):
            gr.HTML(PERFORMANCE_HTML)

        with gr.Tab("How it works"):
            gr.HTML(HOW_IT_WORKS_HTML)


if __name__ == "__main__":
    light_theme = gr.themes.Default(primary_hue="indigo", neutral_hue="slate")
    demo.launch(
        share="COLAB_RELEASE_TAG" in os.environ,
        theme=light_theme,
        css_paths=Path(__file__).with_name("style.css"),
        head="<meta name='color-scheme' content='light'>",
        js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }",
    )
