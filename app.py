import csv
import html
import os
import re
import tempfile
from pathlib import Path

import gradio as gr
import torch
from nltk.tokenize import PunktSentenceTokenizer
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

LOADING_HTML = (
    "<div class='gc-state-box' role='status' aria-live='polite'>"
    "<div class='gc-loading-row'>"
    "<span class='gc-spinner' aria-hidden='true'></span>"
    "<div>"
    "<p class='gc-state-title'>Checking answer…</p>"
    "<p class='gc-state-desc'>Scoring each sentence against your source passages and checking numbers.</p>"
    "</div>"
    "</div>"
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
    fields = html.escape(", ".join(missing))
    return (
        "<div class='gc-state-box gc-state-error' role='alert'>"
        f"<div class='gc-state-head'><span class='gc-state-icon'>{_ICONS['alert']}</span>"
        "<p class='gc-state-title'>Missing required input</p></div>"
        f"<p class='gc-state-desc'>Please fill in: <strong>{fields}</strong>, then run the check again.</p>"
        "</div>"
    )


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


def _write_csv_report(rows):
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix="groundcheck_report_",
        delete=False,
        newline="",
        encoding="utf-8",
    )
    with tmp:
        writer = csv.writer(tmp)
        writer.writerow([
            "sentence_index",
            "sentence",
            "status",
            "risk_score",
            "number_mismatches",
            "closest_text_in_source",
        ])
        writer.writerows(rows)
    return tmp.name


def show_loading(question, document, answer):
    if not ((question or "").strip() and (document or "").strip() and (answer or "").strip()):
        return gr.update(), gr.DownloadButton(value=None, visible=False)
    return LOADING_HTML, gr.DownloadButton(value=None, visible=False)


def _analyze(question, document, answer):
    if not ((question or "").strip() and (document or "").strip() and (answer or "").strip()):
        return _missing_fields_html(question, document, answer), None

    context = build_context(question, document)
    source_sents = _source_sentences(document)
    marked, cards, csv_rows = [], [], []
    flagged = 0
    mismatch_sentences = 0

    for idx, (s, e) in enumerate(PunktSentenceTokenizer().span_tokenize(answer), 1):
        sentence = answer[s:e]
        x = tok(context, sentence, truncation="only_first",
                max_length=2048, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**x).logits.softmax(-1)[0, 1].item()
        bad = p > THRESHOLD
        flagged += int(bad)
        mismatches = find_mismatched_numbers(sentence, document)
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

        status_text = "Needs review" if bad else "Not flagged"
        status_badge = (
            "<span class='gc-badge gc-badge-review'>Needs review</span>"
            if bad else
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
      <p class='gc-step-desc'>Takes your question, retrieved source passages, and the AI answer.</p>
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

    with gr.Tabs(elem_classes=["gc-tabs"]):
        with gr.Tab("Check answer"):
            with gr.Row(elem_classes=["gc-main-row"]):
                with gr.Column(scale=5, min_width=320, elem_classes=["gc-input-col"]):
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
