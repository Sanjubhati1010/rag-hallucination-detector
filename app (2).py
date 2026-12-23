import os, html
import torch, gradio as gr
from nltk.tokenize import PunktSentenceTokenizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

def build_context(question, document):
    parts = [p.strip() for p in document.split("\n\n") if p.strip()]
    n = {1: "passage", 2: "two passages", 3: "three passages"}.get(len(parts), "passages")
    passages = "".join(f"passage {i}:{p}\n\n" for i, p in enumerate(parts, 1))
    return (f"Briefly answer the following question:\n{question}\n"
            f"Bear in mind that your response should be strictly based on the following {n}:\n"
            f"{passages}In case the passages do not contain the necessary information to answer "
            'the question, please reply with: "Unable to answer based on given passages."\noutput:')

@gpu
def check(question, document, answer):
    if not (question.strip() and document.strip() and answer.strip()):
        return "<div class='sheet'>Fill in the question, passages and answer, then check.</div>"
    context = build_context(question, document)
    marked, rows, flagged = [], [], 0
    for s, e in PunktSentenceTokenizer().span_tokenize(answer):
        sentence = answer[s:e]
        x = tok(context, sentence, truncation="only_first",
                max_length=2048, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**x).logits.softmax(-1)[0, 1].item()
        bad = p > THRESHOLD
        flagged += bad
        safe = html.escape(sentence)
        marked.append(f"<mark>{safe}</mark>" if bad else safe)
        rows.append(f"<li><span>{safe}</span><meter min='0' max='1' value='{p:.2f}'></meter>"
                    f"<b>{p:.2f}</b></li>")
    title = (f"{flagged} of {len(rows)} sentences need checking" if flagged
             else f"No sentences flagged out of {len(rows)}")
    return (f"<div class='sheet'><h3>{title}</h3><p class='answer'>{' '.join(marked)}</p>"
            f"<h4>Risk score per sentence</h4><ul>{''.join(rows)}</ul>"
            "<small>This model misses many unsupported sentences and raises false alarms. "
            "Always verify against the source.</small></div>")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:wght@400;700&display=swap');
.gradio-container{max-width:1100px!important;margin:auto!important}
#head h1{font-family:Literata,serif;margin-bottom:4px}
.sheet{background:#fbfcfe;color:#17233b!important;border-top:4px solid #24408e;padding:20px;border-radius:4px}
.sheet h3,.sheet h4,.sheet p,.sheet li,.sheet span,.sheet b,.sheet small{color:#17233b!important}
.answer{font-family:Literata,serif;font-size:1.15rem;line-height:1.8}
.sheet mark{background:#ffd9d6;color:#17233b!important;text-decoration:underline wavy #c62f2f}
.sheet ul{list-style:none;padding:0}
.sheet li{display:grid;grid-template-columns:1fr 90px 40px;gap:10px;padding:8px 0;margin:0;border-bottom:1px solid #dde3ee}
@media(max-width:600px){.sheet li{grid-template-columns:1fr 40px}.sheet meter{display:none}}
</style>"""

EXAMPLE = ["When is the library open?",
    "The city library is near the central bus stand. It is open from 9 AM to 6 PM on weekdays.\n\n"
    "Members can borrow up to three books at a time. Books must be returned within 14 days.\n\n"
    "The library has a large reading hall with free Wi-Fi.",
    "The library is open from 9 AM to 6 PM on weekdays. It also has a free cafe."]

with gr.Blocks(title="GroundCheck") as demo:
    gr.HTML(CSS + "<div id='head'><h1>GroundCheck</h1>"
            "<p>See which sentences in an AI answer may not come from your source.</p></div>")
    with gr.Row():
        with gr.Column():
            q = gr.Textbox(label="Question")
            d = gr.Textbox(label="Source passages (leave a blank line between them)", lines=8)
            a = gr.Textbox(label="AI answer", lines=4)
            btn = gr.Button("Check answer", variant="primary")
            gr.Examples([EXAMPLE], [q, d, a], label="Try an example")
        with gr.Column():
            out = gr.HTML("<div class='sheet'>Your marked-up answer will appear here.</div>")
    btn.click(check, [q, d, a], out)

demo.launch(share="COLAB_RELEASE_TAG" in os.environ)
