import csv, difflib, re
import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_REPO = "keaneph/cebuano-shortcut-byt5"   # filled in by make_demo.ipynb

tok = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_REPO).eval()
torch.set_num_threads(2)

with open("dictionary.csv", encoding="utf-8") as f:
    DICT = {r["short"]: r["full"] for r in csv.DictReader(f)}


def by_dictionary(text):
    out = []
    for t in text.split():
        pre, core, suf = re.fullmatch(r"([.,!?]*)(.*?)([.,!?]*)", t).groups()
        out.append(pre + DICT.get(core.lower(), core) + suf)
    return " ".join(out)


def by_model(text):
    enc = tok([text], return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        ids = model.generate(**enc, num_beams=4, max_length=256)
    return tok.decode(ids[0], skip_special_tokens=True)


def marked(src, out):
    """Words in `out` that differ from `src` are tagged so they show in colour."""
    a, b = src.split(), out.split()
    sm = difflib.SequenceMatcher(a=[w.lower() for w in a], b=[w.lower() for w in b])
    spans = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            spans.append((" ".join(b[j1:j2]) + " ", None))
        elif j2 > j1:
            spans.append((" ".join(b[j1:j2]), "gi-ayo"))
            spans.append((" ", None))
    return spans


def run(text):
    text = (text or "").strip()
    if not text:
        return [], [], ""
    m, d = by_model(text), by_dictionary(text)
    n = sum(1 for _, lab in marked(text, m) if lab)
    note = f"{n} ka pulong ang giusab sa model." if n else "Walay giusab ang model."
    return marked(text, m), marked(text, d), note


EXAMPLES = [
    "dli ko kaadto kay naa koy lakaw, txt lng ko",
    "nsa na ka? kaon ta unya",
    "cge2 hinay2 lng ta",
    "grabeee kalamiii sa pagkaon diri",
    "musta na ka? wla ra ko gibuhat ganina",
    "pls ko pag dala sa charger, tnx",
]

CSS = """
.gradio-container {max-width: 860px !important; margin: auto; font-family: 'IBM Plex Sans', Arial, sans-serif;}
#title h1 {font-size: 2rem; margin-bottom: 0;}
#note {color: #6B7680;}
footer {display: none !important;}
"""

with gr.Blocks(css=CSS, title="Cebuano shortcut normalizer",
               theme=gr.themes.Base(primary_hue="orange", neutral_hue="slate")) as demo:
    gr.Markdown("# Cebuano shortcut normalizer", elem_id="title")
    gr.Markdown("Type a Bisaya message the way you'd text it. The model writes the shortened words "
                "out in full and leaves everything else alone. CSC173 class project, MSU-IIT.")
    box = gr.Textbox(label="Your message", lines=2, placeholder="e.g. dli ko kaadto, txt lng ko")
    btn = gr.Button("Normalize", variant="primary")
    note = gr.Markdown(elem_id="note")
    out_m = gr.HighlightedText(label="ByT5 model (fine-tuned)", color_map={"gi-ayo": "#E07A3F"},
                               show_legend=False, combine_adjacent=True)
    out_d = gr.HighlightedText(label="Dictionary lookup, for comparison", color_map={"gi-ayo": "#2F6690"},
                               show_legend=False, combine_adjacent=True)
    gr.Examples(EXAMPLES, inputs=box)
    gr.Markdown("On our real test messages the model fixed about half of the shortcuts. "
                "It can miss forms it never saw, or expand a word the wrong way.", elem_id="note")
    btn.click(run, box, [out_m, out_d, note])
    box.submit(run, box, [out_m, out_d, note])

demo.queue().launch()
