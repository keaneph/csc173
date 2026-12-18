
import csv, difflib, re, torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
DEV = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("keaneph/cebuano-shortcut-byt5")
model = AutoModelForSeq2SeqLM.from_pretrained("keaneph/cebuano-shortcut-byt5").to(DEV).eval()
ntok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="ceb_Latn")
nmt = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(DEV).eval()
DICT = {r["short"]: r["full"] for r in csv.DictReader(open("dictionary.csv", encoding="utf-8"))}

def dictionary(text):
    out = []
    for t in text.split():
        pre, core, suf = re.fullmatch(r"([.,!?]*)(.*?)([.,!?]*)", t).groups()
        out.append(pre + DICT.get(core.lower(), core) + suf)
    return " ".join(out)

def byt5(text):
    enc = tok([text], return_tensors="pt", truncation=True, max_length=256).to(DEV)
    with torch.no_grad():
        ids = model.generate(**enc, num_beams=4, max_new_tokens=enc.input_ids.shape[1] + 32)
    return tok.decode(ids[0], skip_special_tokens=True).strip()

def translate(text, tgt):
    enc = ntok([text], return_tensors="pt", truncation=True, max_length=200).to(DEV)
    with torch.no_grad():
        ids = nmt.generate(**enc, forced_bos_token_id=ntok.convert_tokens_to_ids(tgt), num_beams=4, max_new_tokens=128)
    return ntok.decode(ids[0], skip_special_tokens=True)

def marked(src, out):
    a, b = src.split(), out.split()
    sm = difflib.SequenceMatcher(a=[w.lower() for w in a], b=[w.lower() for w in b])
    spans = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal": spans.append((" ".join(b[j1:j2]) + " ", None))
        elif j2 > j1: spans += [(" ".join(b[j1:j2]), "changed"), (" ", None)]
    return spans

def run(text):
    text = (text or "").strip()
    if not text: return [], "", "", "", ""
    norm = byt5(dictionary(text))
    return (marked(text, norm), translate(text, "jpn_Jpan"), translate(norm, "jpn_Jpan"),
            translate(text, "eng_Latn"), translate(norm, "eng_Latn"))

EX = ["dli ko kaadto kay naa koy lakaw, txt lng ko", "nsa na ka? kaon ta unya", "grabeee kalamiii sa pagkaon diri",
      "salamat kaayo sa tanan, ingat mo", "cge2 hinay2 lng ta"]
CSS = ".gradio-container{max-width:960px!important;margin:auto} footer{display:none!important}"
with gr.Blocks(css=CSS, title="Cebuano shortcut normalizer", theme=gr.themes.Base(primary_hue="red", neutral_hue="slate")) as demo:
    gr.Markdown("# Cebuano shortcut normalizer\n### セブアノ語の略語を元の形に戻す")
    gr.Markdown("Type a Bisaya message the way you would text it. 普段どおりに打ったビサヤ語のメッセージを入力してください。")
    box = gr.Textbox(label="Message / メッセージ", lines=2)
    btn = gr.Button("Normalize and translate / 正規化して翻訳", variant="primary")
    out = gr.HighlightedText(label="Normalized / 正規化後", color_map={"changed": "#D30844"}, show_legend=False, combine_adjacent=True)
    with gr.Row():
        ja_raw = gr.Textbox(label="Japanese, without normalization / 正規化なしの翻訳")
        ja_norm = gr.Textbox(label="Japanese, after normalization / 正規化後の翻訳")
    with gr.Row():
        en_raw = gr.Textbox(label="English, without normalization")
        en_norm = gr.Textbox(label="English, after normalization")
    gr.Examples(EX, inputs=box)
    gr.Markdown("Normalizer: ByT5-small fine-tuned on synthetic and 40 real messages, with a dictionary first. Translator: Meta NLLB-200 (research use). CSC173, MSU-IIT.")
    for trig in (btn.click, box.submit):
        trig(run, box, [out, ja_raw, ja_norm, en_raw, en_norm])
demo.queue().launch(share=True)
