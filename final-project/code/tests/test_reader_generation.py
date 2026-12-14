"""The Qwen reader's generation code run for real: a tiny randomly initialised language model (built locally, no
download) stands in for Qwen3-VL, and a small processor stub turns each crop into a token prompt. Everything else is
the reader's own code and the installed transformers: generate(), the live per-answer hook, the log-probabilities,
the out-of-memory split and the reading passes. Skipped where torch/transformers are not installed."""

import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.reader import QwenReader  # noqa: E402

VOCAB, PAD = 32, 0
EOS: list[int] = []  # chosen in make_reader from tokens the model actually produces, so answers end at different steps


class Processor:
    """Turns each image into a short token prompt that depends on its pixels, left-padded like the real one."""

    class tokenizer:  # noqa: N801 - mirrors processor.tokenizer
        pad_token_id = PAD
        padding_side = "left"

    def apply_chat_template(self, messages, **kw):
        seqs = []
        for m in messages:
            img = np.asarray(m[0]["content"][0]["image"])
            seed = int(img.sum()) % 997
            rng = np.random.default_rng(seed)
            seqs.append(list(rng.integers(20, VOCAB, size=3 + seed % 4)))
        width = max(map(len, seqs))
        ids = [[PAD] * (width - len(s)) + s for s in seqs]
        mask = [[0] * (width - len(s)) + [1] * len(s) for s in seqs]
        return transformers.BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids if not (skip_special_tokens and int(i) in (PAD, *EOS)))

    def batch_decode(self, rows, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens) for r in rows]


def make_reader(mode="cw-first", batch=24):
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=VOCAB, n_positions=128, n_embd=32, n_layer=1, n_head=2,
                                  bos_token_id=1, eos_token_id=EOS, pad_token_id=PAD)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    if not EOS:  # pick end tokens that greedy decoding reaches after a few steps on some prompts
        proc = Processor()
        enc = proc.apply_chat_template([[{"content": [{"image": c}]}] for c in crops(12)])
        model.generation_config.eos_token_id = None
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=PAD)
        gen = out[:, enc["input_ids"].shape[1]:]
        firsts = {int(row[k]) for row in gen for k in (2, 4) if int(row[k]) not in (PAD,)}
        EOS.extend(sorted(firsts)[:2])
    model.generation_config.eos_token_id = EOS
    model.generation_config.pad_token_id = PAD
    r = QwenReader.__new__(QwenReader)
    r.model, r.processor, r._torch, r._lock = model, Processor(), torch, threading.Lock()
    r.batch_size, r.max_side, r.max_new_tokens, r.rotation = batch, 64, 12, mode
    return r


def crops(n):  # noqa: D103
    rng = np.random.default_rng(1)
    return [rng.integers(0, 255, size=(80, 20, 3), dtype=np.uint8) for _ in range(n)]


def test_live_rows_match_the_finished_batch():
    """Every answer reported during generation equals what the finished batch returns for it."""
    r = make_reader()
    rgbs = [r._prep(c, 0) for c in crops(10)]
    live = {}
    final = r._generate(rgbs, on_row=lambda j, *a: live.setdefault(j, a))
    assert live, "no answer ended early: the test model should hit an end token for some rows"
    for j, (text, n, lp) in live.items():
        ft, fn, flp = final[j]
        assert text == ft and n == fn and lp == pytest.approx(flp, abs=1e-5)


def test_generate_without_hook_is_unchanged():
    r = make_reader()
    rgbs = [r._prep(c, 0) for c in crops(6)]
    assert r._generate(rgbs) == r._generate(rgbs, on_row=lambda *a: None)


def test_out_of_memory_split_keeps_row_numbers():
    r = make_reader()
    rgbs = [r._prep(c, 0) for c in crops(8)]
    expected = r._generate(rgbs)
    real, calls = r._generate, []

    def flaky(batch, on_row=None):
        calls.append(len(batch))
        if len(batch) > 4:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(batch, on_row)

    r._generate = flaky
    live = {}
    got = r._ask_batch(rgbs, on_row=lambda j, *a: live.setdefault(j, a))
    assert calls[0] == 8 and max(calls[1:]) <= 4
    assert [g[0] for g in got] == [e[0] for e in expected]
    for j, a in live.items():  # row numbers refer to the original batch
        assert a[0] == expected[j][0]


@pytest.mark.parametrize("mode", ["auto", "cw-first", "ccw-first", "both"])
def test_read_batch_end_to_end(mode):
    """The whole read with real generation: each spine reported once, with its final result."""
    r = make_reader(mode, batch=5)
    live = {}
    out = r.read_batch(crops(9), on_result=lambda i, res: live.setdefault(i, []).append(res))
    assert sorted(live) == list(range(9)) and all(len(v) == 1 for v in live.values())
    assert all(live[i][0] == out[i] for i in range(9))


def test_chat_inputs_uses_processor_kwargs_when_available():
    from app.reader import chat_inputs
    seen = {}

    class New:
        def apply_chat_template(self, messages, processor_kwargs=None, **kw):
            seen["new"] = (processor_kwargs, "padding" in kw)

    class Old:
        def apply_chat_template(self, messages, **kw):
            seen["old"] = kw.get("padding")

    chat_inputs(New(), [])
    chat_inputs(Old(), [])
    assert seen["new"] == ({"padding": True}, False) and seen["old"] is True


def test_full_scan_through_the_pipeline_with_the_real_reader(tmp_path):
    """Outlines -> live reading events from real generation -> catalogue -> done, through Pipeline.run."""
    import asyncio
    from app.catalog import FakeCatalog
    from app.config import Settings
    from app.demo import make_demo_shelf
    from app.pipeline import Job, Pipeline
    from app.segment.classical import ClassicalSegmenter
    from app.store import Store

    reader = make_reader("auto", batch=24)
    store = Store(tmp_path / "t.db")
    store.add_photo("p1", "sha", 920, 1012, "classical")
    pipe = Pipeline(Settings(data_dir=tmp_path), store, ClassicalSegmenter(), reader, FakeCatalog())
    img, _ = make_demo_shelf()
    job = Job("p1")

    async def go():
        await pipe.run(job, img)
        return [e async for e in job.stream()]

    events = asyncio.run(go())
    kinds = [e["type"] for e in events]
    assert kinds[0] == "outlines" and kinds[-1] == "done" and "error" not in kinds
    assert kinds.count("reading") >= 2  # auto mode: the probe pass, then the rest of the shelf
    final = store.load_spines("p1")
    assert len(final) == 16 and all(s["status"] != "found" for s in final)
    assert all("t_read_done_ms" in s["metrics"] for s in final)
    assert events[-1]["run"]["read_ms"] >= 0


def test_a_failing_live_hook_never_stops_the_reading():
    """If reporting a finished answer ever fails, the batch still completes with every result."""
    r = make_reader()
    rgbs = [r._prep(c, 0) for c in crops(6)]
    expected = r._generate(rgbs)

    def boom(*a):
        raise RuntimeError("hook broke")

    assert r._generate(rgbs, on_row=boom) == expected
