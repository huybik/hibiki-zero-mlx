#!/usr/bin/env python
"""Build a model's graphs for the Snapdragon 8 Gen 1 (HTP v69) on AI Hub's Galaxy S22, as the app
loads them: QNN context binaries wrapped in ONNX, linked with QAIRT 2.50 (the app's qnn-runtime).

Runs in an onevoice-ai-challenge tree after its export and calibration (scripts/README.md: the
graphs in build/onnx, their calibration in build/calib), with that tree's environment:

  cd onevoice-ai-challenge && .venv/bin/python ../build_8gen1.py \
      mimi_encoder_cb8 mimi_decoder_cb8 temporal_p0 temporal_p1 depformer_s0_4 depformer_s4_8 --bits 8 4

LM graphs: quantized on AI Hub (8- or 4-bit weights, 16-bit activations, min_max ranges as
lm_quant.py; then 4-bit weight ranges by output error, w4_ranges.py), attention's activation products moved to fp16 (v69_attention.py), compiled, linked and
wrapped. Mimi graphs (mimi_*): fp16. Uploads that stall are retried; job IDs go to the tree's
build/aihub/state.json, so a rerun picks up where it stopped. Graphs land in
build/phone_8gen1/{w8,w4,fp16}/<graph>/ (fp16: Mimi).
"""

import argparse
import json
import subprocess
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import qai_hub as hub

HERE = Path(__file__).resolve().parent
DEVICE = hub.Device("Samsung Galaxy S22 (Family)")
QAIRT = "--qairt_version 2.50"
STATE = Path("build/aihub/state.json")
lock = threading.Lock()  # the state file
uploading = threading.Lock()  # one upload at a time; quantize and compile run side by side
editing = threading.Lock()  # one graph in memory at a time


def load_state() -> dict:
    with lock:
        return json.loads(STATE.read_text()) if STATE.exists() else {}


def update(*keys, value):
    """state[keys...] = value, saved."""
    with lock:
        s = json.loads(STATE.read_text()) if STATE.exists() else {}
        d = s
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(s, indent=1))


def upload(what: str, code: str, size: int) -> str:
    """Run an upload in its own process, again when it stalls (AI Hub uploads stall near 1 GB at times)."""
    timeout = 180 + size / 2e6  # at least 2 MB/s
    with uploading:
        return _upload(what, code, timeout)


def _upload(what: str, code: str, timeout: float) -> str:
    for attempt in range(1, 7):
        try:
            r = subprocess.run(["nice", "-n", "19", sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0:
                return r.stdout.strip().splitlines()[-1]
            print(f"{what}: upload try {attempt} failed: {r.stderr.strip().splitlines()[-1:]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"{what}: upload try {attempt} stalled", flush=True)
    raise RuntimeError(f"{what}: upload failed")


def model_id(g: str) -> str:
    """The exported graph on AI Hub."""
    if g not in load_state().get("models", {}):
        path = Path("build/onnx") / f"{g}.onnx"
        mid = upload(g, f"import qai_hub as hub; print(hub.upload_model({str(path)!r}, name='hz-{g}').model_id)", path.stat().st_size)
        update("models", g, value=mid)
    return load_state()["models"][g]


def dataset_id(g: str) -> str:
    """The graph's calibration inputs on AI Hub."""
    if "dataset" not in load_state().get("quant", {}).get(g, {}):
        path = Path("build/calib") / f"calib_{g}.npz"
        code = ("import numpy as np, qai_hub as hub; d = np.load(%r); "
                "print(hub.upload_dataset({k: list(d[k]) for k in d.files}, name='hz-calib-%s').dataset_id)") % (str(path), g)
        update("quant", g, "dataset", value=upload(f"{g} calibration", code, path.stat().st_size))
    return load_state()["quant"][g]["dataset"]


def unzip(job, dest: Path, keep=lambda name: True):
    dest.mkdir(parents=True, exist_ok=True)
    p = Path(job.download_target_model(str(dest / "download")))
    with zipfile.ZipFile(p) as zf:
        for m in zf.namelist():
            if not m.endswith("/") and keep(m):
                (dest / Path(m).name).write_bytes(zf.read(m))
    p.unlink()


def wait(job, what):
    st = job.wait()
    if not st.success:
        raise RuntimeError(f"{what}: {job.job_id} {st.message}")
    return job


def quantized(g: str, bits: int) -> Path:
    """The graph's QDQ ONNX (lm_quant.py's for 8 bits)."""
    out = Path("build/onnx_q" if bits == 8 else f"build/onnx_q{bits}") / g / "model.onnx"
    if out.exists():
        return out
    key = "job" if bits == 8 else f"job{bits}"
    if key not in load_state().get("quant", {}).get(g, {}):
        job = hub.submit_quantize_job(model=hub.get_model(model_id(g)), calibration_data=hub.get_dataset(dataset_id(g)),
                                      weights_dtype=hub.QuantizeDtype.INT8 if bits == 8 else hub.QuantizeDtype.INT4,
                                      activations_dtype=hub.QuantizeDtype.INT16, name=f"hz-q{bits}-{g}",
                                      options="--range_scheme min_max")
        update("quant", g, key, value=job.job_id)
    job = wait(hub.get_job(load_state()["quant"][g][key]), f"{g} quantize")
    unzip(job, out.parent, lambda m: m.endswith(("model.onnx", "model.data")))
    return out


def kind(g: str, bits: int) -> str:
    return "fp16" if g.startswith("mimi_") else f"w{bits}"


def build(g: str, bits: int, uploaded: str):
    key = f"8gen1|{kind(g, bits)}"
    jobs = load_state().get(key, {}).get(g, {})
    if "wrap" not in jobs:
        if g.startswith("mimi_"):
            opts = f"--truncate_64bit_tensors --qnn_options default_graph_htp_precision=FLOAT16 --target_runtime qnn_dlc {QAIRT}"
        else:
            opts = f"--truncate_64bit_tensors --target_runtime qnn_dlc {QAIRT}"
        c = wait(hub.submit_compile_job(hub.get_model(uploaded), DEVICE, name=f"hz-8gen1-{g}", options=opts), f"{g} compile")
        link = wait(hub.submit_link_job(c.get_target_model(), DEVICE, name=f"hz-8gen1-{g}", options=QAIRT), f"{g} link")
        wrap = hub.submit_compile_job(link.get_target_model(), DEVICE, name=f"hz-8gen1-{g}")
        jobs = {"compile": c.job_id, "link": link.job_id, "wrap": wrap.job_id}
        update(key, g, value=jobs)
    wrap = wait(hub.get_job(jobs["wrap"]), f"{g} wrap")
    dest = Path("build/phone_8gen1") / kind(g, bits) / g
    for f in dest.glob("*"):
        f.unlink()
    unzip(wrap, dest)
    print(f"built {g}: {', '.join(f'{f.name} {f.stat().st_size / 1e6:.0f} MB' for f in sorted(dest.iterdir()))}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", choices=[8, 4], default=[8], help="LM weight bits")
    ap.add_argument("graphs", nargs="+")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from v69_attention import main as v69
    from w4_ranges import main as w4_ranges

    def ready(g, bits):  # the graph to compile, on AI Hub
        if g.startswith("mimi_"):
            return model_id(g)
        key = f"v69|w{bits}"
        if g not in load_state().get(key, {}):
            src = Path(f"build/onnx_q{'' if bits == 8 else bits}_v69") / f"{g}.onnx"
            qdq = quantized(g, bits)
            with editing:
                if bits == 4:
                    ranged = Path("build/onnx_q4_ranges") / g / "model.onnx"
                    if not ranged.exists():
                        w4_ranges(str(qdq), f"build/onnx/{g}.onnx", f"build/calib/calib_{g}.npz", str(ranged.parent))
                    qdq = ranged
                if not src.exists():
                    v69(str(qdq), str(src))
            size = sum(f.stat().st_size for f in src.iterdir())
            update(key, g, value=upload(g, f"import qai_hub as hub; print(hub.upload_model({str(src)!r}, name='hz-v69-w{bits}-{g}').model_id)", size))
        return load_state()[key][g]

    def run(g, bits):
        try:
            build(g, bits, ready(g, bits))
            return None
        except Exception as e:
            print(f"FAILED {kind(g, bits)} {g}: {e}", flush=True)
            return g

    todo = {(g, bits if not g.startswith("mimi_") else 0) for g in args.graphs for bits in args.bits}
    with ThreadPoolExecutor(len(todo)) as ex:
        failed = [g for g in ex.map(lambda t: run(*t), sorted(todo)) if g]
    print("BUILD_8GEN1_FAILED" if failed else "BUILD_8GEN1_DONE", flush=True)


if __name__ == "__main__":
    main()
