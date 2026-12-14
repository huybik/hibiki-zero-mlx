#!/usr/bin/env python
"""Write a model's host/model.json for the app's engine (engine.h's Config): the constants in the
hz_config.h that onevoice-ai-challenge's scripts/export_phone_host.py writes beside the host files,
the audio codes it speaks (8, or 16 with depformer_s8_16), and which process runs which graph (the
first process is the app's own and runs Mimi).

  python model_json.py snapdragon/hz_config.h build/phone/host/model.json --out-k 16 \
      --process mimi_encoder_cb16 mimi_decoder_cb16 temporal_p0 temporal_p1 \
      --process temporal_p2 temporal_p3 temporal_p4 \
      --process depformer_s0_4 depformer_s4_8 depformer_s8_16
"""

import argparse
import json
import re

# Mimi's streaming step, which engine.h holds as constants: the same codec for every model.
MIMI = {"FRAME": 1920, "MIMI_STEPS": 2, "MIMI_LAYERS": 8, "MIMI_HEADS": 8, "MIMI_HEAD_DIM": 64,
        "MIMI_CONTEXT": 250, "MIMI_WINDOW": 249}


def constants(header: str) -> dict:
    """NAME = value pairs of the header's constexpr lines; arrays as lists."""
    out = {}
    for name, value in re.findall(r"(\w+)(?:\[[^\]]*\])?\s*=\s*(\{[^}]*\}|-?[\d.]+f?)", header):
        if value.startswith("{"):
            out[name] = [int(v) for v in value.strip("{}").split(",")]
        else:
            v = value.rstrip("f")
            out[name] = float(v) if "." in v else int(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("header")
    ap.add_argument("out")
    ap.add_argument("--out-k", type=int, choices=[8, 16], default=8)
    ap.add_argument("--process", nargs="+", action="append", required=True, help="the graphs one process runs")
    args = ap.parse_args()
    c = constants(open(args.header).read())
    for k, v in MIMI.items():
        assert c[k] == v, f"{k} = {c[k]}, engine.h has {v}"
    assert c["ENC_CODEBOOKS"] == c["N_SRC"], "the encoder must give every source codebook"
    assert len(c["PART_LAYERS"]) == c["NUM_PARTS"] and len(c["DELAYS"]) == c["N_Q"] + 1
    assert args.out_k <= c["DEP_Q"], f"the model speaks {c['DEP_Q']} codes"
    spec = {
        "n_q": c["N_Q"], "dep_q": c["DEP_Q"], "n_src": c["N_SRC"], "out_k": args.out_k, "card": c["CARD"],
        "text_card": c["TEXT_CARD"], "dim": c["DIM"], "dep_dim": c["DEP_DIM"], "kv_heads": c["KV_HEADS"],
        "head_dim": c["HEAD_DIM"], "context": c["CONTEXT"], "dep_layers": c["DEP_LAYERS"],
        "max_period": c["MAX_PERIOD"], "mask_value": c["MASK_VALUE"], "temp_text": c["TEMP_TEXT"],
        "top_k": c["TOP_K"], "top_k_text": c["TOP_K_TEXT"], "delays": c["DELAYS"], "part_layers": c["PART_LAYERS"],
        "processes": args.process,
    }
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)
    print(f"wrote {args.out}: {len(args.process)} processes")


if __name__ == "__main__":
    main()
