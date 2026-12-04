#!/usr/bin/env python
"""Make an AI Hub w8a16 QDQ graph linkable for HTP v69 (Snapdragon 8 Gen 1).

v69 cannot multiply two 16-bit activations (the link fails: "incorrect Value 69, expected >= 73"),
which attention's q·kᵀ and p·v do. This drops the quantize/dequantize pair after every MatMul whose
inputs are both activations, so those MatMuls run in fp16, and after the reshapes and transposes
that follow one, since the converter carries an encoding back through them onto the MatMul (p·v's
output projection runs in fp16 too). Everything else stays w8a16.

  python v69_attention.py build/onnx_q/temporal_p0/model.onnx build/onnx_q_v69/temporal_p0.onnx

Run in onevoice-ai-challenge with its environment, after `lm_quant.py quantize`; upload the output
folder to AI Hub and compile it as `aihub_phone_build.py` does.
"""

import sys
from collections import defaultdict
from pathlib import Path

import onnx

MOVES = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten"}


def main(src: str, dst: str):
    m = onnx.load(src)
    g = m.graph
    init = {i.name for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)

    def weight(t):  # an initializer or constant, through its quantize and dequantize nodes
        p = prod.get(t)
        if p is None:
            return t in init
        if p.op_type == "Constant":
            return True
        return p.op_type in ("QuantizeLinear", "DequantizeLinear") and weight(p.input[0])

    drop = set()

    def unquantize(t):  # drop the quantize/dequantize pair after t, and after the moves that follow
        (q,) = cons[t]
        assert q.op_type == "QuantizeLinear", (t, q.op_type)
        drop.add(q.name)
        for dq in cons[q.output[0]]:
            assert dq.op_type == "DequantizeLinear", (t, dq.op_type)
            drop.add(dq.name)
            for c in cons[dq.output[0]]:
                for k, x in enumerate(c.input):
                    if x == dq.output[0]:
                        c.input[k] = t
                cons[t].append(c)
        cons[t] = [c for c in cons[t] if c.name not in drop]
        for c in list(cons[t]):
            if c.op_type in MOVES:
                unquantize(c.output[0])

    matmuls = [n for n in g.node if n.op_type == "MatMul" and not any(weight(i) for i in n.input)]
    for n in matmuls:
        unquantize(n.output[0])
    kept = [n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(kept)
    out_dir = Path(dst)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_dir / "model.onnx"), save_as_external_data=True, location="model.data")
    print(f"{dst}: {len(matmuls)} MatMuls in fp16, {len(drop)} nodes dropped")


if __name__ == "__main__":
    main(*sys.argv[1:3])
