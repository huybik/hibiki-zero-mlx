#!/usr/bin/env python
"""Make an AI Hub w8a16 QDQ graph linkable for HTP v69 (Snapdragon 8 Gen 1).

v69 cannot multiply two 16-bit activations (the link fails: "incorrect Value 69, expected >= 73"),
which attention's q·kᵀ and p·v do. This drops the quantize/dequantize pair after every MatMul whose
inputs are both activations, so those MatMuls run in fp16, and after the reshapes and transposes
that follow one, since the converter carries an encoding back through them onto the MatMul. The op
that then takes a float input (p·v's output projection) gets its float weight straight from the
initializer: through its quantize/dequantize pair the converter makes the weight a graph input.
Everything else stays w8a16.

  python v69_attention.py build/onnx_q/temporal_p0/model.onnx build/onnx_q_v69/temporal_p0.onnx

Run in onevoice-ai-challenge with its environment, after `lm_quant.py quantize`; upload the output
folder to AI Hub and compile it as `aihub_phone_build.py` does.
"""

import sys
from collections import defaultdict
from pathlib import Path

import onnx

MOVES = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten"}
QDQ = {"QuantizeLinear", "DequantizeLinear"}


def main(src: str, dst: str):
    m = onnx.load(src)
    g = m.graph
    nodes = list(g.node)  # node identity below is these objects'
    init = {i.name for i in g.initializer}
    outputs = {o.name for o in g.output}
    prod = {o: n for n in nodes for o in n.output}
    cons = defaultdict(list)
    for n in nodes:
        for i in n.input:
            cons[i].append(n)

    def weight(t):  # an initializer or constant, through its quantize and dequantize nodes
        p = prod.get(t)
        if p is None:
            return t in init
        return p.op_type == "Constant" or (p.op_type in QDQ and weight(p.input[0]))

    def rewire(c, old, new):
        for k, x in enumerate(c.input):
            if x == old:
                c.input[k] = new
        cons[new].append(c)

    drop = set()  # id() of dropped nodes

    def unquantize(t):  # drop the quantize/dequantize pair after t, and after the moves that follow
        (q,) = cons[t]
        assert q.op_type == "QuantizeLinear", (t, q.op_type)
        drop.add(id(q))
        for dq in cons[q.output[0]]:
            assert dq.op_type == "DequantizeLinear", (t, dq.op_type)
            drop.add(id(dq))
            for c in cons[dq.output[0]]:
                rewire(c, dq.output[0], t)
        cons[t] = [c for c in cons[t] if id(c) not in drop]
        for c in list(cons[t]):
            if c.op_type in MOVES:
                unquantize(c.output[0])
            else:  # a float input: its weights in float too
                for x in list(c.input):
                    p = prod.get(x)
                    if p is not None and p.op_type == "DequantizeLinear" and weight(x):
                        source = prod.get(p.input[0])
                        if source is not None and source.op_type == "QuantizeLinear":  # a float weight
                            rewire(c, x, source.input[0])

    matmuls = [n for n in nodes if n.op_type == "MatMul" and not any(weight(i) for i in n.input)]
    for n in matmuls:
        unquantize(n.output[0])
    # quantize/dequantize nodes nothing reads any more
    while True:
        used = {i for n in nodes if id(n) not in drop for i in n.input} | outputs
        dead = [n for n in nodes if id(n) not in drop and n.op_type in QDQ and not any(o in used for o in n.output)]
        if not dead:
            break
        drop.update(id(n) for n in dead)
    del g.node[:]
    g.node.extend(n for n in nodes if id(n) not in drop)
    read = {i for n in g.node for i in n.input} | outputs
    kept = [i for i in g.initializer if i.name in read]  # the dropped nodes' scales and zero points go
    del g.initializer[:]
    g.initializer.extend(kept)
    out_dir = Path(dst)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_dir / "model.onnx"), save_as_external_data=True, location="model.data")
    print(f"{dst}: {len(matmuls)} MatMuls in fp16, {len(drop)} nodes dropped")


if __name__ == "__main__":
    main(*sys.argv[1:3])
