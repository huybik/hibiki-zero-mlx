#!/usr/bin/env python
"""Choose the 4-bit weight ranges of an AI Hub w4a16 QDQ graph by output error instead of by extremes.

AI Hub's quantize job sets each output channel's 4-bit scale so the channel's largest weight fits
(min_max); one outlier then leaves the other weights a few of the 16 levels, and the student's
4-bit translation came out garbled. This tries scales from the min_max one down to a third of it,
per channel, and keeps the one with the least error in the MatMul's output: each weight row's
squared error weighted by the mean square of its input on the calibration inputs (plain weight
error clipped the weights that meet the model's few large activations, and was worse than min_max).

The QDQ graph holds its weights already rounded to AI Hub's levels, so the weights and the inputs
come from the exported fp32 graph (same initializer names; AI Hub gives each use of a shared
weight its own copy, `<name>_copy_<i>`, which takes the weight's ranges). The graph is otherwise unchanged; the
compile quantizes the weights with the new scales.

  python w4_ranges.py build/onnx_q4/temporal_p0/model.onnx build/onnx/temporal_p0.onnx \
      build/calib/calib_temporal_p0.npz build/onnx_q4_ranges/temporal_p0
"""

import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

SHRINK = np.linspace(1.0, 0.35, 27)  # candidate scales, as fractions of the min_max one


def input_power(fp32: onnx.ModelProto, calib: str, weights: set[str]) -> dict[str, np.ndarray]:
    """Each weight's input, mean square per input channel, over the calibration inputs."""
    uses = defaultdict(list)  # weight -> the activations it multiplies
    for n in fp32.graph.node:
        if n.op_type == "MatMul" and n.input[1] in weights:
            uses[n.input[1]].append(n.input[0])
    acts = sorted({a for v in uses.values() for a in v})
    outputs = {o.name for o in fp32.graph.output}
    fp32.graph.output.extend(helper.make_tensor_value_info(a, TensorProto.FLOAT, None) for a in acts if a not in outputs)
    data = np.load(calib)
    with tempfile.TemporaryDirectory() as tmp:
        onnx.save(fp32, f"{tmp}/model.onnx", save_as_external_data=True, location="model.data")
        s = ort.InferenceSession(f"{tmp}/model.onnx", providers=["CPUExecutionProvider"])
        names = [i.name for i in s.get_inputs()]
        power = {a: 0.0 for a in acts}
        n = data[names[0]].shape[0]
        for i in range(n):
            out = s.run(acts, {k: data[k][i] for k in names})
            for a, x in zip(acts, out):
                power[a] = power[a] + (x.reshape(-1, x.shape[-1]).astype(np.float64) ** 2).mean(0) / n
    return {w: sum(power[a] for a in v) for w, v in uses.items()}


def best_scale(w: np.ndarray, scale: np.ndarray, power: np.ndarray) -> np.ndarray:
    """w [in, out], scale [out], power [in]."""
    best, err = scale.astype(np.float32), np.full(scale.shape, np.inf)
    p = power[:, None]
    for f in SHRINK:
        s = scale * f
        e = ((w - np.clip(np.round(w / s), -8, 7) * s) ** 2 * p).sum(0)
        better = e < err
        best, err = np.where(better, s, best), np.where(better, e, err)
    return best


def main(src: str, fp32_path: str, calib: str, dst: str):
    m = onnx.load(src)
    init = {i.name: i for i in m.graph.initializer}
    quant = {}  # weight -> its QuantizeLinear
    for n in m.graph.node:
        if (n.op_type == "QuantizeLinear" and len(n.input) == 3 and n.input[0] in init and n.input[2] in init
                and init[n.input[2]].data_type == TensorProto.INT4):
            quant[n.input[0]] = n
    source = {name: re.sub(r"_copy_\d+$", "", name) for name in quant}
    fp32 = onnx.load(fp32_path)
    exported = {i.name: numpy_helper.to_array(i) for i in fp32.graph.initializer if i.name in source.values()}
    power = input_power(fp32, calib, set(source.values()))
    for name, n in quant.items():
        axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
        w = exported[source[name]]
        assert w.ndim == 2 and axis == 1 and w.shape == tuple(init[name].dims), f"{name}: not a MatMul's [in, out] weight"
        assert not numpy_helper.to_array(init[n.input[2]]).any(), f"{name}: 4-bit weights with a zero point"
        scale = numpy_helper.to_array(init[n.input[1]])
        init[name].CopyFrom(numpy_helper.from_array(w, name))
        init[n.input[1]].CopyFrom(numpy_helper.from_array(best_scale(w, scale, power[source[name]]).astype(scale.dtype), n.input[1]))
    out = Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out / "model.onnx"), save_as_external_data=True, location="model.data")
    print(f"{dst}: {len(quant)} weights' 4-bit ranges by least output error")


if __name__ == "__main__":
    main(*sys.argv[1:5])
