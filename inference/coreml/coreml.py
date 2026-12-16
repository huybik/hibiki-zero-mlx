"""The Core ML conversion the export tools share (`export_mimi_coreml`, `export_lm_coreml`): a
fixed-shape PyTorch module traced and converted to an fp16 ML program for the Neural Engine, its
weights palettized, and the model saved compiled."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch


def convert(module: torch.nn.Module, inputs: dict[str, tuple[tuple[int, ...], type]],
            outputs: list[str], states: dict[str, tuple[int, ...]] | None = None) -> ct.models.MLModel:
    """`module` traced on zero inputs of the given shapes and dtypes (np.float16 inputs trace in
    float32) and converted to an fp16 ML program for the CPU and Neural Engine (iOS 18); each of
    `states` is an fp16 buffer of the module's, kept by Core ML between calls."""
    examples = []
    for shape, dtype in inputs.values():
        examples.append(torch.zeros(shape, dtype=torch.int32 if dtype is np.int32 else torch.float32))
    traced = torch.jit.trace(module.eval(), tuple(examples))
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=s, dtype=d) for n, (s, d) in inputs.items()],
        outputs=[ct.TensorType(name=n) for n in outputs],
        states=[ct.StateType(wrapped_type=ct.TensorType(shape=s, dtype=np.float16), name=n)
                for n, s in (states or {}).items()],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS18,
    )


def save_compiled(model: ct.models.MLModel, path: Path) -> None:
    """Compiles `model` to `path` (an .mlmodelc), replacing what is there only once it compiled.
    Compiled here, so the app loads it without compiling a copy into its temporary folder."""
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / path.with_suffix(".mlpackage").name
        model.save(str(package))
        compiled = ct.models.utils.compile_model(str(package), str(Path(tmp) / path.name))
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)
        shutil.move(compiled, path)
    print(path)


# The SwiGLU feed-forward weights as lm_step's buffers name them (`training.core.model.palettize.FFN`'s), the trunk's
# `transformer_layers_N_gating_linear_in_weight` and a depformer slice's `sK_layers_N_gating_linear_in_weight`.
FFN_WEIGHT = re.compile(r".*gating_linear_(in|out)_weight.*")


def palettize(model: ct.models.MLModel, bits: int, ffn_bits: int | None = None) -> ct.models.MLModel:
    """`model`'s weights palettized to `bits` bits, its feed-forward ones (`FFN_WEIGHT`) to `ffn_bits` if given:
    k-means, one table per 16 output channels (a weight of 65,536 elements or fewer stays as it is). Prints how many
    of them its tables give back exactly: all, for a model trained against these tables and snapped onto them
    (`training.student.snap`), so its export checks itself; else the largest change."""
    def config(nbits: int) -> cto.OpPalettizerConfig:
        return cto.OpPalettizerConfig(nbits=nbits, mode="kmeans", granularity="per_grouped_channel",
                                      group_size=16, weight_threshold=1 << 16)
    consts = _operations(model, "const")
    by_name = {} if ffn_bits is None else {
        const.name: config(ffn_bits) for const in consts if FFN_WEIGHT.fullmatch(const.name)}
    if ffn_bits is not None and not by_name:
        raise ValueError("--ffn-bits: no feed-forward weight in this model")
    palettized = cto.palettize_weights(
        model, cto.OptimizationConfig(global_config=config(bits), op_name_configs=by_name))
    weights = {const.outputs[0].name: const.outputs[0].val for const in consts}
    tables = _operations(palettized, "constexpr_lut_to_dense")
    exact, change, at = 0, 0.0, {}
    for table in tables:
        weight = weights[table.outputs[0].name.removesuffix("_palettized")]
        lut = table.inputs["lut"].val
        at[lut.shape[-2].bit_length() - 1] = at.get(lut.shape[-2].bit_length() - 1, 0) + 1
        dense = table.materialized_val_inference()
        if np.array_equal(dense, weight):
            exact += 1
        else:
            change = max(change, float(np.abs(dense.astype(np.float32) - weight.astype(np.float32)).max()))
    counts = ", ".join(f"{n} at {b} bits" for b, n in sorted(at.items(), reverse=True))
    print(f"palettized {len(tables)} weights ({counts}): {exact} exact"
          + (f", the largest change {change:.3g}" if exact < len(tables) else ""))
    return palettized


def _operations(model: ct.models.MLModel, op_type: str) -> list:
    """The ML program's operations of `op_type`."""
    return [op for op in model._mil_program.functions["main"].operations if op.op_type == op_type]
