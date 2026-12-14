"""Silero VAD v6's 16 kHz weights from the package's JIT model (what load_silero_vad loads; the ONNX
model is the same network), saved as plain float32 safetensors with tinygrad_model.py's names."""
import sys

import torch
from safetensors.torch import save_file
from silero_vad import load_silero_vad

sd = load_silero_vad(onnx=False).state_dict()
names = {"stft_conv.weight": "_model.stft.forward_basis_buffer", "lstm_cell.weight_ih": "_model.decoder.rnn.weight_ih",
         "lstm_cell.weight_hh": "_model.decoder.rnn.weight_hh", "lstm_cell.bias_ih": "_model.decoder.rnn.bias_ih",
         "lstm_cell.bias_hh": "_model.decoder.rnn.bias_hh", "final_conv.weight": "_model.decoder.decoder.2.weight",
         "final_conv.bias": "_model.decoder.decoder.2.bias"}
for i in range(4):
    for p in ("weight", "bias"):
        names[f"conv{i + 1}.{p}"] = f"_model.encoder.{i}.reparam_conv.{p}"
save_file({k: sd[v].float().contiguous() for k, v in names.items()}, sys.argv[1])
