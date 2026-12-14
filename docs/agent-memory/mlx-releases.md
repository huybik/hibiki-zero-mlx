# MLX releases

Read when shipping, choosing the bits of, or checking an MLX bundle of a model (the Hub's `release/*_mlx_q6`), or the
40k's builds for both runtimes.
Back to [CONTEXT.md](../../CONTEXT.md). Staging and the quantization recipes:
[mlx-inference](mlx-inference.md#model-directories); the Core ML builds: [lm-npu](lm-npu.md#the-3b).

- **The two-way model ships at 6 bits** (2026-11-14): on the gate (GRPO update 600, every FLEURS dev
  row, `--seed 42`; bf16 minus the variant with a paired bootstrap's 95% interval), VI→EN bf16 42.57
  chrF, 6 bits 42.15 (0.41, −0.54 to 1.26), 4 bits 38.56 (4.01, 2.90 to 4.99); EN→VI bf16 37.21, 6
  bits 37.50 (−0.29, −1.07 to 0.54). Those ran with file mode stopping at any EOS, as training's
  evaluation does; rerunning the rows with an early EOS under the current rule gives VI→EN 42.76 /
  42.22 and EN→VI 37.34 / 37.66 for bf16 / 6 bits. Upstream's 3B stays at 4 bits: 6 is unmeasured
  on its languages.
- **The shipping bundle** is GRPO update 1,400 at 6 bits ([grpo](grpo.md#running)), staged from the
  recovery repo's `grpo_twoway/best/best_step001400.safetensors` with `convert_mlx.py --bits 6` and
  the vi6k tokenizer (3.28 GB). On the six long files, two seeds each (2026-11-14), every run
  translated to the end, its last word within ~4 s of the source's: VI→EN mean chrF 52.6 against
  update 600's 48.7, EN→VI 46.9 against 45.8. It ends with an EOS less often (3 of 12 runs, none on
  the EN→VI files, against update 600's 9 of 12, as GRPO's EOS share fell), so file mode more often
  runs the whole 20 s tail. The recovery repo's `release/twoway_grpo1400_mlx_q6/` holds this bundle
  ready to run (3.3 GB with Mimi and `mimi-decoder.mlmodelc`). On OneVoice (2026-11-14; 100 VI→EN
  and 100 EN→VI short conversational clips, 2–13 s at 16 kHz, from a Google Drive folder the user
  shared; the gate, `--seed 42`): VI→EN chrF 46.3, BLEU 23.6, 72 rows ended; EN→VI chrF 32.2, BLEU
  11.7, 79 ended, 18 rows in English ([two-way](two-way.md#wrong-language)), the other 81 at chrF 37.9. 26–28
  ms a frame on the M4 Pro (~3x real time).
- **The release** (user, 2026-11-14: "upload the full f32 bundle, so he can run it and use it to
  optimize for qualcomm device"): the recovery repo's `release/twoway_grpo1400/` holds update
  1,400 as `model.safetensors` (fp32), a `config.json` naming its files, the vi6k tokenizer, Mimi
  and a model card (results, MLX and moshi loading, porting notes, the licence's research-only use).
  It is the one public place the vi6k tokenizer is; the folder alone stages or loads the model.
  Beside it, `release/twoway_grpo1400_mlx_q6/` is the 6-bit bundle as staged and checked on the Mac
  (with a short card): `inference/translate/main.py --model <it>` runs it, nothing to stage.
- **The 40k builds** (user, 2026-12-12: "core ml 6 + mlx 6"): `release/upstream40k_grpo1800_mlx_q6/` is
  `release/40k` (GRPO update 1,800, [upstream-sft](upstream-sft.md#grpo)) at `--bits 6` with Mimi and
  `mimi-decoder.mlmodelc` (3.28 GB of weights, `direction.weight` bf16 [2, 2048]). Its Core ML twin
  `release/upstream40k_grpo1800_coreml6/` is the bf16 staging through `export_lm_coreml.py --bits 6` (32 min, peak
  8.9 GB), shaped as the two-way build ([lm-npu](lm-npu.md#the-3b)) plus `lm-direction.bin`, 3.20 GB. Gate, the first 20 FLEURS dev rows each way, seed 42, each row's direction, chrF /
  BLEU / EOS / median end offset / speaker_sim / HNR: VI→EN 53.45 / 20.03 / 20 of 20 / 2.0 s / 0.54 / 7.3 dB,
  EN→VI 48.67 / 28.47 / 20 of 20 / 0.9 s / 0.30 / 8.2 dB (`twoway_grpo1400_mlx_q6` on these rows: chrF 48.60 /
  38.06). Core ML through `swift_gate.py --direction` (the Swift CLI, the M4 Pro's Neural Engine): VI→EN 53.42 /
  19.57 / 20 of 20 / – / 0.51 / 8.3 dB, EN→VI 48.97 / 28.62 / 20 of 20 / – / 0.25 / 9.2 dB, the CLI's trunk ~23 and
  depformer ~13 ms a frame. In Speech Live on the M4 Pro: MLX 26–29 ms a frame, Core ML 49. Records:
  `/Volumes/data/hibiki-zero-evals/mac/upstream40k-grpo1800-2026-12-12/`.
- **Where 4 bits loses:** teacher-forced on bf16's sampled tokens (12 FLEURS dev clips both ways,
  1,788 frames; scratch script), the mean KL from bf16's sampling distribution (logits / 0.8), text
  / codebooks: the 4-bit recipe 0.057 / 0.17; 8 bits g64 on the main transformer and 4 on the
  depformer 0.0007 / 0.085; 4 on the main and 8 on the depformer 0.057 / 0.096; 5 bits g32 0.018 /
  0.043; 6 bits g64 0.0055 / 0.018; 8 bits g64 throughout (4.09 GB) 0.0008 / 0.004. The main
  transformer's 4-bit linears carry all of the text's loss; both halves carry the codebooks'.
