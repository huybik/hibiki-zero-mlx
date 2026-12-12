# The 40k phone student

Read when touching `box.py`'s `STUDENT_40K`, `STUDENT_STAGE1` or `student_40k*` runs, the recovery repo's
`student_slices14_40k/`, or running, scoring or shipping the clean-start phone student of the 40k teacher. Back to
[CONTEXT.md](../../CONTEXT.md) · [Start](#start) · [Stage 1](#stage-1) · [Not yet](#not-yet). The plan:
[04_phone_student](../upstream_3b_plan/04_phone_student.md#3-clean-start-training-recipe-stages-13); the slices'
design and speed: [student-slices](student-slices.md); what every student shares: [phone-student](phone-student.md);
Colab: [cloud-sft](cloud-sft.md#colab).

## Start

The teacher is `release/40k/` of the recovery repo (user, 2026-12-12: "name this check point model 40k"): `grpo_40k`'s
update 1,800 ([cloud-sft](cloud-sft.md#runs)), fp32, its config the direction toggle's
(`upstream_3b_vi6k_direction`'s, naming `model.safetensors`), with the tokenizer, Mimi and a card.

The student is cut from it on the Mac before any training, so its trunk, its slices and its delays are all the
teacher's:

```bash
python -m training.student.cut --weight weights/release/40k/model.safetensors \
    --config-path weights/release/40k/config.json --num-layers 14 --codebooks 16 --out-dir weights/student_tmp_heads14
python -m training.student.slices --weight weights/student_tmp_heads14/model.safetensors \
    --config-path weights/student_tmp_heads14/config.json --dim 1024 --num-heads 16 --layers 3 --parallel 8 \
    --audio-from weights/release/40k/model.safetensors --audio-layers 0,2,5 --out-dir weights/student_slices14_40k
```

- The release's config is the toggle's: `cut.py` and `slices.py` name their own weight and tokenizer, so the
  student keeps the `direction` table.
- Cut 2026-12-12 (8 s, then 80 s at 11 GB of RAM): main layers 0, 2, 4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 25, 27,
  16 codebooks a stream, delays `[0, 0, 2 × 15]` each stream; 288 tensors, **1.783B parameters** in fp32 (571.4M in
  the 9 slices), 7.1 GB.
- Checked before training, as the plan asks: the config's `direction` table (`direction.toggled`), all 288 tensors
  loaded strictly at the file's shapes, and one CPU forward of 12 frames under each direction: finite logits, the
  two directions' text logits apart (max 3.16). On the Mac's conda torch that forward loads a second libomp: run it
  with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`.
- `student_slices14_40k/{config.json,model.safetensors}` are in the recovery repo, where `box.py`'s `fetch_start`
  gets them; `student_tmp_heads14` is deleted.

## Stage 1

`box.py`'s `STUDENT_STAGE1`: the whole student distilled from the 40k teacher (KL, `--teacher-weight
weights/release/40k/model.safetensors --teacher-config` the toggle's) on Tier 1 and its repeat rows
(`DATA_40K + REPEAT_40K`, rooms in half the streams), `--first-codebook-weight 10 --acoustic-ar-weight 3`,
validated on `box.EVALS`. On Colab's A100 (40 GB, bf16 only): `--bf16-adamw`, 8,192-frame updates and `--park-states`.
On the RTX 5090 the narrow slices' joint stage peaked at 25.9 GiB at 12,288 frames in bf16, and the wide slices
added ~11 GiB frozen ([student-slices](student-slices.md#speed)): 12,288 would not fit the A100's 40 GB. At 8,192 the
estimate is ~29 GiB: the student's bf16 weights, gradients and AdamW moments 13.3 GiB, the teacher in bf16 5.8 GiB,
activations ~10.

- **Rate probe** (`student_40k_lr1e-5`, `_lr3e-5`, `_lr5e-5`): 1,500 updates each at a constant rate, 5% warmup,
  a validation every 750, seed 60, each on its own Colab VM. The run takes the highest rate whose text and acoustic
  losses fall cleanly and whose FLEURS dev chrF rises.

## Not yet

- Stage 1's constant run at the probe's rate to its plateau, then its decay on Tier 2 and the average.
- The Stage 1 voice gate ([04_phone_student](../upstream_3b_plan/04_phone_student.md#3-clean-start-training-recipe-stages-13)).
