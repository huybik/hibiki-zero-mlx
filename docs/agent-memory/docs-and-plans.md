# Docs

Read when editing or rebuilding a document under `docs/` outside the agent memory: the pod guide,
the technical report or the vision document.
Back to [CONTEXT.md](../../CONTEXT.md) · [Pod guide](#pod-guide) · [Deliverables](#deliverables)

Research state, decisions and open work live in the agent memory, not in `docs/`: the teacher's
next round in [teacher-next](teacher-next.md), the phone model in [phone-student](phone-student.md),
the data in [real-vi-tranche](real-vi-tranche.md) and [envi-data](envi-data.md).

## Pod guide

[docs/finetune.md](../finetune.md) holds the commands a person runs on a GPU pod: setup, the
caches, a run, interruptible pods, recovery on a replacement pod, moving a run, and scoring a
checkpoint. It owns no mechanism (the launcher's checks and the resume contract are
[sft-recovery](sft-recovery.md)'s, the trainer [sft-training](sft-training.md)'s); check its
commands against `training/launch/h100.sh` and the modules' `--help` when either changes.

## Deliverables

- [docs/technical/report.md](../technical/report.md) is the technical report source, its figures
  hand-authored SVGs in `docs/technical/assets/` ([README](../technical/README.md)).
  `docs/technical/build_pdf.py` (Pandoc, ReportLab, headless Chrome) writes the gitignored
  `output/pdf/hibiki-zero-mlx-technical-report.pdf`.
- [docs/vision/vision.md](../vision/vision.md) is the product vision (Track A: add Vietnamese;
  Track B: make it phone-fast). `docs/vision/build_pdf.sh` (Pandoc plus headless Chrome) builds
  the gitignored `docs/vision/vision.pdf`.
- [docs/upstream_3b_plan/README.md](../upstream_3b_plan/README.md) splits the clean-start plan
  on the ~40k-hour dataset into six docs (refreshed 2026-12-11 through `5d1afa47`): overview and
  status (`README.md`), unified data plan, completed 40k caches, Tier 1/Tier 2/decay curations and
  short turns (`01_data_and_curation.md`), proven `--bf16-adamw` WSD SFT & ready-to-launch
  `upstream_40k_decay` (`02_sft_recipe.md`), anchored GRPO with suffix-mean scaling & ship gates
  (`03_grpo_and_eval.md`), clean-start phone student plan with full 4-bit QAT recipe & 16–18L
  unlock (`04_phone_student.md`), and running the full 3B directly on phone with real A15/Android
  timings & 4-bit QAT (`05_3b_on_phone.md`).
- All are written for readers outside the project; their numbers are as of their writing, so
  take current results from the agent memory. No built PDFs or other binaries are tracked.
