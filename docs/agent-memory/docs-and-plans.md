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
commands against `training/h100.sh` and the modules' `--help` when either changes.

## Deliverables

- [docs/technical/report.md](../technical/report.md) is the technical report source, its figures
  hand-authored SVGs in `docs/technical/assets/` ([README](../technical/README.md)).
  `docs/technical/build_pdf.py` (Pandoc, ReportLab, headless Chrome) writes the gitignored
  `output/pdf/hibiki-zero-mlx-technical-report.pdf`.
- [docs/vision/vision.md](../vision/vision.md) is the product vision (Track A: add Vietnamese;
  Track B: make it phone-fast). `docs/vision/build_pdf.sh` (Pandoc plus headless Chrome) builds
  the gitignored `docs/vision/vision.pdf`.
- [docs/data_50k_quality_cut.md](../data_50k_quality_cut.md) writes up, for the user, the cut of
  the current data by their 50k data-quality plan (`docs/data_50k_quality_plan.md`, theirs, not
  tracked); its hours are as of its date, the current ones in [curation](curation.md#results).
- [docs/data_40k_generation.md](../data_40k_generation.md) is the user's record of the 40k-hour generation as of
  its date: sources, pipeline changes, checks, the run, open decisions. The run's current state is
  [data-40k](data-40k.md)'s.
- [docs/upstream_3b_plan/README.md](../upstream_3b_plan/README.md) splits the clean-start plan
  on the ~40k-hour dataset into six docs: overview and architecture decision (`README.md`),
  asymmetric data/curation (`01_data_and_curation.md`), cold-start WSD SFT (`02_sft_recipe.md`),
  anchored GRPO and ship gates (`03_grpo_and_eval.md`), phone student re-architecture and
  clean-start distillation (`04_phone_student.md`), and running the 3B directly on phone
  (`05_3b_on_phone.md`).
- All are written for readers outside the project; their numbers are as of their writing, so
  take current results from the agent memory. No built PDFs or other binaries are tracked.
