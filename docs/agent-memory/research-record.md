# Research record

Read when touching a run, evaluation, dataset or decision that has ended, or when asked how the
project got where it is.
Back to [CONTEXT.md](../../CONTEXT.md) · [Where it lives](#where-it-lives) · [Adding a result](#adding-a-result)

Connect's research record is this project's history, in the ARA format: one exploration tree from
the first commit (2026-06-05) through the MLX port, the Vietnamese data and SFT, GRPO, the phone
students and the OneVoice and Halo entries, with experiments, result tables, claims, ideas and
figures. Research Crafter shows it as a map: https://research-crafter.com/p/connect (sign-in).
These notes keep the current state of each job; the record keeps what each run found and why the
work turned.

## Where it lives

- `research/` of `huybik/connect`, branch `connect` (the Halo Competition fork). On the user's Mac
  that branch is checked out in `~/MEGA/Projects/sidequest/research/connect/.claude/worktrees/connect`:
  edit the record there, since git checks a branch out in one worktree only.
- A background watcher (`crafter service`, launchd) syncs every change of that folder to the map
  on the user's Mac; elsewhere run `crafter sync` in that checkout.
- Its `research/README.md` lists the files; `research/checkouts.md` maps the prefix
  `hibiki-zero-mlx:` to this repository and names the other checkouts it cites.

## Adding a result

- When a run, evaluation or decision ends, record it here in its note as usual, then add it to the
  record: a tree step (`crafter next-id N`; an experiment, decision, dead end or pivot under the
  question it answers), the experiment (E) with its numbers in a table under `evidence/tables/`,
  and the claim it confirms or refutes, each source quoted from the line it cites. The `crafter`
  skill in that checkout (`skills/crafter/SKILL.md`) has the formats, and `crafter adopt --check`
  must stay at 0 errors.
- Cite this repository as `hibiki-zero-mlx:<path>@<sha>:<line>` at the commit you read
  (`git rev-parse --short=8 HEAD`), or `hibiki-zero-mlx:commit:<sha>`: these notes change daily,
  and an unpinned line number stops pointing at its quote within a day.
