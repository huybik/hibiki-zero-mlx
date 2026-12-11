"""Paired bootstrap of two models' chrF on the same rows (the ship gates, 03_grpo_and_eval.md section 3): two eval.py
predictions.csv files, each set's corpus chrF, every set's rows resampled RESAMPLES times with one draw for both
models, and for each set both scored and each group's mean over its sets: A, B, B - A, the 95% interval of B - A and
the share of draws where B - A <= 0 (not a smoothed p value: 0 means under 1 in RESAMPLES). A gate on a group passes
where the interval's low end is above 0.

  python -m training.finetune.bootstrap A/predictions.csv B/predictions.csv [--out-json PATH]

A is the reference (grpo1400), B the candidate: the gates read B - A.

Runs on the Mac (numpy and sacrebleu, seconds): `box.py test` puts the predictions on the recovery repo.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

from training.finetune.eval_rows import EVAL_SET

RESAMPLES = 1000
SEED = 43
# The 11 two-way test sets (7,015 rows) whose mean chrF grpo1400 ships at, 45.48 (grpo.md#running)
VI_EN_TESTS = ("fleurs-vi/test", "multimed-vi/select", "multimed-vi/final", "giga-heldout/test", "en-vi-val/cv27",
               "en-vi-val/libriheavy", "en-vi-val-noisy/cv27", "en-vi-val-noisy/libriheavy")
EN_VI_TESTS = ("fleurs-en/test", "en-vi-val-en/cv27", "en-vi-val-en/libriheavy")
GROUPS = {
    "11 test sets": VI_EN_TESTS + EN_VI_TESTS,
    "11 test sets, VI->EN": VI_EN_TESTS,
    "11 test sets, EN->VI": EN_VI_TESTS,
    # the core gate's real speech (en-vi-val's Vietnamese is VieNeu's, which the clean 3B never trains on)
    "real speech, VI->EN": ("fleurs-vi/test", "multimed-vi/select", "multimed-vi/final", "giga-heldout/test"),
    "real speech, EN->VI": ("fleurs-en/test", "en-vi-val-en/cv27", "en-vi-val-en/libriheavy"),
    "noisy EN->VI": ("en-vi-val-en-noisy/cv27", "en-vi-val-en-noisy/libriheavy"),
}


def read(path: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """Each set's rows by id: (prediction, reference)."""
    sets: dict[str, dict[str, tuple[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sets.setdefault(row[EVAL_SET], {})[row["id"]] = (row["prediction_text"], row["reference_text"])
    return sets


def statistics(chrf: CHRF, rows: list[tuple[str, str]]) -> np.ndarray:
    """Each row's chrF statistics, which a corpus score sums (sacrebleu's own significance tests read them so)."""
    predictions, references = zip(*rows, strict=True)
    return np.array(chrf._extract_corpus_statistics(list(predictions), [list(references)]))


def corpus(chrf: CHRF, rows: np.ndarray) -> float:
    return chrf._compute_score_from_stats(list(rows.sum(0))).score


def compare(a: dict, b: dict) -> list[dict]:
    """The lines of the comparison: each set both scored, then each group whose sets they both scored."""
    names = [name for name in a if name in b]
    for name in names:
        if a[name].keys() != b[name].keys():
            raise ValueError(f"{name}: the two files hold different rows")
        if any(a[name][id_][1] != b[name][id_][1] for id_ in a[name]):
            raise ValueError(f"{name}: the two files read different references")
    if alone := sorted(set(a) ^ set(b)):  # a toggle model's repeat sets, which grpo1400 has none of
        print(f"in one file only, not compared: {', '.join(alone)}")
    chrf = CHRF()
    rng = np.random.default_rng(SEED)
    observed, draws = {}, {}
    for name in names:
        ids = sorted(a[name])
        pair = [statistics(chrf, [scored[name][id_] for id_ in ids]) for scored in (a, b)]
        observed[name] = np.array([corpus(chrf, stats) for stats in pair])
        picks = rng.integers(0, len(ids), size=(RESAMPLES, len(ids)))
        draws[name] = np.array([[corpus(chrf, stats[pick]) for stats in pair] for pick in picks])  # (RESAMPLES, 2)
    lines = [(name, (name,)) for name in names]
    for group, sets in GROUPS.items():
        if all(name in observed for name in sets):
            lines.append((group, sets))
        else:
            print(f"{group}: not compared, missing {', '.join(name for name in sets if name not in observed)}")
    result = []
    for label, sets in lines:
        scores = np.mean([observed[name] for name in sets], axis=0)
        differences = np.mean([draws[name][:, 1] - draws[name][:, 0] for name in sets], axis=0)
        low, high = np.percentile(differences, [2.5, 97.5])
        result.append({"line": label, "sets": len(sets), "a": scores[0], "b": scores[1], "b_minus_a": scores[1] - scores[0],
                       "ci_low": low, "ci_high": high, "p_not_better": float(np.mean(differences <= 0))})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", type=Path, help="the reference model's predictions.csv")
    parser.add_argument("b", type=Path, help="the candidate's predictions.csv")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    print(f"A (reference): {args.a}\nB (candidate): {args.b}")
    result = compare(read(args.a), read(args.b))
    print(f"{'':32} {'A':>7} {'B':>7} {'B-A':>7}  95% interval     B-A<=0")
    for line in result:
        print(f"{line['line']:32} {line['a']:7.2f} {line['b']:7.2f} {line['b_minus_a']:+7.2f}  "
              f"[{line['ci_low']:+6.2f}, {line['ci_high']:+6.2f}]  {line['p_not_better']:.3f}")
    if args.out_json:
        args.out_json.write_text(json.dumps({"a": str(args.a), "b": str(args.b), "resamples": RESAMPLES, "seed": SEED,
                                             "lines": result}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
