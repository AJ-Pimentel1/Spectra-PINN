"""Test-set feature alignment of any trained NaI run, measured against the frozen Stage 1 teachers.

train_aligned.py and train_combined.py record this during training; the attribution-prior runs
(train_attribution.py) do not, so their NaI features are measured here the same way
(train_aligned.test_alignment): top-1 retrieval of each test count's own teacher feature among
all matched test counts, and mean cosine to the own vs. other counts' teacher features.

Output: {run dir}/NaI_alignment.json per run, and checkpoints/stage3/retrieval_summary.csv
(mean and std over seeds per condition).

Usage:
    python retrieval_eval.py --seeds 42 43 44        # every condition in aligned/, attr_prior/, combined/
"""

import argparse
import json

import keras
import numpy as np
import pandas as pd

from stage3_compare import OUT, ROOTS
from train import BATCH_SIZE, load_data
from train_aligned import TEACHERS, Teachers, test_alignment
from train_single import SPLIT_SEED, assign_count_ids, split_counts, to_spectrum_inputs

STUDENT = "NaI"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    df = assign_count_ids(load_data())
    split = split_counts(df, np.random.default_rng(SPLIT_SEED))
    counts = (df[df["detector"] != "HPGe"].drop_duplicates("count_id").set_index("count_id")[["session", "t_mid_h"]]
              .reindex(split["count_id"]))
    test_ids = set(split.loc[split["split"] == "test", "count_id"])
    test = df[(df["detector"] == STUDENT) & (df["augmentation"] == "base") & df["count_id"].isin(test_ids)]
    c_test, y = counts.index.get_indexer(test["count_id"]), test["y_material"].to_numpy()

    rows = []
    for seed in args.seeds:
        teachers = Teachers(df, counts, seed, TEACHERS).gather(c_test)
        for root, path in ((r, p) for r, p in ROOTS.items() if p.exists()):
            for cond_dir in sorted(p for p in path.iterdir() if p.is_dir() and p.name.startswith(("lam", "hardmask"))):
                run = cond_dir / f"seed{seed}"
                model_path = run / f"{STUDENT}_cnn_trained.keras"
                if not model_path.exists():
                    continue
                model = keras.models.load_model(model_path)
                encoder = keras.Model(model.inputs, model.get_layer("dense").output)
                z = encoder.predict(to_spectrum_inputs(test), batch_size=BATCH_SIZE, verbose=0)
                result = {name: test_alignment(z, *teachers[name], y) for name in TEACHERS}
                (run / f"{STUDENT}_alignment.json").write_text(json.dumps(result, indent=2))
                rows.append({"condition": f"{root}/{cond_dir.name}", "seed": seed,
                             **{f"{n}_{k}": v for n, r in result.items() for k, v in r.items()}})
                print(f"{root}/{cond_dir.name} seed {seed}: CZT top-1 {result['CZT']['retrieval_top1']:.3f}")

    per_run = pd.DataFrame(rows)
    shown = ["CZT_retrieval_top1", "CZT_cos_own", "CZT_cos_other", "HPGe_retrieval_top1"]
    summary = per_run.groupby("condition")[shown].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    OUT.mkdir(exist_ok=True)
    summary.to_csv(OUT / "retrieval_summary.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary)
    print(f"\nwrote {OUT / 'retrieval_summary.csv'}")


if __name__ == "__main__":
    main()
