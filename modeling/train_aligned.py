"""Stage 2: NaI CNN aligned to frozen Stage 1 teachers (CZT, and optionally HPGe) with InfoNCE.

Loss (milestone slides, "Technical approach: alignment"), for a batch of N NaI spectra:

    L = L_cls + lambda_C * L^C_InfoNCE + lambda_H * L^H_InfoNCE

    L^T_InfoNCE = -1 / sum_i m_i^T * sum_i m_i^T *
                  log[ exp(sim(z_i, z_i^T) / tau) / sum_j m_j^T exp(sim(z_i, z_j^T) / tau) ]

  z_i     the NaI model's 64-d feature vector (the "dense" layer, before dropout)
  z_i^T   the frozen teacher's feature vector for the same physical count: the teacher's
          "dense" output on that count's *base* spectrum on detector T (precomputed once,
          since the teacher is frozen; augmented NaI copies share their count's target)
  m_i^T   1 if count i has a base spectrum on detector T, else 0. It removes unmatched rows
          from the average (outer sum) and unmatched teachers from the candidates (inner sum).
          CZT matches 128 of the 136 NaI training counts, HPGe only 16; an HPGe measurement
          is matched to a NaI/CZT count within 30 min (train_single.assign_count_ids), and the
          two counts matched by two HPGe measurements use the mean of their teacher vectors.
  sim     cosine similarity; tau the temperature (--tau, default 0.1)

Training batches are drawn from all NaI spectra (base + augmented copies), as in Stage 1, so a
batch can hold several copies of one count. Their teacher targets are identical, so another
copy of count i is not a negative for row i: it is dropped from row i's inner sum (it would
otherwise make the loss impossible to minimize). This keeps the slides' assumption of N
distinct counts per batch. --exclude-hours h also drops counts from the same session less than
h hours apart (near-identical neighbors, per the milestone report); the default 0 uses
exactly the slides' formula.

Everything else matches Stage 1 (train_single.py): architecture, physical-count split (seed 42),
augmentations, class duplication, Nadam, batch 64, 50 epochs. The kept weights have the lowest
validation value of the full objective (L_cls + lambda * InfoNCE on the 29 validation counts;
for lambda = 0, the Stage 1 criterion). The teacher for student seed s is the Stage 1 model of
seed s, from checkpoints/single/seed{s}/.

Output in checkpoints/aligned/{condition}/seed{seed}/, condition = lamC{lambda_C}_lamH{lambda_H},
in the same layout as a Stage 1 run, so gradcam.py --run-dir works on it:
    NaI_cnn_trained.keras, NaI_history.csv, NaI_test_predictions.csv, NaI_metrics.json
    physical_count_split.csv
NaI_metrics.json adds, per teacher, test-set alignment: top-1 retrieval of the count's own
teacher vector among all test counts' teacher vectors, and the mean cosine similarity to the
own count's teacher vector versus to other counts'.
After all runs, checkpoints/aligned/sweep_summary.csv: mean and std over seeds per condition.

Usage:
    python train_aligned.py --seeds 42 43 44 --lambdas 0 0.1 0.5 1 --teachers CZT        # lambda_H = 0
    python train_aligned.py --seeds 42 43 44 --lambdas 0.1 0.5 1 --teachers CZT HPGe     # lambda_H = lambda_C
    python train_aligned.py --seeds 42 --lambdas 0.5 --epochs 2                          # smoke test
"""

import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from model_build import CHECKPOINT_DIR, build_model
from train import BATCH_SIZE, LOG_EPSILON, binary_metrics, load_data, oversample
from train_single import (AUGMENTATIONS, EPOCHS, SPLIT_SEED, assign_count_ids, expected_calibration_error,
                          run_dir, split_counts, to_spectrum_inputs)

STUDENT = "NaI"
TEACHERS = ["CZT", "HPGe"]
TAU = 0.1
OUT_DIR = CHECKPOINT_DIR / "aligned"
MASKED_LOGIT = -1e9  # stands in for -inf in the inner sum; finite, so masked rows give no NaN gradients


def condition_name(lambda_c, lambda_h):
    return f"lamC{lambda_c:g}_lamH{lambda_h:g}"


# ------------------------------------------------------------------------------------- loss

def info_nce(z, z_teacher, m, blocked, tau):
    """Masked InfoNCE of the slides.

    z          (N, d) student features
    z_teacher  (N, d) teacher features of each row's count (any value where m = 0)
    m          (N,)   1 if the row's count has a teacher spectrum, else 0
    blocked    (N, N) True where j must not be a negative for i (another copy of i's count, or
               a near neighbor); the diagonal must be False
    """
    m = tf.cast(m, z.dtype)
    sim = tf.matmul(tf.math.l2_normalize(z, axis=1), tf.math.l2_normalize(z_teacher, axis=1), transpose_b=True) / tau
    candidates = (m[None, :] > 0) & ~blocked  # inner sum: matched teachers, minus blocked ones
    log_denominator = tf.reduce_logsumexp(tf.where(candidates, sim, MASKED_LOGIT), axis=1)
    per_row = log_denominator - tf.linalg.diag_part(sim)
    return tf.reduce_sum(m * per_row) / tf.maximum(tf.reduce_sum(m), 1.0)


def blocked_pairs(count_idx, counts, exclude_hours):
    """(N, N) bool: j is the same count as i (j != i), or the same session within exclude_hours."""
    same = count_idx[:, None] == count_idx[None, :]
    if exclude_hours > 0:
        session, t = counts["session"].to_numpy()[count_idx], counts["t_mid_h"].to_numpy()[count_idx]
        same |= (session[:, None] == session[None, :]) & (np.abs(t[:, None] - t[None, :]) < exclude_hours)
    np.fill_diagonal(same, False)
    return same


# ------------------------------------------------------------------------------------- data

def teacher_table(df, counts, teacher, seed, teacher_dir=None):
    """(n_counts, 64) frozen teacher features per count and (n_counts,) match indicator m."""
    model = keras.models.load_model((teacher_dir or run_dir(seed)) / f"{teacher}_cnn_trained.keras")
    encoder = keras.Model(model.inputs, model.get_layer("dense").output)
    base = df[(df["detector"] == teacher) & (df["augmentation"] == "base") & df["count_id"].isin(counts.index)]
    z = encoder.predict(to_spectrum_inputs(base), batch_size=BATCH_SIZE, verbose=0)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    table = np.zeros((len(counts), z.shape[1]), np.float32)
    m = np.zeros(len(counts), np.float32)
    for count_id, rows in pd.Series(range(len(base)), index=base["count_id"].to_numpy()).groupby(level=0):
        table[counts.index.get_loc(count_id)] = z[rows.to_numpy()].mean(axis=0)  # two HPGe recordings -> mean
        m[counts.index.get_loc(count_id)] = 1.0
    return table, m


class Teachers:
    """Teacher features for each teacher, gathered by count index."""

    def __init__(self, df, counts, seed, names, teacher_dir=None):
        self.names = names
        self.tables = {name: teacher_table(df, counts, name, seed, teacher_dir) for name in names}

    def gather(self, count_idx):
        return {name: (table[count_idx], m[count_idx]) for name, (table, m) in self.tables.items()}


# ------------------------------------------------------------------------------------- training

def train_run(df, split, counts, seed, lambdas, tau, epochs, exclude_hours, out_root=OUT_DIR):
    """Train one aligned NaI model. lambdas: {teacher: weight}."""
    condition = condition_name(lambdas["CZT"], lambdas.get("HPGe", 0.0))
    out = out_root / condition / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    split.to_csv(out / "physical_count_split.csv", index=False)

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    in_split = df["count_id"].map(split.set_index("count_id")["split"])
    rows = df[df["detector"] == STUDENT]
    train = rows[(in_split[rows.index] == "train") & rows["augmentation"].isin(AUGMENTATIONS)]
    val = rows[(in_split[rows.index] == "val") & (rows["augmentation"] == "base")]
    test = rows[(in_split[rows.index] == "test") & (rows["augmentation"] == "base")]
    balanced = oversample(train, ["y_material"], rng)

    teachers = Teachers(df, counts, seed, TEACHERS)
    weights = {name: float(lambdas.get(name, 0.0)) for name in TEACHERS}
    print(f"\n=== {condition} seed {seed}: {len(balanced)} train spectra (after duplication), "
          f"{len(val)} val, {len(test)} test; tau {tau}, exclude {exclude_hours} h; teacher pairs in train: "
          + ", ".join(f"{n} {int(teachers.tables[n][1][counts.index.get_indexer(train['count_id'].unique())].sum())}"
                      for n in TEACHERS))

    student = build_model("material", with_detector=False)
    student.get_layer("normalization").adapt(to_spectrum_inputs(train)["spectrum"])
    features = keras.Model(student.inputs, {"z": student.get_layer("dense").output,
                                            "p": student.get_layer("material").output})
    optimizer = student.optimizer
    optimizer.build(student.trainable_variables)

    def objective(x, y, gathered, blocked, training):
        out_ = features({"spectrum": x}, training=training)
        cls = tf.reduce_mean(keras.losses.binary_crossentropy(y, out_["p"]))
        nce = {name: info_nce(out_["z"], gathered[name][0], gathered[name][1], blocked, tau) for name in TEACHERS}
        total = cls + sum(weights[name] * nce[name] for name in TEACHERS)
        return total, cls, nce

    @tf.function
    def train_step(x, y, gathered, blocked):
        with tf.GradientTape() as tape:
            total, cls, nce = objective(x, y, gathered, blocked, training=True)
        grads = tape.gradient(total, student.trainable_variables)
        optimizer.apply_gradients(zip(grads, student.trainable_variables))
        return total, cls, nce

    def arrays(frame):
        x = to_spectrum_inputs(frame)["spectrum"]
        y = frame["y_material"].to_numpy(np.float32)[:, None]
        return x, y, counts.index.get_indexer(frame["count_id"])

    x_train, y_train, c_train = arrays(balanced)
    x_val, y_val, c_val = arrays(val)
    val_gathered = teachers.gather(c_val)
    val_blocked = blocked_pairs(c_val, counts, exclude_hours)

    trained_path = out / f"{STUDENT}_cnn_trained.keras"
    history, best = [], np.inf
    for epoch in range(1, epochs + 1):
        start, sums, n_batches = time.time(), {}, 0
        for batch in np.array_split(rng.permutation(len(x_train)), int(np.ceil(len(x_train) / BATCH_SIZE))):
            total, cls, nce = train_step(x_train[batch], y_train[batch], teachers.gather(c_train[batch]),
                                         blocked_pairs(c_train[batch], counts, exclude_hours))
            for key, value in [("loss", total), ("cls", cls), *[(f"nce_{n}", v) for n, v in nce.items()]]:
                sums[key] = sums.get(key, 0.0) + float(value)
            n_batches += 1
        v_total, v_cls, v_nce = objective(x_val, y_val, val_gathered, val_blocked, training=False)
        record = {"epoch": epoch, **{k: v / n_batches for k, v in sums.items()}, "val_loss": float(v_total),
                  "val_cls": float(v_cls), **{f"val_nce_{n}": float(v) for n, v in v_nce.items()}}
        p_val = features({"spectrum": x_val}, training=False)["p"].numpy().ravel()
        record["val_accuracy"] = float(((p_val >= 0.5) == y_val.ravel().astype(bool)).mean())
        history.append(record)
        if record["val_loss"] < best:
            best = record["val_loss"]
            student.save(trained_path)
        print(f"epoch {epoch:3d}  loss {record['loss']:.4f}  cls {record['cls']:.4f}  "
              + "  ".join(f"nce_{n} {record[f'nce_{n}']:.3f}" for n in TEACHERS)
              + f"  | val loss {record['val_loss']:.4f}  cls {record['val_cls']:.4f}  acc {record['val_accuracy']:.3f}"
              + ("  *" if record["val_loss"] == best else "") + f"  ({time.time() - start:.0f}s)")
    pd.DataFrame(history).to_csv(out / f"{STUDENT}_history.csv", index=False)

    best_model = keras.models.load_model(trained_path)
    best_features = keras.Model(best_model.inputs, {"z": best_model.get_layer("dense").output,
                                                    "p": best_model.get_layer("material").output})
    x_test, _, c_test = arrays(test)
    result = best_features({"spectrum": x_test}, training=False)
    p_u, z_test = result["p"].numpy().ravel(), result["z"].numpy()
    y = test["y_material"].to_numpy()
    pd.DataFrame({"path": test["path"], "count_id": test["count_id"], "material": test["material"].astype(str),
                  "phase": test["phase"].astype(str), "y_material": y, "p_u": p_u}
                 ).to_csv(out / f"{STUDENT}_test_predictions.csv", index=False)

    metrics = {"condition": condition, "seed": seed, "lambda_C": weights["CZT"], "lambda_H": weights["HPGe"],
               "tau": tau, "exclude_hours": exclude_hours, "epochs": epochs,
               "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
               **binary_metrics(y, p_u), "ece": expected_calibration_error(y, p_u),
               "mean_confidence": float(np.maximum(p_u, 1 - p_u).mean()),
               "alignment": {name: test_alignment(z_test, *teachers.gather(c_test)[name], y) for name in TEACHERS}}
    (out / f"{STUDENT}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{condition} seed {seed} test: accuracy {metrics['accuracy']:.3f}, AUC {metrics['auc']}, "
          f"ECE {metrics['ece']:.4f}; CZT retrieval top-1 {metrics['alignment']['CZT']['retrieval_top1']}")
    return metrics


def test_alignment(z, z_teacher, m, y):
    """How close test NaI features sit to their own count's teacher feature, among matched test counts."""
    keep = m > 0
    if keep.sum() < 2:
        return {"n": int(keep.sum())}
    z = z[keep] / np.maximum(np.linalg.norm(z[keep], axis=1, keepdims=True), 1e-12)
    sim = z @ z_teacher[keep].T
    off = ~np.eye(len(sim), dtype=bool)
    same_material = (y[keep][:, None] == y[keep][None, :]) & off
    return {"n": int(keep.sum()),
            "retrieval_top1": float((sim.argmax(axis=1) == np.arange(len(sim))).mean()),
            "chance_top1": 1.0 / len(sim),
            "cos_own": float(np.diag(sim).mean()),
            "cos_other": float(sim[off].mean()),
            "cos_other_same_material": float(sim[same_material].mean()) if same_material.any() else None}


def write_sweep_summary(out_root=OUT_DIR):
    rows = []
    for path in sorted(out_root.glob(f"*/seed*/{STUDENT}_metrics.json")):
        metrics = json.loads(path.read_text())
        alignment = metrics.pop("alignment")
        for name, values in alignment.items():
            metrics.update({f"{name}_{k}": v for k, v in values.items()})
        rows.append(metrics)
    if not rows:
        return
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_root / "sweep_per_run.csv", index=False)
    shown = ["accuracy", "auc", "ece", "mean_confidence", "best_epoch",
             "CZT_retrieval_top1", "CZT_cos_own", "CZT_cos_other", "HPGe_retrieval_top1", "HPGe_cos_own"]
    summary = per_run.groupby("condition")[[c for c in shown if c in per_run]].agg(["mean", "std"])
    summary.insert(0, ("n_seeds", ""), per_run.groupby("condition").size())
    summary.columns = [f"{c}_{s}" if s else c for c, s in summary.columns]
    summary.to_csv(out_root / "sweep_summary.csv")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", summary)
    print(f"\nwrote {out_root / 'sweep_summary.csv'} and {out_root / 'sweep_per_run.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SPLIT_SEED])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.5, 1.0], help="lambda_C values")
    parser.add_argument("--teachers", nargs="+", choices=TEACHERS, default=["CZT"],
                        help="CZT: lambda_H = 0; CZT HPGe: lambda_H = lambda_C")
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--exclude-hours", type=float, default=0.0,
                        help="also drop same-session counts closer than this from the negatives (0: slides' formula)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if "CZT" not in args.teachers:
        parser.error("--teachers must include CZT")

    df = assign_count_ids(load_data())
    split = split_counts(df, np.random.default_rng(SPLIT_SEED))
    counts = (df[df["detector"] != "HPGe"].drop_duplicates("count_id").set_index("count_id")[["session", "t_mid_h"]]
              .reindex(split["count_id"]))  # every count id; HPGe-only counts get NaN times (never a student row)
    for seed in args.seeds:
        missing = [t for t in TEACHERS if not (run_dir(seed) / f"{t}_cnn_trained.keras").exists()]
        if missing:
            raise SystemExit(f"no Stage 1 {missing} model for seed {seed}; run train_single.py --seed {seed}")
        for lambda_c in args.lambdas:
            lambdas = {"CZT": lambda_c, "HPGe": lambda_c if "HPGe" in args.teachers else 0.0}
            train_run(df, split, counts, seed, lambdas, args.tau, args.epochs, args.exclude_hours, args.out_dir)
    write_sweep_summary(args.out_dir)


if __name__ == "__main__":
    main()
