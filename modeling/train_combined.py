"""Stage 4: NaI CNN trained with InfoNCE alignment (Stage 2) and the attribution prior (Stage 3) together.

Loss, for a batch of N NaI spectra:

    L = L_cls + lambda_C * L^C_InfoNCE + lambda_H * L^H_InfoNCE + lambda_attr * P_outside

  L^T_InfoNCE  masked InfoNCE to the frozen Stage 1 teacher T (train_aligned.info_nce: pair
               indicator m^T, copies of a count never each other's negatives, tau = 0.1)
  P_outside    mean share of plain Grad-CAM (true class) outside the allowed regions
               (train_attribution: U-235 / Pu-239 line windows and 1500-2500 keV allowed)

Both terms come from one forward pass: z is the "dense" output (InfoNCE), the Grad-CAM map is
taken on "last_conv" for the logit computed from the "dropout" output (as in train_attribution),
and the whole objective is differentiated once more for the weight update.

Everything else as in Stages 2 and 3: physical-count split (seed 42), augmentations, class
duplication, Nadam, batch 64, 50 epochs; teachers are the Stage 1 models of the same seed; the
kept weights have the lowest validation value of the full objective.

Output in checkpoints/combined/lamC{lambda_C}_lamH{lambda_H}_attr{lambda_attr}/seed{seed}/, in the
Stage 1 layout (gradcam.py --run-dir works): NaI_cnn_trained.keras, NaI_history.csv,
NaI_test_predictions.csv, NaI_metrics.json (test alignment per teacher and the Grad-CAM outside
share), physical_count_split.csv; and checkpoints/combined/sweep_summary.csv over all runs.

Grounded teachers (--teacher-dir): align to CZT / HPGe models trained with the attribution prior
themselves (train_attribution.py --detector CZT / HPGe) instead of the Stage 1 teachers; the
condition gets a "_grounded" suffix and the recorded alignment is to those teachers.

Usage:
    python train_combined.py --seeds 42 43 44 --lambda-attr 1 --teacher-dir "checkpoints/grounded_teachers/lam1/seed{seed}"
    python train_combined.py --seeds 42 43 44                                 # lambda_C = lambda_H = 0.5, lambda_attr 0.1 1 10
    python train_combined.py --seeds 42 43 44 --lambda-c 1 --lambda-h 1 --lambda-attr 1
    python train_combined.py --seeds 42 --lambda-attr 1 --epochs 2 --out-dir /tmp/x  # smoke test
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
from train import BATCH_SIZE, binary_metrics, load_data, oversample
from train_aligned import TAU, TEACHERS, Teachers, blocked_pairs, info_nce, test_alignment
from train_attribution import EPS, cell_fractions
from train_single import (AUGMENTATIONS, EPOCHS, SPLIT_SEED, assign_count_ids, expected_calibration_error,
                          run_dir, split_counts, to_spectrum_inputs)

STUDENT = "NaI"
OUT_DIR = CHECKPOINT_DIR / "combined"


def condition_name(lambda_c, lambda_h, lambda_attr, grounded=False):
    return f"lamC{lambda_c:g}_lamH{lambda_h:g}_attr{lambda_attr:g}" + ("_grounded" if grounded else "")


def forward(model_parts, head, x, y, out_frac, vis_frac, training):
    """One forward pass: features z, logit, and the per-spectrum Grad-CAM outside share (differentiable)."""
    with tf.GradientTape() as tape:
        conv, z, penultimate = model_parts({"spectrum": x}, training=training)
        logit = tf.squeeze(tf.matmul(penultimate, head.kernel) + head.bias, -1)
        score = tf.where(tf.squeeze(y, -1) > 0.5, logit, -logit)
    grads = tape.gradient(score, conv)  # spectra are independent: no batch norm after last_conv
    cam = tf.nn.relu(tf.einsum("npc,nc->np", conv, tf.reduce_mean(grads, axis=1)))
    share = tf.reduce_sum(cam * out_frac, axis=1) / (tf.reduce_sum(cam * vis_frac, axis=1) + EPS)
    return z, logit, share


def train_run(df, split, counts, seed, lambdas, lambda_attr, epochs, out_root, teacher_dir=None):
    condition = condition_name(lambdas["CZT"], lambdas["HPGe"], lambda_attr, grounded=teacher_dir is not None)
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

    teachers = Teachers(df, counts, seed, TEACHERS, teacher_dir)
    out_frac, vis_frac = cell_fractions(STUDENT)
    print(f"\n=== {condition} seed {seed}: {len(balanced)} train spectra, {len(val)} val, {len(test)} test")

    model = build_model("material", with_detector=False)
    model.get_layer("normalization").adapt(to_spectrum_inputs(train)["spectrum"])
    parts = keras.Model(model.inputs, [model.get_layer("last_conv").output, model.get_layer("dense").output,
                                       model.get_layer("dropout").output])
    head = model.get_layer("material")
    optimizer = model.optimizer
    optimizer.build(model.trainable_variables)

    def objective(x, y, gathered, blocked, training):
        z, logit, share = forward(parts, head, x, y, out_frac, vis_frac, training)
        cls = tf.reduce_mean(keras.losses.binary_crossentropy(y, logit[:, None], from_logits=True))
        nce = {name: info_nce(z, gathered[name][0], gathered[name][1], blocked, TAU) for name in TEACHERS}
        penalty = tf.reduce_mean(share)
        total = cls + sum(lambdas[name] * nce[name] for name in TEACHERS) + lambda_attr * penalty
        return total, cls, nce, penalty

    @tf.function
    def train_step(x, y, gathered, blocked):
        with tf.GradientTape() as tape:
            total, cls, nce, penalty = objective(x, y, gathered, blocked, training=True)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return total, cls, nce, penalty

    def arrays(frame):
        x = to_spectrum_inputs(frame)["spectrum"]
        y = frame["y_material"].to_numpy(np.float32)[:, None]
        return x, y, counts.index.get_indexer(frame["count_id"])

    x_train, y_train, c_train = arrays(balanced)
    x_val, y_val, c_val = arrays(val)
    val_gathered, val_blocked = teachers.gather(c_val), blocked_pairs(c_val, counts, 0)

    trained_path = out / f"{STUDENT}_cnn_trained.keras"
    history, best = [], np.inf
    for epoch in range(1, epochs + 1):
        start, sums, n_batches = time.time(), {}, 0
        for batch in np.array_split(rng.permutation(len(x_train)), int(np.ceil(len(x_train) / BATCH_SIZE))):
            total, cls, nce, penalty = train_step(x_train[batch], y_train[batch], teachers.gather(c_train[batch]),
                                                  blocked_pairs(c_train[batch], counts, 0))
            for key, value in [("loss", total), ("cls", cls), ("outside_share", penalty),
                               *[(f"nce_{n}", v) for n, v in nce.items()]]:
                sums[key] = sums.get(key, 0.0) + float(value)
            n_batches += 1
        v_total, v_cls, v_nce, v_pen = objective(x_val, y_val, val_gathered, val_blocked, training=False)
        p_val = model.predict({"spectrum": x_val}, verbose=0)["material"].ravel()
        record = {"epoch": epoch, **{k: v / n_batches for k, v in sums.items()}, "val_loss": float(v_total),
                  "val_cls": float(v_cls), "val_outside_share": float(v_pen),
                  **{f"val_nce_{n}": float(v) for n, v in v_nce.items()},
                  "val_accuracy": float(((p_val >= 0.5) == y_val.ravel().astype(bool)).mean())}
        history.append(record)
        improved = record["val_loss"] < best
        if improved:
            best = record["val_loss"]
            model.save(trained_path)
        print(f"epoch {epoch:3d}  loss {record['loss']:.4f}  cls {record['cls']:.4f}  "
              + "  ".join(f"nce_{n} {record[f'nce_{n}']:.3f}" for n in TEACHERS)
              + f"  outside {record['outside_share']:.3f}  | val loss {record['val_loss']:.4f}  "
              f"outside {record['val_outside_share']:.3f}  acc {record['val_accuracy']:.3f}"
              + ("  *" if improved else "") + f"  ({time.time() - start:.0f}s)")
    pd.DataFrame(history).to_csv(out / f"{STUDENT}_history.csv", index=False)

    best_model = keras.models.load_model(trained_path)
    best_parts = keras.Model(best_model.inputs, [best_model.get_layer("last_conv").output,
                                                 best_model.get_layer("dense").output,
                                                 best_model.get_layer("dropout").output])
    x_test, y_test, c_test = arrays(test)
    z_test, _, test_share = forward(best_parts, best_model.get_layer("material"), x_test, y_test, out_frac,
                                    vis_frac, training=False)
    p_u = best_model.predict({"spectrum": x_test}, verbose=0)["material"].ravel()
    y = test["y_material"].to_numpy()
    pd.DataFrame({"path": test["path"], "count_id": test["count_id"], "material": test["material"].astype(str),
                  "phase": test["phase"].astype(str), "y_material": y, "p_u": p_u}
                 ).to_csv(out / f"{STUDENT}_test_predictions.csv", index=False)
    test_share = test_share.numpy()
    metrics = {"condition": condition, "seed": seed, "teacher_dir": str(teacher_dir or run_dir(seed)),
               "lambda_C": lambdas["CZT"], "lambda_H": lambdas["HPGe"],
               "lambda_attr": lambda_attr, "tau": TAU, "epochs": epochs,
               "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
               **binary_metrics(y, p_u), "ece": expected_calibration_error(y, p_u),
               "mean_confidence": float(np.maximum(p_u, 1 - p_u).mean()),
               "gradcam_outside_share": float(test_share.mean()),
               "alignment": {name: test_alignment(z_test.numpy(), *teachers.gather(c_test)[name], y)
                             for name in TEACHERS}}
    (out / f"{STUDENT}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{condition} seed {seed} test: accuracy {metrics['accuracy']:.3f}, AUC {metrics['auc']}, "
          f"ECE {metrics['ece']:.4f}, CZT retrieval top-1 {metrics['alignment']['CZT'].get('retrieval_top1')}, "
          f"Grad-CAM outside share {metrics['gradcam_outside_share']:.3f}")
    return metrics


def write_sweep_summary(out_root):
    rows = []
    for path in sorted(out_root.glob(f"*/seed*/{STUDENT}_metrics.json")):
        metrics = json.loads(path.read_text())
        for name, values in metrics.pop("alignment").items():
            metrics.update({f"{name}_{k}": v for k, v in values.items()})
        rows.append(metrics)
    if not rows:
        return
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_root / "sweep_per_run.csv", index=False)
    shown = ["accuracy", "auc", "ece", "mean_confidence", "best_epoch", "gradcam_outside_share",
             "CZT_retrieval_top1", "CZT_cos_own", "CZT_cos_other", "HPGe_retrieval_top1"]
    summary = per_run.groupby("condition")[[c for c in shown if c in per_run]].agg(["mean", "std"])
    summary.insert(0, ("n_seeds", ""), per_run.groupby("condition").size())
    summary.columns = [f"{c}_{s}" if s else c for c, s in summary.columns]
    summary.to_csv(out_root / "sweep_summary.csv")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", summary.T)
    print(f"\nwrote {out_root / 'sweep_summary.csv'} and {out_root / 'sweep_per_run.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SPLIT_SEED])
    parser.add_argument("--lambda-c", type=float, default=0.5, help="InfoNCE weight, CZT teacher")
    parser.add_argument("--lambda-h", type=float, default=0.5, help="InfoNCE weight, HPGe teacher")
    parser.add_argument("--lambda-attr", type=float, nargs="+", default=[0.1, 1.0, 10.0],
                        help="attribution-prior weights")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--teacher-dir", default=None,
                        help="teacher run folder with {seed} placeholder, e.g. checkpoints/grounded_teachers/lam1/seed{seed} "
                             "(default: the Stage 1 teachers, checkpoints/single/seed{seed})")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    df = assign_count_ids(load_data())
    split = split_counts(df, np.random.default_rng(SPLIT_SEED))
    counts = (df[df["detector"] != "HPGe"].drop_duplicates("count_id").set_index("count_id")[["session", "t_mid_h"]]
              .reindex(split["count_id"]))
    lambdas = {"CZT": args.lambda_c, "HPGe": args.lambda_h}
    for seed in args.seeds:
        teacher_dir = Path(args.teacher_dir.format(seed=seed)) if args.teacher_dir else None
        missing = [t for t in TEACHERS if not ((teacher_dir or run_dir(seed)) / f"{t}_cnn_trained.keras").exists()]
        if missing:
            raise SystemExit(f"no {missing} teacher for seed {seed} in {teacher_dir or run_dir(seed)}")
        for lambda_attr in args.lambda_attr:
            train_run(df, split, counts, seed, lambdas, lambda_attr, args.epochs, args.out_dir, teacher_dir)
    write_sweep_summary(args.out_dir)


if __name__ == "__main__":
    main()
