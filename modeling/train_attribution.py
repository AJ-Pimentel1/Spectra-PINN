"""Attribution prior: a NaI CNN penalized for Grad-CAM attribution outside the allowed regions.

Allowed regions (gradcam.allowed_region): windows around the Pu-239 and U-235 gamma signatures
above the cutoff (U-235 186, 205; Pu-239 203, 345, 375, 393, 414 keV), and the fission-product
band 1500-2500 keV. Everything else above the 170 keV cutoff is "outside".

Loss, for a batch of N spectra:

    L = L_cls + lambda_attr * (1/N) sum_n  sum_i M_ni * out_i / sum_i M_ni * vis_i

  M_ni    plain Grad-CAM of spectrum n at last_conv position i, for the true class:
          M_ni = ReLU(sum_k w_nk A_nik),  w_nk = mean_i dS_n / dA_nik,
          S_n = logit if U, -logit if Pu (the pre-sigmoid score, as in gradcam.py)
  out_i   fraction of position i's 8 grid bins that are above the cutoff and outside the
          allowed regions; vis_i the fraction above the cutoff
So the penalty is the share of attribution outside the allowed regions, between 0 and 1.
Training differentiates through the Grad-CAM map (a gradient of a gradient). No batch norm
lies between last_conv and the logit, so each spectrum's map depends only on that spectrum.
Evaluation (gradcam.py) uses Grad-CAM++ instead, so the measured share is not exactly the
trained quantity.

Hard-constraint reference (--hard-mask): the input outside the allowed regions is replaced
with the value of an empty bin, inside the model (layer "input_mask"), so the model cannot see
it; no penalty. Accuracy then shows what the allowed regions alone support.

Everything else as in train_aligned.py / train_single.py: split (seed 42), augmentations,
class duplication, Nadam, batch 64, 50 epochs; the kept weights have the lowest validation
L_cls + lambda_attr * penalty.

Output in checkpoints/attr_prior/{lam{lambda} | hardmask}/seed{seed}/, in the Stage 1 layout
(gradcam.py --run-dir works): NaI_cnn_trained.keras, NaI_history.csv,
NaI_test_predictions.csv, NaI_metrics.json (adds the test-set Grad-CAM outside share), and
checkpoints/attr_prior/sweep_summary.csv over all runs.

Grounded teachers (--detector CZT / HPGe): the same prior on the teacher detector, with that
detector's own allowed region (line windows sized to its resolution). Output in
checkpoints/grounded_teachers/lam{lambda}/seed{seed}/{det}_*, the Stage 1 run layout, so CZT and HPGe
share one folder per seed: gradcam.py --run-dir and train_combined.py --teacher-dir read it.

Usage:
    python train_attribution.py --seeds 42 43 44 --lambdas 0 0.1 1 10
    python train_attribution.py --seeds 42 43 44 --lambdas 1 --detector CZT     # grounded teachers
    python train_attribution.py --seeds 42 43 44 --lambdas 1 --detector HPGe
    python train_attribution.py --seeds 42 43 44 --hard-mask
    python train_attribution.py --seeds 42 --lambdas 1 --epochs 2 --out-dir /tmp/x     # smoke test
"""

import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from gradcam import DETECTOR_MIN_KEV, GRID_EDGES_KEV, allowed_region
from model_build import CHECKPOINT_DIR, build_model
from train import BATCH_SIZE, LOG_EPSILON, binary_metrics, load_data, oversample
from train_single import (AUGMENTATIONS, EPOCHS, SPLIT_SEED, assign_count_ids, expected_calibration_error,
                          split_counts, to_spectrum_inputs)

DETECTOR = "NaI"  # default; --detector CZT / HPGe trains a grounded teacher
OUT_DIR = CHECKPOINT_DIR / "attr_prior"
TEACHER_DIR = CHECKPOINT_DIR / "grounded_teachers"  # CZT and HPGe trained with the prior: Stage 4 teachers
BINS_PER_CELL = 8
EPS = 1e-8


def cell_fractions(detector):
    """Per last_conv position: fraction of its bins outside the allowed regions, and above the cutoff."""
    visible = GRID_EDGES_KEV[:-1] >= DETECTOR_MIN_KEV[detector]
    outside = visible & ~allowed_region(detector)
    as_cells = lambda mask: mask.reshape(-1, BINS_PER_CELL).mean(axis=1).astype(np.float32)
    return as_cells(outside), as_cells(visible)


def gradcam_outside_share(cam_model, head, x, y, out_frac, vis_frac, training):
    """Per-spectrum share of plain Grad-CAM (true class) outside the allowed regions, and the logit.
    Differentiable: call inside an outer GradientTape to train on it."""
    with tf.GradientTape() as tape:
        conv, penultimate = cam_model({"spectrum": x}, training=training)
        logit = tf.squeeze(tf.matmul(penultimate, head.kernel) + head.bias, -1)
        score = tf.where(tf.squeeze(y, -1) > 0.5, logit, -logit)
    grads = tape.gradient(score, conv)  # (n, positions, channels); spectra are independent here
    weights = tf.reduce_mean(grads, axis=1)
    cam = tf.nn.relu(tf.einsum("npc,nc->np", conv, weights))
    share = tf.reduce_sum(cam * out_frac, axis=1) / (tf.reduce_sum(cam * vis_frac, axis=1) + EPS)
    return share, logit


def masked_fill():
    return float(np.log10(LOG_EPSILON))  # an empty bin, as the model sees it


def train_run(df, split, seed, lam, hard_mask, epochs, out_root, detector=DETECTOR):
    condition = "hardmask" if hard_mask else f"lam{lam:g}"
    out = out_root / condition / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    split.to_csv(out / "physical_count_split.csv", index=False)

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    in_split = df["count_id"].map(split.set_index("count_id")["split"])
    rows = df[df["detector"] == detector]
    train = rows[(in_split[rows.index] == "train") & rows["augmentation"].isin(AUGMENTATIONS)]
    val = rows[(in_split[rows.index] == "val") & (rows["augmentation"] == "base")]
    test = rows[(in_split[rows.index] == "test") & (rows["augmentation"] == "base")]
    balanced = oversample(train, ["y_material"], rng)

    allowed = allowed_region(detector)
    out_frac, vis_frac = cell_fractions(detector)
    print(f"\n=== attribution prior {condition} seed {seed}: {len(balanced)} train spectra, {len(val)} val, "
          f"{len(test)} test; allowed {allowed.mean():.0%} of the grid, outside {(out_frac.sum() / vis_frac.sum()):.0%} "
          f"of the visible range")

    model = build_model("material", with_detector=False,
                        input_mask=allowed.astype(np.float32) if hard_mask else None, mask_fill=masked_fill())
    x_adapt = to_spectrum_inputs(train)["spectrum"]
    if hard_mask:
        x_adapt = np.where(allowed[None, :, None], x_adapt, masked_fill())
    model.get_layer("normalization").adapt(x_adapt)
    cam_model = keras.Model(model.inputs, [model.get_layer("last_conv").output, model.get_layer("dropout").output])
    head = model.get_layer("material")
    optimizer = model.optimizer
    optimizer.build(model.trainable_variables)
    lam = 0.0 if hard_mask else lam

    def objective(x, y, training):
        share, logit = gradcam_outside_share(cam_model, head, x, y, out_frac, vis_frac, training)
        cls = tf.reduce_mean(keras.losses.binary_crossentropy(y, logit[:, None], from_logits=True))
        penalty = tf.reduce_mean(share)
        return cls + lam * penalty, cls, penalty

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            total, cls, penalty = objective(x, y, training=True)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return total, cls, penalty

    def arrays(frame):
        return to_spectrum_inputs(frame)["spectrum"], frame["y_material"].to_numpy(np.float32)[:, None]

    x_train, y_train = arrays(balanced)
    x_val, y_val = arrays(val)
    trained_path = out / f"{detector}_cnn_trained.keras"
    history, best = [], np.inf
    for epoch in range(1, epochs + 1):
        start, sums, n_batches = time.time(), np.zeros(3), 0
        for batch in np.array_split(rng.permutation(len(x_train)), int(np.ceil(len(x_train) / BATCH_SIZE))):
            sums += [float(v) for v in train_step(x_train[batch], y_train[batch])]
            n_batches += 1
        v_total, v_cls, v_pen = (float(v) for v in objective(x_val, y_val, training=False))
        p_val = model.predict({"spectrum": x_val}, verbose=0)["material"].ravel()
        record = {"epoch": epoch, **dict(zip(["loss", "cls", "outside_share"], sums / n_batches)),
                  "val_loss": v_total, "val_cls": v_cls, "val_outside_share": v_pen,
                  "val_accuracy": float(((p_val >= 0.5) == y_val.ravel().astype(bool)).mean())}
        history.append(record)
        improved = record["val_loss"] < best
        if improved:
            best = record["val_loss"]
            model.save(trained_path)
        print(f"epoch {epoch:3d}  loss {record['loss']:.4f}  cls {record['cls']:.4f}  outside {record['outside_share']:.3f}"
              f"  | val loss {v_total:.4f}  cls {v_cls:.4f}  outside {v_pen:.3f}  acc {record['val_accuracy']:.3f}"
              + ("  *" if improved else "") + f"  ({time.time() - start:.0f}s)")
    pd.DataFrame(history).to_csv(out / f"{detector}_history.csv", index=False)

    best_model = keras.models.load_model(trained_path)
    x_test, y_test = arrays(test)
    p_u = best_model.predict({"spectrum": x_test}, verbose=0)["material"].ravel()
    best_cam = keras.Model(best_model.inputs, [best_model.get_layer("last_conv").output,
                                               best_model.get_layer("dropout").output])
    test_share, _ = gradcam_outside_share(best_cam, best_model.get_layer("material"), x_test, y_test,
                                          out_frac, vis_frac, training=False)
    y = test["y_material"].to_numpy()
    pd.DataFrame({"path": test["path"], "count_id": test["count_id"], "material": test["material"].astype(str),
                  "phase": test["phase"].astype(str), "y_material": y, "p_u": p_u}
                 ).to_csv(out / f"{detector}_test_predictions.csv", index=False)
    test_share = test_share.numpy()
    metrics = {"condition": condition, "seed": seed, "lambda_attr": lam, "hard_mask": hard_mask, "epochs": epochs,
               "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
               **binary_metrics(y, p_u), "ece": expected_calibration_error(y, p_u),
               "mean_confidence": float(np.maximum(p_u, 1 - p_u).mean()),
               "gradcam_outside_share": float(test_share.mean()),
               "gradcam_outside_share_Pu": float(test_share[y == 0].mean()),
               "gradcam_outside_share_U": float(test_share[y == 1].mean())}
    (out / f"{detector}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{condition} seed {seed} test: accuracy {metrics['accuracy']:.3f}, AUC {metrics['auc']}, "
          f"ECE {metrics['ece']:.4f}, Grad-CAM outside share {metrics['gradcam_outside_share']:.3f}")
    return metrics


def write_sweep_summary(out_root, detector=DETECTOR):
    rows = [json.loads(p.read_text()) for p in sorted(out_root.glob(f"*/seed*/{detector}_metrics.json"))]
    if not rows:
        return
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_root / "sweep_per_run.csv", index=False)
    shown = ["accuracy", "auc", "ece", "mean_confidence", "best_epoch", "gradcam_outside_share",
             "gradcam_outside_share_Pu", "gradcam_outside_share_U"]
    summary = per_run.groupby("condition")[shown].agg(["mean", "std"])
    summary.insert(0, ("n_seeds", ""), per_run.groupby("condition").size())
    summary.columns = [f"{c}_{s}" if s else c for c, s in summary.columns]
    summary.to_csv(out_root / f"sweep_summary{'' if detector == DETECTOR else '_' + detector}.csv")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", summary.T)
    print(f"\nwrote {out_root / 'sweep_summary.csv'} and {out_root / 'sweep_per_run.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SPLIT_SEED])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 1.0, 10.0])
    parser.add_argument("--hard-mask", action="store_true", help="train only the hard-constraint reference")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--detector", choices=["NaI", "CZT", "HPGe"], default=DETECTOR,
                        help="CZT / HPGe: a grounded teacher for train_combined.py --teacher-dir")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help=f"default {OUT_DIR} for NaI, {TEACHER_DIR} for CZT / HPGe")
    args = parser.parse_args()
    out_dir = args.out_dir or (OUT_DIR if args.detector == DETECTOR else TEACHER_DIR)

    df = assign_count_ids(load_data())
    split = split_counts(df, np.random.default_rng(SPLIT_SEED))
    for seed in args.seeds:
        for lam in ([None] if args.hard_mask else args.lambdas):
            train_run(df, split, seed, lam, args.hard_mask, args.epochs, out_dir, args.detector)
    write_sweep_summary(out_dir, args.detector)


if __name__ == "__main__":
    main()
