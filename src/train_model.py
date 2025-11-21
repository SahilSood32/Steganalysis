# src/train_model.py
import os
import glob
import re
import argparse
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import load_model

from src.feature_extraction import build_feature_dataset
from src.model_builder import build_srnet, TLU
from src.data_loader import get_image_generators


def extract_epoch_from_path(path):
    """Extract epoch number from filenames like residualcnn_epoch_05.keras"""
    match = re.search(r"epoch_(\d+)", path)
    return int(match.group(1)) if match else 0


def train_all(dataset_root, results_root="results",
              img_size=None, svm_subset=None, batch_size=4, epochs=30,
              augment=False, skip_svm=False, skip_xgb=False, skip_fusion=False,
              train_cnn_only=False):
    """
    Full training pipeline:
      - builds/loads handcrafted features (cached)
      - trains SVM / XGBoost (skippable)
      - trains Residual CNN with resumable epoch checkpoints
      - trains fusion meta-classifier (skippable)
    """

    if train_cnn_only:
        skip_svm = True
        skip_xgb = True
        skip_fusion = True

    os.makedirs(results_root, exist_ok=True)
    os.makedirs(os.path.join(results_root, "models"), exist_ok=True)
    os.makedirs(os.path.join(results_root, "features"), exist_ok=True)

    train_path = os.path.join(results_root, "features", "train.joblib")
    val_path = os.path.join(results_root, "features", "val.joblib")
    test_path = os.path.join(results_root, "features", "test.joblib")

    print("📦 Loading or building feature datasets...")

    if os.path.exists(train_path):
        X_train, y_train = joblib.load(train_path)
        print("Loaded cached train features:", train_path)
    else:
        X_train, y_train = build_feature_dataset(dataset_root, "train", img_size, save_path=train_path)
        print("Built and cached train features.")

    if os.path.exists(val_path):
        X_val, y_val = joblib.load(val_path)
        print("Loaded cached val features:", val_path)
    else:
        X_val, y_val = build_feature_dataset(dataset_root, "val", img_size, save_path=val_path)
        print("Built and cached val features.")

    if os.path.exists(test_path):
        X_test, y_test = joblib.load(test_path)
        print("Loaded cached test features:", test_path)
    else:
        X_test, y_test = build_feature_dataset(dataset_root, "test", img_size, save_path=test_path)
        print("Built and cached test features.")

    # -------- scaling --------
    print("\n🔧 Scaling features...")
    scaler_path = os.path.join(results_root, "models", "scaler.joblib")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print("Loaded scaler:", scaler_path)
    else:
        scaler = StandardScaler()
        joblib.dump(scaler, scaler_path)
        print("Created scaler file:", scaler_path)

    # Fit-transform training scaler if not yet fitted
    try:
        # check if scaler already fitted by calling transform on X_train
        X_train_s = scaler.transform(X_train)
    except Exception:
        X_train_s = scaler.fit_transform(X_train)
        joblib.dump(scaler, scaler_path)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # -------- SVM --------
    svm_path = os.path.join(results_root, "models", "svm.joblib")
    svm = None
    if skip_svm:
        print("⏩ Skipping SVM training")
        if os.path.exists(svm_path):
            svm = joblib.load(svm_path)
    else:
        print("\n🔹 Training SVM...")
        if svm_subset and svm_subset < len(X_train_s):
            idx = np.random.choice(len(X_train_s), svm_subset, replace=False)
            X_s, y_s = X_train_s[idx], y_train[idx]
        else:
            X_s, y_s = X_train_s, y_train

        try:
            svm = SVC(kernel="rbf", probability=True, C=2, gamma="scale")
            svm.fit(X_s, y_s)
        except Exception:
            svm = LinearSVC(max_iter=5000)
            svm.fit(X_s, y_s)
        joblib.dump(svm, svm_path)
        print("Saved SVM to", svm_path)

    # -------- XGBoost --------
    xgb_path = os.path.join(results_root, "models", "xgb.joblib")
    xgbm = None
    if skip_xgb:
        print("⏩ Skipping XGBoost training")
        if os.path.exists(xgb_path):
            xgbm = joblib.load(xgb_path)
    else:
        print("\n🔹 Training XGBoost...")
        try:
            xgbm = xgb.XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                n_jobs=1
            )
            xgbm.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
            joblib.dump(xgbm, xgb_path)
            print("Saved XGBoost to", xgb_path)
        except Exception as e:
            print("❌ XGBoost failed:", e)
            xgbm = None

    # -------- CNN (WITH CHECKPOINT + AUTO RESUME) --------
    print("\n🔹 Training Residual CNN...")

    train_gen, val_gen, _ = get_image_generators(dataset_root, img_size=img_size,
                                                 batch_size=batch_size, mode="residual", augment=augment)

    # sanity check
    sample_X, _ = train_gen[0]
    if sample_X.size == 0:
        raise RuntimeError("Empty generator returned—check dataset paths and that images exist.")
    num_maps = sample_X.shape[-1]
    input_h, input_w = sample_X.shape[1], sample_X.shape[2]
    print(f"Detected residual map size: {input_h}x{input_w}x{num_maps}")

    # Find epoch checkpoint files
    epoch_files = glob.glob(os.path.join(results_root, "models", "residualcnn_epoch_*.keras"))

    if epoch_files:
        latest_file = max(epoch_files, key=extract_epoch_from_path)
        latest_epoch = extract_epoch_from_path(latest_file)
        print(f"🔄 Resuming CNN from checkpoint: {latest_file}")
        print(f"➡️ Starting from epoch {latest_epoch + 1}")
        cnn_model = load_model(latest_file, custom_objects={"TLU": TLU})
    else:
        print("🆕 No epoch checkpoint found. Training from scratch.")
        cnn_model = build_srnet(input_size=(input_h, input_w), num_maps=num_maps)
        latest_epoch = 0

    # Callbacks: per-epoch, latest, best
    ckpt_epoch = ModelCheckpoint(
        os.path.join(results_root, "models", "residualcnn_epoch_{epoch:02d}.keras"),
        save_weights_only=False,
        save_freq="epoch",
        verbose=1
    )

    ckpt_latest = ModelCheckpoint(
        os.path.join(results_root, "models", "residualcnn_latest.keras"),
        save_weights_only=False,
        verbose=1
    )

    ckpt_best = ModelCheckpoint(
        os.path.join(results_root, "models", "residualcnn_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )

    early = EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    )

    reduce = ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        factor=0.5,
        verbose=1
    )

    # Train (resumable)
    print(f"\nStarting training: initial_epoch={latest_epoch}, epochs={epochs}")
    cnn_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        initial_epoch=latest_epoch,
        callbacks=[ckpt_epoch, ckpt_latest, ckpt_best, early, reduce],
        verbose=1
    )

    # Final save after finishing (keeps a final file)
    cnn_model.save(os.path.join(results_root, "models", "residualcnn_final.keras"))
    print("✅ CNN training finished and saved.")

    # -------- Fusion --------
    if skip_fusion:
        print("⏩ Skipping fusion classifier")
        return True

    print("\n🔹 Training Fusion meta-classifier...")

    # SVM probabilities
    if svm:
        if hasattr(svm, "predict_proba"):
            svm_probs = svm.predict_proba(X_val_s)[:, 1]
        else:
            df = svm.decision_function(X_val_s)
            svm_probs = (df - df.min()) / (df.max() - df.min() + 1e-9)
    else:
        svm_probs = np.zeros(len(X_val_s))

    # XGBoost probabilities
    if xgbm:
        xgb_probs = xgbm.predict_proba(X_val_s)[:, 1]
    else:
        xgb_probs = np.zeros(len(X_val_s))

    # CNN probabilities (use val_gen)
    cnn_probs = cnn_model.predict(val_gen).ravel()

    meta_X = np.vstack([svm_probs, xgb_probs, cnn_probs]).T
    meta_y = y_val

    meta = LogisticRegression(max_iter=2000).fit(meta_X, meta_y)
    joblib.dump(meta, os.path.join(results_root, "models", "fusion_meta.joblib"), compress=3)

    print("🎉 All models trained successfully.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="root dataset folder")
    parser.add_argument("--results", default="results")
    parser.add_argument("--img_size", type=int, default=256, help="resize residual maps to this square size (recommended 256 for CPU)")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--svm_subset", type=int, default=None)
    parser.add_argument("--augment", action="store_true", help="enable LSB augmentation during training")
    parser.add_argument("--skip_svm", action="store_true", help="skip svm training")
    parser.add_argument("--skip_xgb", action="store_true", help="skip xgb training")
    parser.add_argument("--skip_fusion", action="store_true", help="skip fusion training")
    parser.add_argument("--train_cnn_only", action="store_true", help="shortcut: skip all except CNN")
    args = parser.parse_args()

    train_all(
        args.dataset,
        results_root=args.results,
        img_size=args.img_size,
        svm_subset=args.svm_subset,
        batch_size=args.batch_size,
        epochs=args.epochs,
        augment=args.augment,
        skip_svm=args.skip_svm,
        skip_xgb=args.skip_xgb,
        skip_fusion=args.skip_fusion,
        train_cnn_only=args.train_cnn_only
    )
