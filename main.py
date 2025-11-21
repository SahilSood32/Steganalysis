# # main.py
# import argparse
# import os
# from src.train_model import train_all
# from src.evaluate_model import evaluate_all

# def main():
#     parser = argparse.ArgumentParser(description="Steganalysis Training & Evaluation Pipeline")

#     parser.add_argument("--dataset", required=True,
#                         help="Path to dataset root (must contain train/val/test folders)")

#     parser.add_argument("--results", default="results",
#                         help="Folder to store models, features & logs")

#     parser.add_argument("--img_size", type=int, default=None,
#                         help="Resize residual maps to this size (e.g., 256). For best LSB detection, keep None.")

#     parser.add_argument("--batch_size", type=int, default=4,
#                         help="Batch size for CNN training")

#     parser.add_argument("--epochs", type=int, default=30,
#                         help="Number of epochs for CNN training")

#     parser.add_argument("--svm_subset", type=int, default=None,
#                         help="Optional subset size for SVM training (None = use all)")

#     parser.add_argument("--augment", action="store_true",
#                         help="Enable LSB perturbation augmentation for CNN")

#     parser.add_argument("--no_eval", action="store_true",
#                         help="Skip evaluation step")

#     args = parser.parse_args()

#     print("\n==============================")
#     print(" 🚀 STARTING TRAINING PIPELINE")
#     print("==============================\n")

#     train_all(
#         dataset_root=args.dataset,
#         results_root=args.results,
#         img_size=args.img_size,
#         svm_subset=args.svm_subset,
#         batch_size=args.batch_size,
#         epochs=args.epochs,
#         augment=args.augment
#     )

#     if not args.no_eval:
#         print("\n==============================")
#         print(" 🧪 STARTING EVALUATION")
#         print("==============================\n")
#         evaluate_all(
#             dataset_root=args.dataset,
#             results_root=args.results,
#             img_size=args.img_size,
#             batch_size=args.batch_size
#         )

#     print("\n================================")
#     print(" 🎉 ALL TASKS COMPLETED SUCCESSFULLY")
#     print("================================\n")


# if __name__ == "__main__":
#     main()


# main.py
import argparse
from src.train_model import train_all
from src.evaluate_model import evaluate_all

def main():
    parser = argparse.ArgumentParser(description="Steganalysis Training & Evaluation Pipeline")

    parser.add_argument("--dataset", required=True,
                        help="Path to dataset root (must contain train/val/test folders)")
    parser.add_argument("--results", default="results")
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--svm_subset", type=int, default=None)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--no_eval", action="store_true")

    # NEW FLAGS
    parser.add_argument("--skip_svm", action="store_true", help="Skip SVM training")
    parser.add_argument("--skip_xgb", action="store_true", help="Skip XGBoost training")
    parser.add_argument("--skip_fusion", action="store_true", help="Skip fusion model training")
    parser.add_argument("--train_cnn_only", action="store_true",
                        help="Shortcut: automatically skip SVM, XGB, Fusion and only train CNN")

    args = parser.parse_args()

    # TRAIN CNN ONLY MODE
    if args.train_cnn_only:
        args.skip_svm = True
        args.skip_xgb = True
        args.skip_fusion = True

    print("\n🚀 Starting Training...\n")

    train_all(
        dataset_root=args.dataset,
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

    if not args.no_eval:
        print("\n🧪 Starting Evaluation...\n")
        evaluate_all(
            dataset_root=args.dataset,
            results_root=args.results,
            img_size=args.img_size,
            batch_size=args.batch_size
        )

if __name__ == "__main__":
    main()
