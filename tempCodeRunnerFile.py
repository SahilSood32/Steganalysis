from src.train_model import train_model
from src.evaluate_model import evaluate_model

if __name__ == "__main__":
    dataset_path = r"D:\archiveee"

    print("🚀 Training Custom CNN model...")
    custom_model_path = train_model(dataset_path, use_resnet=False)

    print("\n🔍 Evaluating Custom CNN model...")
    evaluate_model(custom_model_path, test_dir=f"{dataset_path}/test")

    print("\n=========================================\n")

    print("🚀 Training ResNet34 model...")
    resnet_model_path = train_model(dataset_path, use_resnet=True)

    print("\n🔍 Evaluating ResNet34 model...")
    evaluate_model(resnet_model_path, test_dir=f"{dataset_path}/test")
