import kagglehub
import os
import matplotlib.pyplot as plt

def count_training_set(counts: dict):
    total_train_imgs = sum(counts.values())
    print("\nNumber of training images in each emotion class")
    for emotion, count in counts.items():
        print(f"{emotion}: {count}")
    print(f"Total training images: {total_train_imgs}")

def plot_training_set(counts: dict):
    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.bar(counts.keys(), counts.values())
    plt.title("FER-2013 Training Set: Images per Class")
    plt.xlabel("Emotion")
    plt.ylabel("Number of images")
    for i, (emotion, count) in enumerate(counts.items()):
        plt.text(i, count + 50, str(count), ha="center")
    plt.tight_layout()
    plt.savefig("results/class_distribution.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    # download latest version of the FER-2013 dataset
    path = kagglehub.dataset_download("msambare/fer2013", output_dir="data/")
    print(f"Path to dataset files: {path}")

    # get the training set and count the categories of images in each
    root = "data/train"
    counts = {}
    for emotion in sorted(os.listdir(root)):
        counts[emotion] = len(os.listdir(os.path.join(root, emotion)))

    count_training_set(counts)
    plot_training_set(counts)