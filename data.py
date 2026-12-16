# import numpy as np
# import matplotlib.pyplot as plt
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms

# torch.manual_seed(0)
# np.random.seed(0)

# code from demo_cnn_pytorch.ipynb in class
# if torch.cuda.is_available():
#     device = "cuda"
# elif torch.backends.mps.is_available():
#     device = "mps"
# else:
#     device = "cpu"

# print("PyTorch:", torch.__version__)
# print("Using device:", device)

# transform = transforms.ToTensor()



# define class names and label indices


# load data from disk (prereq: have data downloaded onto folder)
# preprocess the data

import os
import kagglehub
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
SEED = 0

def download_data(dest=DATA_DIR):
    # skip the download if the dataset is already in the project
    if os.path.isdir(os.path.join(dest, "train")):
        return dest
    kagglehub.dataset_download("msambare/fer2013", output_dir=dest)
    return dest

# training transforms: preprocessing + light augmentation
train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# validation/test transforms: preprocessing only, never augmented
eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

def get_loaders(batch_size=64, augment=True):
    download_data()

    train_tf_used = train_tf if augment else eval_tf

    # two views of the train folder: one for training, one plain for validation
    train_full = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tf_used)
    val_full = datasets.ImageFolder(f"{DATA_DIR}/train", transform=eval_tf)
    test_set = datasets.ImageFolder(f"{DATA_DIR}/test", transform=eval_tf)

    # stratified 80/20 split with a fixed seed so it's reproducible
    idx = list(range(len(train_full)))
    train_idx, val_idx = train_test_split(
        idx, test_size=0.2, stratify=train_full.targets, random_state=SEED
    )

    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    return train_loader, val_loader, test_loader, train_full.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_loaders()
    print(classes)
    print(f"{len(train_loader.dataset)}, {len(val_loader.dataset)}, {len(test_loader.dataset)}")
    x, y = next(iter(train_loader))
    print(f"x.shape: {x.shape}, y.shape: {y.shape}")