import torch.nn as nn

# make two models--one with batch normalization and one without
def make_custom_cnn(num_classes = 7, batchnorm = False):
    if batchnorm:
        return nn.Sequential(
            # input: 1 x 48 x 48
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 32 x 24 x 24

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 64 x 12 x 12

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 128 x 6 x 6

            nn.Flatten(),                     # 128 * 6 * 6 = 4608
            nn.Linear(4608, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),      # 7 logits (no softmax)
        )
    else:
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 32 x 24 x 24

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 64 x 12 x 12

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                  # 128 x 6 x 6

            nn.Flatten(),                     # 4608
            nn.Linear(4608, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

if __name__ == "__main__":
    model = make_custom_cnn(batchnorm=True)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    print(model)
