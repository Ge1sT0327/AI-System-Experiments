# Gesture recognition network used by task 5.
# Input: 63 MediaPipe keypoint features (21 landmarks x y z).
# Output: 5 gesture classes.
import torch.nn as nn


class GestureNet(nn.Module):
    """Small fully connected network for keypoint classification."""

    def __init__(self, num_classes=5):
        super(GestureNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        # x: (batch, 63) float tensor of flattened hand landmarks.
        return self.classifier(x)


class GestureCNN(nn.Module):
    """Optional variant: reshape the 21 landmarks into a 1D 'image' of 21 rows."""

    def __init__(self, num_classes=5):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.view(-1, 3, 21)          # 63 features -> 3 channels x 21 landmarks
        x = self.features(x).flatten(1)
        return self.classifier(x)
