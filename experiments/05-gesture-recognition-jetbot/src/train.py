# Task 5 - train the gesture network on data.csv and keep the best weights.
# The best-validation weights are saved as model.pt (NOT model.pth).
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import GestureNet

CLASSES = ["stop", "left", "right", "forward", "backward"]
BATCH_SIZE = 64        # 16 ~ 128
NUM_EPOCHS = 50        # 10 ~ 100
LEARNING_RATE = 1e-3   # 1e-4 ~ 1e-2
VAL_SPLIT = 0.2        # 0.1 ~ 0.3
PATIENCE = 10          # early stopping rounds
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(csv_path="data.csv"):
    data = pd.read_csv(csv_path)
    labels = data.pop("label")
    features = data.values.astype(np.float32)
    targets = np.array([CLASSES.index(v) for v in labels], dtype=np.int64)
    return features, targets


def train_model(features, targets):
    x_train, x_val, y_train, y_val = train_test_split(
        features, targets, test_size=VAL_SPLIT, random_state=42, stratify=targets)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train),
                                            torch.from_numpy(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_x = torch.from_numpy(x_val).to(DEVICE)
    val_y = torch.from_numpy(y_val).to(DEVICE)

    net = GestureNet(len(CLASSES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)

    best_acc, best_epoch, stale = 0.0, 0, 0
    for epoch in range(NUM_EPOCHS):
        net.train()
        running = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(net(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            running += loss.item() * batch_x.size(0)

        net.eval()
        with torch.no_grad():
            logits = net(val_x)
            val_loss = criterion(logits, val_y).item()
            acc = (logits.argmax(1) == val_y).float().mean().item()
        print("epoch %3d | train loss %.4f | val loss %.4f | val acc %.4f"
              % (epoch + 1, running / len(x_train), val_loss, acc))

        if acc > best_acc:
            best_acc, best_epoch, stale = acc, epoch + 1, 0
            # Save the weights of the best validation accuracy, as model.pt.
            torch.save(net.state_dict(), "model.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                print("early stop at epoch", epoch + 1)
                break

    print("best val acc %.4f at epoch %d, saved to model.pt" % (best_acc, best_epoch))
    return net


def train_test():
    features, targets = load_data()
    print("dataset:", features.shape, "classes:", CLASSES)
    train_model(features, targets)


def confusion_matrix_block():
    """Load model.pt and print + plot the confusion matrix of all five classes."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    features, targets = load_data()
    net = GestureNet(len(CLASSES)).to(DEVICE)
    net.load_state_dict(torch.load("model.pt", map_location=DEVICE))
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(features).to(DEVICE))
        preds = logits.argmax(1).cpu().numpy()

    matrix = confusion_matrix(targets, preds)
    print(matrix)
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title("gesture confusion matrix")
    plt.show()


if __name__ == "__main__":
    train_test()
    # After training, comment out train_test() above and use:
    # confusion_matrix_block()
