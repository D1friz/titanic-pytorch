import math
from sklearn.dummy import DummyClassifier
from dataset_preparation import load_data
import functions_models as fm
import json
from pathlib import Path

# 0. Данные
X_train, y_train, X_valid, y_valid, X_test, y_test, prep = load_data()
n_valid = len(y_valid)

# Начальные настройки, пока не подобраны
hidden = [8]
batch_size = 64

# 1. Подбор lr вместе с epochs
rows = []
for lr in [0.1, 0.01, 0.001]:
    for epochs in [25, 50, 100]:
        acc = fm.mean_valid_acc(X_train, y_train, X_valid, y_valid, hidden, lr, epochs, batch_size)
        setting = (lr, epochs)
        cost = epochs
        rows.append((setting, acc, cost))
        print("lr", lr, "epochs", epochs, "accuracy", round(acc, 3))

chosen = fm.pick(rows, n_valid)
setting = chosen[0]
lr = setting[0]
epochs = setting[1]

# 2. Подбор batch_size
rows = []
for batch_size in [16, 32, 64, 128]:
    acc = fm.mean_valid_acc(X_train, y_train, X_valid, y_valid, hidden, lr, epochs, batch_size)
    batches_per_epoch = math.ceil(len(y_train) / batch_size)
    steps = epochs * batches_per_epoch
    rows.append((batch_size, acc, steps))
    print("batch", batch_size, "accuracy", round(acc, 3), "шагов", steps)

chosen = fm.pick(rows, n_valid)
batch_size = chosen[0]

# 3. Подбор топологии
candidates = []
for n_layers in [1, 2]:
    for width in [8, 16, 32]:
        candidates.append([width] * n_layers)

rows = []
for h in candidates:
    acc = fm.mean_valid_acc(X_train, y_train, X_valid, y_valid, h, lr, epochs, batch_size)
    model = fm.make_model(X_train.shape[1], h)
    n_params = 0
    for p in model.parameters():
        n_params += p.numel()
    rows.append((h, acc, n_params))
    print("hidden", h, "accuracy", round(acc, 3), "параметров", n_params)

chosen = fm.pick(rows, n_valid)
hidden = chosen[0]

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

best_config = {
    "hidden": hidden,
    "lr": lr,
    "epochs": epochs,
    "batch_size": batch_size,
    "seed": 42,
}
with open(CONFIG_PATH, "w") as f:
    json.dump(best_config, f, indent=4)
print("настройки сохранены:", CONFIG_PATH)