import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.dummy import DummyClassifier
import math
from dataset_preparation import load_data


# ---------- Функции ----------

def make_model(n_in, hidden):
    """Собрать сеть: n_in входов, скрытые слои из списка hidden, 1 выход (логит)."""
    layers = []
    prev = n_in
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train(X_train, y_train, hidden, lr, epochs, batch_size, seed=42):
    """Обучить сеть с заданными настройками и вернуть её."""
    torch.manual_seed(seed)
    model = make_model(X_train.shape[1], hidden)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train.unsqueeze(1)),
                        batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def accuracy(model, X, y):
    """Доля верных ответов при пороге 0.5."""
    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(X)) > 0.5).float().squeeze(1)
    return (pred == y).float().mean().item()

def mean_valid_acc(X_train, y_train, X_valid, y_valid, hidden, lr, epochs, batch_size, seeds=(1, 2, 3)):
    """Обучить с каждым seed и вернуть среднюю accuracy на valid."""
    accs = []
    for seed in seeds:
        model = train(X_train, y_train, hidden, lr, epochs, batch_size, seed=seed)
        accs.append(accuracy(model, X_valid, y_valid))
    return sum(accs) / len(accs)


def pick(rows, n_valid):
    """rows: список (настройка, accuracy, стоимость).
    Правило SE: среди равных лучшему взять самую дешёвую."""
    best = None
    for row in rows:
        if best is None or row[1] > best[1]:
            best = row
    se = math.sqrt(best[1] * (1 - best[1]) / n_valid)

    chosen = None
    for row in rows:
        if best[1] - row[1] <= se:
            if chosen is None or row[2] < chosen[2]:
                chosen = row
    print(f"  лучшее {best[0]} {best[1]:.3f}, SE {se:.3f}, выбрано {chosen[0]} {chosen[1]:.3f}")
    return chosen