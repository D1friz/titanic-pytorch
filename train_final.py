from pathlib import Path
import json

import torch
import joblib
from sklearn.dummy import DummyClassifier

from dataset_preparation import load_data
import functions_models as fm


# Пути: всё рядом с этим файлом
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "titanic_net.pt"
PREP_PATH = MODELS_DIR / "preprocessing.joblib"

# 0. Настройки, которые сохранил search.py
with open(CONFIG_PATH) as f:
    config = json.load(f)
print("настройки:", config)

# 1. Данные
X_train, y_train, X_valid, y_valid, X_test, y_test, prep = load_data()

# 2. Обучение с настройками из config.json
model = fm.train(X_train, y_train, config["hidden"], config["lr"], config["epochs"], config["batch_size"], seed=config["seed"])

# 3. Проверка на valid и один раз на test
valid_acc = fm.accuracy(model, X_valid, y_valid)
test_acc = fm.accuracy(model, X_test, y_test)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
base_acc = dummy.score(X_test, y_test)

print("valid:", round(valid_acc, 3))
print("test: сеть", round(test_acc, 3), "baseline", round(base_acc, 3))

# 4. Сохранение: веса и топология вместе
MODELS_DIR.mkdir(exist_ok=True)
checkpoint = {
    "state_dict": model.state_dict(),
    "n_in": X_train.shape[1],
    "hidden": config["hidden"],
}
torch.save(checkpoint, MODEL_PATH)
print("сохранено:", MODEL_PATH)

# 5. Сохранение предобработки: медиана, scaler, колонки
joblib.dump(prep, PREP_PATH)
print("сохранено:", PREP_PATH)