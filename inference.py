from pathlib import Path

import pandas as pd
import torch
import joblib

import functions_models as fm


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "titanic_net.pt"
PREP_PATH = BASE_DIR / "models" / "preprocessing.joblib"

# 1. Загрузить модель: собрать пустую сеть и положить в неё веса
checkpoint = torch.load(MODEL_PATH)
model = fm.make_model(checkpoint["n_in"], checkpoint["hidden"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# 2. Загрузить предобработку
prep = joblib.load(PREP_PATH)


def predict(passenger):
    """passenger: словарь с сырыми данными одного пассажира.
    Возвращает вероятность выживания от 0 до 1."""
    df = pd.DataFrame([passenger])                                  # одна строка
    df = pd.get_dummies(df, columns=["Embarked", "Sex"], dtype=int)
    df = df.reindex(columns=prep["columns"], fill_value=0)          # те же 10 колонок, недостающие = 0
    df["Age"] = df["Age"].fillna(prep["median_age"])                # пропуск -> медиана train
    x = prep["scaler"].transform(df)                                # тот же scaler, что на train
    x = torch.tensor(x, dtype=torch.float32)                        # форма (1, 10)

    with torch.no_grad():
        logit = model(x)                                            # форма (1, 1)
        p = torch.sigmoid(logit).item()
    return p


if __name__ == "__main__":
    passengers = [
        {"Pclass": 1, "Sex": "female", "Age": 30, "SibSp": 0, "Parch": 0, "Fare": 80.0, "Embarked": "C"},
        {"Pclass": 3, "Sex": "male", "Age": 25, "SibSp": 0, "Parch": 0, "Fare": 7.25, "Embarked": "S"},
        {"Pclass": 3, "Sex": "male", "Age": None, "SibSp": 0, "Parch": 0, "Fare": 7.75, "Embarked": "Q"},
    ]
    for passenger in passengers:
        p = predict(passenger)
        answer = "выжил" if p > 0.5 else "не выжил"
        print(passenger["Pclass"], passenger["Sex"], passenger["Age"], "->", round(p, 3), answer)