import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent  # папка, где лежит этот файл
DATA_PATH = BASE_DIR / "data" / "titanic" / "titanic.csv"  # папка data лежит рядом с этим файлом


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = pd.get_dummies(df, columns=["Embarked", "Sex"], dtype=int)
    y = df["Survived"]
    X = df.drop(columns=["Survived", "PassengerId", "Ticket", "Cabin", "Name"])
    columns = list(X.columns)  # порядок колонок, нужен для новых пассажиров

    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_valid, y_train, y_valid = train_test_split(X_tv, y_tv, test_size=0.25, random_state=42)

    median_age = X_train["Age"].median()
    for part in (X_train, X_valid, X_test):
        part["Age"] = part["Age"].fillna(median_age)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_valid = scaler.transform(X_valid)
    X_test = scaler.transform(X_test)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    X_valid = torch.tensor(X_valid, dtype=torch.float32)
    y_valid = torch.tensor(y_valid.to_numpy(), dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32)

    # всё, что нужно, чтобы обработать нового пассажира так же, как train
    prep = {
        "median_age": median_age,
        "scaler": scaler,
        "columns": columns,
    }

    return X_train, y_train, X_valid, y_valid, X_test, y_test, prep


if __name__ == "__main__":
    X_train, y_train, X_valid, y_valid, X_test, y_test, prep = load_data()
    print(X_train.shape, X_valid.shape, X_test.shape)
    print(prep["median_age"], prep["columns"])