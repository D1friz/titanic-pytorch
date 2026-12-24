# Titanic: нейросеть на PyTorch

Бинарная классификация выживания пассажиров Titanic полносвязной сетью.

## Структура
| Файл | Что делает |
|---|---|
| `dataset_preparation.py` | чтение CSV, one-hot, медиана Age, MinMaxScaler, split 534/178/179 |
| `functions_models.py` | сборка сети, обучение, accuracy, подбор по правилу SE |
| `search.py` | подбор lr + epochs → batch → топология, пишет `config.json` |
| `train_final.py` | обучение по `config.json`, сохраняет модель и предобработку в `models/` |
| `inference.py` | прогноз для нового пассажира |

## Запуск
```bash
pip install -r requirements.txt
# положить titanic.csv в data/titanic/
python search.py        # необязательно, config.json уже есть
python train_final.py
python inference.py
```

## Результат
Сеть 10 → 8 → 1 (ReLU), Adam lr 0.1, 25 эпох, batch 128.
Test accuracy 79.9% против baseline 58.7%.
Все варианты гиперпараметров оказались в пределах шума valid (SE ≈ 0.028).
