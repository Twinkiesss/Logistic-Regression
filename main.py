
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ

df = pd.read_csv("data/train.csv")

print("=" * 60)
print("1. АНАЛИЗ ДАТАСЕТА TITANIC")
print("=" * 60)

print("Размер датасета:", df.shape)

print("\nСтатистические характеристики:")
print(df.describe().round(3))

print("\nКоличество пропусков:")
print(df.isnull().sum())

print("\nРаспределение целевой переменной:")
print(df["Survived"].value_counts())

# 2. ВИЗУАЛИЗАЦИЯ ДАННЫХ

# Распределение возраста
plt.figure(figsize=(8, 5))
plt.hist(df["Age"].dropna(), bins=30, edgecolor="black")
plt.title("Распределение возраста пассажиров")
plt.xlabel("Возраст")
plt.ylabel("Количество")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Распределение стоимости билетов
plt.figure(figsize=(8, 5))
plt.hist(df["Fare"], bins=30, edgecolor="black")
plt.title("Распределение стоимости билетов")
plt.xlabel("Стоимость")
plt.ylabel("Количество")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Распределение целевой переменной
df["Survived"].value_counts().sort_index().plot(
    kind="bar", figsize=(7, 5), edgecolor="black"
)
plt.title("Количество выживших и погибших")
plt.xlabel("Survived (0 - погиб, 1 - выжил)")
plt.ylabel("Количество")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Выживаемость в зависимости от пола
pd.crosstab(df["Sex"], df["Survived"]).plot(
    kind="bar", figsize=(8, 5)
)
plt.title("Выживаемость в зависимости от пола")
plt.xlabel("Пол")
plt.ylabel("Количество")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Выживаемость в зависимости от класса
pd.crosstab(df["Pclass"], df["Survived"]).plot(
    kind="bar", figsize=(8, 5)
)
plt.title("Выживаемость в зависимости от класса")
plt.xlabel("Класс билета")
plt.ylabel("Количество")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 3. ПРЕДВАРИТЕЛЬНАЯ ОБРАБОТКА

y = df["Survived"].to_numpy(dtype=float)

X = df[
    ["Pclass", "Age", "SibSp", "Parch",
     "Fare", "Sex", "Embarked"]
].copy()

# Преобразование пола
X["Sex_male"] = (X["Sex"] == "male").astype(int)
X = X.drop(columns=["Sex"])

# Разделение данных 80/20
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))

train_size = int(len(X) * 0.8)

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y[train_indices]
y_test = y[test_indices]

# Заполнение пропусков медианой и модой
age_median = X_train["Age"].median()
embarked_mode = X_train["Embarked"].mode()[0]

X_train["Age"] = X_train["Age"].fillna(age_median)
X_test["Age"] = X_test["Age"].fillna(age_median)

X_train["Embarked"] = X_train["Embarked"].fillna(
    embarked_mode
)
X_test["Embarked"] = X_test["Embarked"].fillna(
    embarked_mode
)

# One-hot encoding порта посадки
for port in ["Q", "S"]:
    X_train[f"Embarked_{port}"] = (
        X_train["Embarked"] == port
    ).astype(int)

    X_test[f"Embarked_{port}"] = (
        X_test["Embarked"] == port
    ).astype(int)

X_train = X_train.drop(columns=["Embarked"])
X_test = X_test.drop(columns=["Embarked"])

# Преобразование в NumPy
X_train = X_train.to_numpy(dtype=float)
X_test = X_test.to_numpy(dtype=float)

# Стандартизация по обучающей выборке
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)
print("Количество признаков:", X_train.shape[1])

# 4. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ С НУЛЯ

class LogisticRegression:

    def __init__(self, learning_rate=0.1, iterations=5000):
        self.learning_rate = learning_rate
        self.iterations = iterations

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    # Сигмоида
    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    # Log Loss
    def log_loss(self, y_true, probabilities):
        eps = 1e-15

        probabilities = np.clip(
            probabilities, eps, 1 - eps
        )

        return -np.mean(
            y_true * np.log(probabilities)
            + (1 - y_true) * np.log(1 - probabilities)
        )

    # Вычисление вероятностей
    def predict_proba(self, X):
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    # Предсказание классов
    def predict(self, X):
        return (
            self.predict_proba(X) >= 0.5
        ).astype(int)

    # Градиентный спуск
    def fit_gradient_descent(self, X, y):

        samples, features = X.shape

        self.weights = np.zeros(features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.iterations):

            probabilities = self.predict_proba(X)

            error = probabilities - y

            dw = np.dot(X.T, error) / samples
            db = np.mean(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            current_probabilities = self.predict_proba(X)

            loss = self.log_loss(y, current_probabilities)
            self.loss_history.append(loss)

        return self

    # Метод Ньютона
    def fit_newton(self, X, y):

        samples, features = X.shape

        # Добавляем столбец единиц для свободного коэффициента
        X_extended = np.column_stack(
            (np.ones(samples), X)
        )

        theta = np.zeros(features + 1)

        self.loss_history = []

        for i in range(self.iterations):

            z = np.dot(X_extended, theta)
            probabilities = self.sigmoid(z)

            # Градиент
            gradient = (
                np.dot(X_extended.T, probabilities - y)
                / samples
            )

            # Диагональные элементы матрицы W
            weights_matrix = probabilities * (1 - probabilities)

            # Гессиан
            hessian = (
                X_extended.T
                @ (X_extended * weights_matrix[:, None])
                / samples
            )

            # Небольшая регуляризация для устойчивости
            hessian += np.eye(features + 1) * 1e-8

            # Решение системы линейных уравнений
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break

            old_loss = self.log_loss(y, probabilities)

            # Уменьшение шага, если функция потерь растет
            learning_rate = 1.0

            while learning_rate > 1e-8:

                candidate = theta - learning_rate * step

                candidate_probabilities = self.sigmoid(
                    np.dot(X_extended, candidate)
                )

                new_loss = self.log_loss(
                    y, candidate_probabilities
                )

                if new_loss <= old_loss:
                    theta = candidate
                    break

                learning_rate *= 0.5

            self.loss_history.append(
                self.log_loss(
                    y,
                    self.sigmoid(np.dot(X_extended, theta))
                )
            )

            if np.linalg.norm(gradient) < 1e-8:
                break

        self.bias = theta[0]
        self.weights = theta[1:]

        return self


# 5. МЕТРИКИ ОЦЕНКИ МОДЕЛИ

def evaluate_model(y_true, predictions, probabilities):

    # Матрица ошибок
    tp = np.sum((y_true == 1) & (predictions == 1))
    tn = np.sum((y_true == 0) & (predictions == 0))
    fp = np.sum((y_true == 0) & (predictions == 1))
    fn = np.sum((y_true == 1) & (predictions == 0))

    accuracy = (tp + tn) / len(y_true)

    precision = tp / (tp + fp) if tp + fp > 0 else 0

    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    eps = 1e-15
    probabilities = np.clip(
        probabilities, eps, 1 - eps
    )

    logloss = -np.mean(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Log Loss": logloss
    }

# 6. ИССЛЕДОВАНИЕ ГИПЕРПАРАМЕТРОВ

learning_rates = [0.01, 0.1, 0.5]
iterations_list = [500, 2000, 5000]

results = []

loss_curves = {}

print("\n" + "=" * 60)
print("ИССЛЕДОВАНИЕ ГИПЕРПАРАМЕТРОВ")
print("=" * 60)

for lr in learning_rates:

    for iterations in iterations_list:

        model = LogisticRegression(
            learning_rate=lr,
            iterations=iterations
        )

        model.fit_gradient_descent(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)

        metrics = evaluate_model(
            y_test, predictions, probabilities
        )

        results.append({
            "Method": "Gradient Descent",
            "Learning rate": lr,
            "Iterations": iterations,
            **metrics
        })

        loss_curves[(lr, iterations)] = model.loss_history

        print(
            f"\nLR={lr}, Iterations={iterations}"
        )

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")


# 7. СРАВНЕНИЕ МЕТОДОВ ОПТИМИЗАЦИИ

newton_iterations = [5, 10, 20, 50]

print("\n" + "=" * 60)
print("МЕТОД НЬЮТОНА")
print("=" * 60)

newton_losses = {}

for iterations in newton_iterations:

    model = LogisticRegression(iterations=iterations)

    model.fit_newton(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    metrics = evaluate_model(
        y_test, predictions, probabilities
    )

    results.append({
        "Method": "Newton",
        "Learning rate": "-",
        "Iterations": iterations,
        **metrics
    })

    newton_losses[iterations] = model.loss_history

    print(f"\nIterations={iterations}")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

# 8. СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ

results_df = pd.DataFrame(results)

print("\n" + "=" * 80)
print("СРАВНЕНИЕ ВСЕХ ЭКСПЕРИМЕНТОВ")
print("=" * 80)

print(results_df.round(4).to_string(index=False))

# Лучший результат по F1-score
best_result = results_df.loc[
    results_df["F1-score"].idxmax()
]

print("\nЛУЧШАЯ КОНФИГУРАЦИЯ:")
print(best_result.to_string())

# 9. ГРАФИКИ ИССЛЕДОВАНИЯ

# Сходимость градиентного спуска
plt.figure(figsize=(9, 5))

for lr in learning_rates:

    history = loss_curves[(lr, 5000)]

    plt.plot(
        history,
        label=f"Learning rate = {lr}"
    )

plt.title("Сходимость градиентного спуска")
plt.xlabel("Итерации")
plt.ylabel("Log Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Влияние гиперпараметров на F1-score
plt.figure(figsize=(9, 5))

gd_results = results_df[
    results_df["Method"] == "Gradient Descent"
]

for lr in learning_rates:

    subset = gd_results[
        gd_results["Learning rate"] == lr
    ]

    plt.plot(
        subset["Iterations"],
        subset["F1-score"],
        marker="o",
        label=f"LR = {lr}"
    )

plt.title("Влияние гиперпараметров на F1-score")
plt.xlabel("Количество итераций")
plt.ylabel("F1-score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Сравнение методов оптимизации
plt.figure(figsize=(9, 5))

newton_results = results_df[
    results_df["Method"] == "Newton"
]

plt.plot(
    newton_results["Iterations"],
    newton_results["F1-score"],
    marker="o",
    label="Метод Ньютона"
)

gd_best = gd_results.loc[
    gd_results["F1-score"].idxmax()
]

plt.axhline(
    gd_best["F1-score"],
    linestyle="--",
    label="Лучший градиентный спуск"
)

plt.title("Сравнение методов оптимизации")
plt.xlabel("Количество итераций Ньютона")
plt.ylabel("F1-score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# График изменения Log Loss метода Ньютона
plt.figure(figsize=(9, 5))

for iterations, history in newton_losses.items():

    plt.plot(
        range(1, len(history) + 1),
        history,
        marker="o",
        label=f"Итерации = {iterations}"
    )

plt.title("Сходимость метода Ньютона")
plt.xlabel("Итерации")
plt.ylabel("Log Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 10. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ

results_df.to_csv(
    "results_logistic_regression.csv",
    index=False
)

print("\nРезультаты сохранены в results_logistic_regression.csv")

print("\nЛабораторная работа завершена!")
