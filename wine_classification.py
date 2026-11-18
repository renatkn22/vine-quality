# -*- coding: utf-8 -*-
"""Порівняння простих методів класифікації: якість вина (червоне + біле).

Запуск: python wine_classification.py <каталог_з_csv> <каталог_для_рисунків>
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

SEED = 42
DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."

# ---------- 1. Завантаження та підготовка даних ----------
red = pd.read_csv(f"{DATA}/winequality-red.csv", sep=";")
white = pd.read_csv(f"{DATA}/winequality-white.csv", sep=";")
red["type"], white["type"] = "red", "white"   # тип вина (для обліку)
df = pd.concat([red, white], ignore_index=True)
print("Усього рядків:", len(df), "| дублікатів:", df.duplicated().sum(),
      "| пропусків:", df.isna().sum().sum())
df = df.drop_duplicates().reset_index(drop=True)   # дублікати -> витік даних

FEATS = [c for c in df.columns if c not in ("quality", "type")]


def to_class(q):
    """3-5 -> 0 (низька), 6 -> 1 (середня), 7-9 -> 2 (висока)."""
    return 0 if q <= 5 else (1 if q == 6 else 2)


df["cls"] = df["quality"].map(to_class)
X, y = df[FEATS].values, df["cls"].values

# Єдине стратифіковане розбиття train/test для всіх методів
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def pipe(model):
    """Стандартизація ознак (z-score) + модель в одному конвеєрі."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


# ---------- 2. Побудова моделей та підбір гіперпараметрів ----------
models = {}
grid = GridSearchCV(
    pipe(LogisticRegression(max_iter=2000, random_state=SEED)),
    {"model__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1_macro")
models["Логістична регресія"] = grid.fit(Xtr, ytr).best_estimator_
print("LR:", grid.best_params_, round(grid.best_score_, 4))

models["Наївний Баєс"] = pipe(GaussianNB()).fit(Xtr, ytr)

grid = GridSearchCV(
    pipe(KNeighborsClassifier()),
    {"model__n_neighbors": list(range(1, 41, 2))}, cv=cv,
    scoring="f1_macro")
models["k-NN"] = grid.fit(Xtr, ytr).best_estimator_
print("k-NN:", grid.best_params_, round(grid.best_score_, 4))

grid = GridSearchCV(
    pipe(DecisionTreeClassifier(random_state=SEED)),
    {"model__max_depth": list(range(1, 16))}, cv=cv, scoring="f1_macro")
models["Дерево рішень"] = grid.fit(Xtr, ytr).best_estimator_
print("Дерево:", grid.best_params_, round(grid.best_score_, 4))

# ---------- 3. Оцінювання на тестовій вибірці ----------
rows, cms = [], {}
for name, m in models.items():
    p = m.predict(Xte)
    cms[name] = confusion_matrix(yte, p)
    rows.append({
        "Модель": name,
        "Accuracy": accuracy_score(yte, p),
        "Precision (macro)": precision_score(yte, p, average="macro"),
        "Recall (macro)": recall_score(yte, p, average="macro"),
        "F1 (macro)": f1_score(yte, p, average="macro"),
        "F1 (weighted)": f1_score(yte, p, average="weighted"),
    })
    print(name)
    print(classification_report(yte, p, digits=3))
res = pd.DataFrame(rows).set_index("Модель").round(4)
print(res)

# Базова модель: завжди прогнозує найчастіший клас
base = np.full_like(yte, 1)
print("Baseline:", accuracy_score(yte, base), f1_score(yte, base,
                                                       average="macro"))

# Стабільність: 5-блокова перехресна перевірка на всьому наборі
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, scoring="f1_macro")
    print(name, "CV macro F1 = %.4f +- %.4f" % (s.mean(), s.std()))

# ---------- 4. Візуалізація ----------
# Рис. 2.1 - розподіл класів
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(df["quality"].value_counts().sort_index().index.astype(str),
          df["quality"].value_counts().sort_index().values)
ax[1].bar(["низька", "середня", "висока"],
          df["cls"].value_counts().sort_index().values)
plt.savefig(f"{OUT}/fig_2_1.png"); plt.close()

# Рис. 2.2 - кореляції
plt.figure(figsize=(9, 7.5))
sns.heatmap(df[FEATS + ["quality"]].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", center=0)
plt.savefig(f"{OUT}/fig_2_2.png"); plt.close()

# Рис. 2.3 - матриці неточностей
fig, axs = plt.subplots(2, 2, figsize=(9, 8))
for ax, (name, cm) in zip(axs.ravel(), cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(name)
plt.savefig(f"{OUT}/fig_2_3.png"); plt.close()

# Рис. 2.4 - порівняння метрик
res.iloc[:, :4].plot(kind="bar", figsize=(10, 4.5), ylim=(0, 1))
plt.savefig(f"{OUT}/fig_2_4.png"); plt.close()

# Рис. 2.5 - важливість ознак дерева (Gini)
tree = models["Дерево рішень"].named_steps["model"]
imp = pd.Series(tree.feature_importances_, index=FEATS).sort_values()
imp.plot(kind="barh", figsize=(8, 4.8))
plt.tight_layout(); plt.savefig(f"{OUT}/fig_2_5.png"); plt.close()
print("Глибина дерева:", tree.get_depth(), "листків:", tree.get_n_leaves())
print(imp.sort_values(ascending=False).round(4))

# Рис. 2.6 - перестановкова важливість (LR та k-NN)
for name in ["Логістична регресія", "k-NN"]:
    r = permutation_importance(models[name], Xte, yte, scoring="f1_macro",
                               n_repeats=10, random_state=SEED)
    print(name, dict(zip(FEATS, r.importances_mean.round(4))))
