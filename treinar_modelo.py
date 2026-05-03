#!/usr/bin/env python3
"""
Fase 2 — Treinamento do classificador e exportação do modelo com joblib.

Lê `dados_clinicos.csv`, treina Random Forest e salva `modelo_clinico.pkl`.
As colunas de features DEVEM coincidir com o formulário Streamlit e com a tabela `exames`.
"""
from __future__ import annotations

import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config_paths import CSV_CLINICO, MODELO_PATH

# Ordem fixa: idêntica ao que o app.py envia ao modelo
FEATURE_COLS = ["glicose", "pressao", "imc", "colesterol"]
TARGET_COL = "target"


def main() -> None:
    try:
        df = pd.read_csv(CSV_CLINICO)
    except FileNotFoundError:
        print(
            f"Arquivo não encontrado: {CSV_CLINICO}. Execute primeiro: python gerar_dados.py",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as e:
        print(f"Erro ao ler CSV: {e}", file=sys.stderr)
        sys.exit(1)

    faltando = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if faltando:
        print(f"Colunas ausentes no CSV: {faltando}", file=sys.stderr)
        sys.exit(1)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(str)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
    except ValueError as e:
        print(f"Erro no split (verifique se há classes suficientes): {e}", file=sys.stderr)
        sys.exit(1)

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), FEATURE_COLS)],
        remainder="drop",
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
    )
    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", clf),
        ]
    )

    try:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
    except Exception as e:
        print(f"Erro no treinamento: {e}", file=sys.stderr)
        sys.exit(1)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n=== Métricas de avaliação (conjunto de teste) ===")
    print(f"Acurácia: {acc:.4f}")
    print(f"F1 (weighted): {f1:.4f}")
    print("\nMatriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred, zero_division=0))

    artefato = {
        "pipeline": pipeline,
        "feature_names": FEATURE_COLS,
        "classes": list(pipeline.classes_),
    }

    try:
        joblib.dump(artefato, MODELO_PATH)
        print(f"\nModelo salvo em: {MODELO_PATH}")
    except OSError as e:
        print(f"Erro ao salvar modelo: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
