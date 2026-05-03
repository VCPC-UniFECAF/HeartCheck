#!/usr/bin/env python3
"""
Fase 1 — Geração de dados sintéticos para treino e carga inicial no SQLite.

Gera `dados_clinicos.csv` com ~1000 registros: indicadores clínicos correlacionados
com o risco (target Normal / Alerta), além de nome e idade para popular `pacientes`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config_paths import CSV_CLINICO

RNG = np.random.default_rng(42)

NOMES = [
    "Ana Silva",
    "Bruno Costa",
    "Carla Mendes",
    "Diego Oliveira",
    "Elena Souza",
    "Felipe Ramos",
    "Gabriela Lima",
    "Henrique Alves",
    "Isabela Freitas",
    "João Pereira",
    "Karina Duarte",
    "Lucas Martins",
    "Mariana Rocha",
    "Nicolas Barbosa",
    "Olivia Nunes",
    "Paulo Cardoso",
    "Quitéria Dias",
    "Rafael Gomes",
    "Sofia Teixeira",
    "Thiago Moura",
]


def _synthetic_row() -> dict:
    """Gera uma linha com regras aproximadas de risco + ruído (simula hospital)."""
    idade = int(RNG.integers(22, 88))
    # Perfis base
    perfil_alto = RNG.random() < 0.35

    if perfil_alto:
        glicose = float(RNG.normal(155, 22))
        pressao = float(RNG.normal(148, 12))
        imc = float(RNG.normal(31.5, 3.5))
        colesterol = float(RNG.normal(245, 28))
        prob_alerta = 0.82
    else:
        glicose = float(RNG.normal(98, 14))
        pressao = float(RNG.normal(118, 10))
        imc = float(RNG.normal(24.5, 2.8))
        colesterol = float(RNG.normal(195, 22))
        prob_alerta = 0.12

    # Ruído de medição
    glicose = max(65.0, min(320.0, glicose + RNG.normal(0, 8)))
    pressao = max(85.0, min(200.0, pressao + RNG.normal(0, 6)))
    imc = max(17.0, min(48.0, imc + RNG.normal(0, 1.2)))
    colesterol = max(120.0, min(380.0, colesterol + RNG.normal(0, 15)))

    # Idade modula levemente o risco
    if idade > 70:
        prob_alerta += 0.08

    alvo = "Alerta" if RNG.random() < prob_alerta else "Normal"
    nome = f"{RNG.choice(NOMES)} {RNG.integers(1, 99)}"

    return {
        "nome": nome,
        "idade": idade,
        "glicose": round(glicose, 1),
        "pressao": round(pressao, 1),
        "imc": round(imc, 2),
        "colesterol": round(colesterol, 1),
        "target": alvo,
    }


def main(n_registros: int = 1000) -> None:
    try:
        linhas = [_synthetic_row() for _ in range(n_registros)]
        df = pd.DataFrame(linhas)
        df.to_csv(CSV_CLINICO, index=False, encoding="utf-8")
        print(f"Arquivo gerado com sucesso: {CSV_CLINICO}")
        print(df["target"].value_counts())
    except OSError as e:
        print(f"Erro ao gravar CSV: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Erro inesperado na geração: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
