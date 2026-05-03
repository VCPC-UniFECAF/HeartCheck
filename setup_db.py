#!/usr/bin/env python3
"""
Fase 3 — Criação do SQLite `clinica.db`, tabelas e carga inicial.

- usuarios: credenciais com senha em hash bcrypt.
- pacientes: importa nome e idade a partir de `dados_clinicos.csv`.
- exames: lançamentos com resultado da IA (preenchido pelo app).
- limites_risco: thresholds para referência visual na gestão de exames.
"""
from __future__ import annotations

import sqlite3
import sys

import bcrypt
import pandas as pd

from config_paths import CSV_CLINICO, DB_PATH

DEFAULT_USER = "admin"
DEFAULT_PASSWORD_PLAIN = "admin123"

SQL_SCHEMA = """
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS exames;
DROP TABLE IF EXISTS limites_risco;
DROP TABLE IF EXISTS pacientes;
DROP TABLE IF EXISTS usuarios;

CREATE TABLE usuarios (
    user TEXT PRIMARY KEY NOT NULL,
    password TEXT NOT NULL
);

CREATE TABLE pacientes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nome TEXT NOT NULL,
    idade INTEGER NOT NULL
);

CREATE TABLE exames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    id_paciente INTEGER NOT NULL,
    glicose REAL NOT NULL,
    pressao REAL NOT NULL,
    imc REAL NOT NULL,
    colesterol REAL NOT NULL,
    resultado_ia TEXT,
    FOREIGN KEY (id_paciente) REFERENCES pacientes(id) ON DELETE CASCADE
);

CREATE TABLE limites_risco (
    indicador TEXT PRIMARY KEY NOT NULL,
    limite_alerta REAL NOT NULL,
    descricao TEXT
);
"""


def _hash_password(plain: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(plain.encode("utf-8"), salt).decode("utf-8")


def main() -> None:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(SQL_SCHEMA)

        pw_hash = _hash_password(DEFAULT_PASSWORD_PLAIN)
        conn.execute(
            "INSERT INTO usuarios (user, password) VALUES (?, ?)",
            (DEFAULT_USER, pw_hash),
        )

        # Limites iniciais (valores típicos de alerta clínico simplificado)
        defaults = [
            ("glicose", 126.0, "Glicemia em jejum mg/dL — acima indica hiperglicemia típica"),
            ("pressao", 140.0, "PAS mmHg — limiar comum para hipertensão estágio 1"),
            ("imc", 30.0, "IMC — obesidade grau I"),
            ("colesterol", 240.0, "Colesterol total mg/dL — limiar elevado"),
        ]
        conn.executemany(
            "INSERT INTO limites_risco (indicador, limite_alerta, descricao) VALUES (?,?,?)",
            defaults,
        )

        if not CSV_CLINICO.is_file():
            print(
                f"Aviso: {CSV_CLINICO} não encontrado. Pacientes não importados.",
                file=sys.stderr,
            )
        else:
            df = pd.read_csv(CSV_CLINICO)
            if "nome" not in df.columns or "idade" not in df.columns:
                print(
                    "CSV sem colunas 'nome' ou 'idade'. Execute gerar_dados.py novamente.",
                    file=sys.stderr,
                )
            else:
                rows = [
                    (str(r["nome"]), int(r["idade"]))
                    for _, r in df.iterrows()
                    if pd.notna(r.get("nome")) and pd.notna(r.get("idade"))
                ]
                conn.executemany(
                    "INSERT INTO pacientes (nome, idade) VALUES (?, ?)",
                    rows,
                )
                print(f"Importados {len(rows)} pacientes a partir do CSV.")

        conn.commit()
        conn.close()
        print(f"Banco criado em: {DB_PATH}")
        print(f"Usuário padrão: {DEFAULT_USER} / senha: {DEFAULT_PASSWORD_PLAIN}")
    except sqlite3.Error as e:
        print(f"Erro SQLite: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"Erro de I/O: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Erro inesperado: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
