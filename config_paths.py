"""
Constantes de caminhos compartilhados entre scripts (CSV, DB, modelo).
Permite rodar os módulos a partir do diretório do projeto sem depender do CWD.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV_CLINICO = BASE_DIR / "dados_clinicos.csv"
DB_PATH = BASE_DIR / "clinica.db"
MODELO_PATH = BASE_DIR / "modelo_clinico.pkl"
