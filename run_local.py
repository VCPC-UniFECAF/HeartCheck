#!/usr/bin/env python3
"""
Utilitário para subir o Streamlit e (opcionalmente) expor a porta 8501 com pyngrok.

Uso típico:
  1) pip install -r requirements.txt
  2) python gerar_dados.py && python treinar_modelo.py && python setup_db.py
  3) python run_local.py              # apenas Streamlit
  4) NGROK_AUTHTOKEN=seu_token python run_local.py --ngrok

O token do ngrok obtém-se em https://dashboard.ngrok.com/get-started/your-authtoken
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def run_streamlit() -> int:
    """Inicia o servidor Streamlit na porta padrão 8501."""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(BASE / "app.py"),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    print("Iniciando Streamlit em http://localhost:8501 ...")
    try:
        return subprocess.call(cmd, cwd=str(BASE))
    except KeyboardInterrupt:
        return 0
    except OSError as e:
        print(f"Erro ao executar Streamlit: {e}", file=sys.stderr)
        return 1


def run_ngrok_tunnel() -> None:
    """Abre túnel HTTPS para localhost:8501 (requer NGROK_AUTHTOKEN no ambiente)."""
    try:
        from pyngrok import conf, ngrok
    except ImportError:
        print("pyngrok não instalado. pip install pyngrok", file=sys.stderr)
        sys.exit(1)

    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        print(
            "Defina NGROK_AUTHTOKEN no ambiente antes de usar --ngrok-only.",
            file=sys.stderr,
        )
        sys.exit(1)
    conf.get_default().auth_token = token
    public = ngrok.connect(8501)
    print(f"Túnel público: {public.public_url}")
    print(
        "Mantenha este processo ativo. Em outro terminal rode: python run_local.py (sem flags) "
        "se o Streamlit ainda não estiver em execução."
    )
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        ngrok.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Streamlit + ngrok opcional")
    parser.add_argument(
        "--ngrok-only",
        action="store_true",
        help="Apenas abre o túnel pyngrok para a porta 8501 (Streamlit em outro terminal).",
    )
    args = parser.parse_args()

    if args.ngrok_only:
        run_ngrok_tunnel()
        return

    print(
        "\nDica (acesso externo): em um segundo terminal, com o Streamlit já rodando:\n"
        "  export NGROK_AUTHTOKEN='...'\n"
        "  python run_local.py --ngrok-only\n"
    )
    code = run_streamlit()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
