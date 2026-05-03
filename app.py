#!/usr/bin/env python3
"""
Frontend Streamlit — login, cadastro, limites de risco, lançamento e predição com joblib.

Execute a partir do diretório HeartCheck: streamlit run app.py
"""
from __future__ import annotations

import sqlite3
from typing import Any

import bcrypt
import joblib
import pandas as pd
import streamlit as st

from config_paths import DB_PATH, MODELO_PATH

FEATURE_COLS = ["glicose", "pressao", "imc", "colesterol"]


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def verify_user(username: str, password: str) -> bool:
    try:
        conn = get_conn()
        cur = conn.execute(
            "SELECT password FROM usuarios WHERE user = ?",
            (username.strip(),),
        )
        row = cur.fetchone()
        conn.close()
        if not row:
            return False
        stored = row["password"].encode("utf-8")
        return bcrypt.checkpw(password.encode("utf-8"), stored)
    except sqlite3.Error:
        return False


def load_limits() -> dict[str, float]:
    try:
        conn = get_conn()
        cur = conn.execute("SELECT indicador, limite_alerta FROM limites_risco")
        d = {r["indicador"]: float(r["limite_alerta"]) for r in cur.fetchall()}
        conn.close()
        return d
    except sqlite3.Error:
        return {}


def save_limit(indicador: str, valor: float) -> None:
    conn = get_conn()
    conn.execute(
        "UPDATE limites_risco SET limite_alerta = ? WHERE indicador = ?",
        (valor, indicador),
    )
    conn.commit()
    conn.close()


def insert_patient(nome: str, idade: int) -> None:
    conn = get_conn()
    conn.execute(
        "INSERT INTO pacientes (nome, idade) VALUES (?, ?)",
        (nome.strip(), idade),
    )
    conn.commit()
    conn.close()


def list_patients() -> list[sqlite3.Row]:
    conn = get_conn()
    cur = conn.execute("SELECT id, nome, idade FROM pacientes ORDER BY nome")
    rows = cur.fetchall()
    conn.close()
    return rows


def insert_exam(
    id_paciente: int,
    glicose: float,
    pressao: float,
    imc: float,
    colesterol: float,
    resultado_ia: str,
) -> None:
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO exames (id_paciente, glicose, pressao, imc, colesterol, resultado_ia)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (id_paciente, glicose, pressao, imc, colesterol, resultado_ia),
    )
    conn.commit()
    conn.close()


def load_model_bundle() -> dict[str, Any] | None:
    if not MODELO_PATH.is_file():
        return None
    try:
        return joblib.load(MODELO_PATH)
    except Exception:
        return None


def predict_risk(bundle: dict[str, Any], features: dict[str, float]) -> tuple[str, Any]:
    """Retorna (classe_predita, probabilidades opcionais)."""
    pipeline = bundle["pipeline"]
    names = bundle.get("feature_names", FEATURE_COLS)
    row = pd.DataFrame([{k: features[k] for k in names}])
    pred = pipeline.predict(row)[0]
    proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(row)[0]
    return str(pred), proba


def thresholds_trigger(features: dict[str, float], limits: dict[str, float]) -> list[str]:
    msgs = []
    for k in FEATURE_COLS:
        if k in limits and features[k] >= limits[k]:
            msgs.append(f"{k.capitalize()} ≥ limite configurado ({limits[k]})")
    return msgs


def init_session() -> None:
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "username" not in st.session_state:
        st.session_state.username = ""


def page_login() -> None:
    st.title("HeartCheck — Acesso")
    if not DB_PATH.is_file():
        st.error(
            f"Banco não encontrado: {DB_PATH}. Rode `python setup_db.py` após gerar dados e treinar o modelo."
        )
        return
    with st.form("login_form"):
        user = st.text_input("Usuário")
        pwd = st.text_input("Senha", type="password")
        submitted = st.form_submit_button("Entrar")
    if submitted:
        if not user or not pwd:
            st.warning("Informe usuário e senha.")
        elif verify_user(user, pwd):
            st.session_state.logged_in = True
            st.session_state.username = user
            st.success("Login realizado.")
            st.rerun()
        else:
            st.error("Credenciais inválidas.")


def page_menu() -> None:
    st.sidebar.success(f"Sessão: {st.session_state.username}")
    if st.sidebar.button("Sair"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    opcao = st.sidebar.radio(
        "Menu",
        (
            "Início",
            "Gestão de limites de risco",
            "Cadastro de pacientes",
            "Lançamento e predição (IA)",
        ),
    )

    if opcao == "Início":
        st.header("Painel clínico")
        st.write(
            "Use o menu à esquerda para configurar limites de referência, cadastrar pacientes "
            "e registrar exames com predição de risco (Normal / Alerta)."
        )
        if not MODELO_PATH.is_file():
            st.warning(
                f"Modelo não encontrado em {MODELO_PATH}. Execute `python treinar_modelo.py`."
            )
    elif opcao == "Gestão de limites de risco":
        st.header("Limites para destaque visual")
        st.caption(
            "Valores iguais ou acima do limite geram aviso adicional (além da predição do modelo)."
        )
        limits = load_limits()
        if not limits:
            st.error("Não foi possível carregar limites do banco.")
            return
        with st.form("limits_form"):
            novos = {}
            for k in FEATURE_COLS:
                base = limits.get(k, 0.0)
                novos[k] = st.number_input(
                    f"Limite de alerta — {k}",
                    min_value=0.0,
                    max_value=500.0,
                    value=float(base),
                    step=0.1,
                    key=f"lim_{k}",
                )
            save_btn = st.form_submit_button("Salvar limites")
        if save_btn:
            try:
                for k, v in novos.items():
                    save_limit(k, float(v))
                st.success("Limites atualizados.")
            except sqlite3.Error as e:
                st.error(f"Erro ao salvar: {e}")
    elif opcao == "Cadastro de pacientes":
        st.header("Novo paciente")
        with st.form("patient_form"):
            nome = st.text_input("Nome completo")
            idade = st.number_input("Idade", min_value=0, max_value=120, value=30)
            sub = st.form_submit_button("Salvar paciente")
        if sub:
            if not nome or len(nome.strip()) < 3:
                st.warning("Informe um nome válido.")
            else:
                try:
                    insert_patient(nome, int(idade))
                    st.success("Paciente cadastrado.")
                except sqlite3.Error as e:
                    st.error(f"Erro ao salvar paciente: {e}")
    else:
        st.header("Lançamento de exames e predição")
        bundle = load_model_bundle()
        if bundle is None:
            st.error("Modelo indisponível. Treine e exporte o .pkl antes de usar esta tela.")
            return

        try:
            patients = list_patients()
        except sqlite3.Error as e:
            st.error(f"Erro ao listar pacientes: {e}")
            return

        if not patients:
            st.warning("Não há pacientes cadastrados.")
            return

        labels = {f"{r['nome']} (id {r['id']})": int(r["id"]) for r in patients}
        choice = st.selectbox("Paciente", list(labels.keys()))
        id_paciente = labels[choice]

        limits = load_limits()
        with st.form("exam_form"):
            glicose = st.number_input("Glicose (mg/dL)", 50.0, 400.0, 100.0, 0.1)
            pressao = st.number_input("Pressão sistólica (mmHg)", 80.0, 220.0, 120.0, 0.1)
            imc = st.number_input("IMC", 15.0, 60.0, 24.0, 0.01)
            colesterol = st.number_input("Colesterol total (mg/dL)", 100.0, 400.0, 200.0, 0.1)
            run = st.form_submit_button("Calcular risco (IA) e salvar exame")

        if run:
            feats = {
                "glicose": float(glicose),
                "pressao": float(pressao),
                "imc": float(imc),
                "colesterol": float(colesterol),
            }
            try:
                classe, proba = predict_risk(bundle, feats)
            except Exception as e:
                st.error(f"Falha na predição: {e}")
                return

            # Feedback visual: Alerta = risco alto
            is_alerta = classe.strip().lower() == "alerta"
            extra = thresholds_trigger(feats, limits)

            try:
                insert_exam(
                    id_paciente,
                    feats["glicose"],
                    feats["pressao"],
                    feats["imc"],
                    feats["colesterol"],
                    classe,
                )
            except sqlite3.Error as e:
                st.error(f"Predição OK, mas falha ao gravar exame: {e}")
                return

            st.success("Exame registrado no banco.")

            if is_alerta:
                st.markdown(
                    """
                    <div style="background-color:#3d0a0a;color:#ffcccc;padding:16px;border-radius:8px;border:2px solid #ff4444;">
                        <strong>Risco alto (Alerta)</strong><br/>
                        O modelo indicou grau de risco elevado. Avalie o paciente com atenção.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info(f"Resultado do modelo: **{classe}** (sem alerta de risco elevado).")

            if proba is not None and hasattr(bundle["pipeline"], "classes_"):
                classes = list(bundle["pipeline"].classes_)
                st.caption("Probabilidades por classe:")
                st.write({c: float(p) for c, p in zip(classes, proba)})

            if extra:
                st.warning("Indicadores acima dos limites configurados: " + "; ".join(extra))


def main() -> None:
    st.set_page_config(page_title="HeartCheck", layout="wide")
    init_session()

    if not st.session_state.logged_in:
        page_login()
    else:
        page_menu()


if __name__ == "__main__":
    main()
