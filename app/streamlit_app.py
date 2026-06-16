from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.inference import generate_summary


st.set_page_config(
    page_title="PathoSummarize AI",
    page_icon="🩺",
    layout="centered",
)

st.title("PathoSummarize AI")
st.caption("Generation de resumes de parcours patients avec un LLM LoRA pilote par Hydra")

if "summary" not in st.session_state:
    st.session_state.summary = ""

patient_text = st.text_area(
    label="Texte patient",
    placeholder="Collez ici les notes cliniques, chronologies et observations du patient.",
    height=260,
)

generate_clicked = st.button("Generer le resume", type="primary", use_container_width=True)

if generate_clicked:
    if not patient_text.strip():
        st.warning("Veuillez saisir un texte patient avant de lancer la generation.")
    else:
        with st.spinner("Generation du resume en cours..."):
            try:
                summary = generate_summary(
                    text=patient_text,
                    project_root=PROJECT_ROOT,
                )
                st.session_state.summary = summary
            except Exception as exc:
                st.error(f"Erreur pendant la generation: {exc}")

if st.session_state.summary:
    st.subheader("Resume patient")
    st.write(st.session_state.summary)
