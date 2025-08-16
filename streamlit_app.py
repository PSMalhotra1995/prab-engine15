
import os
import streamlit as st
import yaml
from dotenv import load_dotenv

from prab.engine.llm import unified_response_llm, final_phase_llm

st.set_page_config(page_title="P.R.A.B — Registrar-Grade Triage (GPT-5)", layout="wide")
st.title("🧠 P.R.A.B — Registrar-Grade Triage (GPT-5)")
st.caption("August 2025 locked rules • Single-button flow • CUH MDT routing")

# Load .env if present
load_dotenv()

# UI key handling (session-only)
if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = os.getenv("OPENAI_API_KEY", "")

if not st.session_state.openai_api_key:
    st.warning("🔑 No OpenAI API key detected. Enter it below (session-only).")
    key_input = st.text_input("Enter your OpenAI API key", type="password", placeholder="sk-...")
    if key_input:
        st.session_state.openai_api_key = key_input
        st.success("✅ API key saved for this session. Reloading…")
        st.rerun()

# If still no key, stop here
if not st.session_state.openai_api_key:
    st.stop()

# Sidebar
st.sidebar.markdown("### Status")
st.sidebar.write("LLM key loaded:", "✅")
st.sidebar.markdown("---")
st.sidebar.markdown("### MDT Map")
with open("prab/config/mdt_map.yaml", "r") as f:
    mdt_cfg = yaml.safe_load(f)
st.sidebar.json(mdt_cfg, expanded=False)

# Main flow
st.header("Referral")
ref_text = st.text_area("Paste the referral text", height=260)

if st.button("Generate Response"):
    if not ref_text.strip():
        st.warning("Please paste the referral text first.")
    else:
        with st.spinner("Generating registrar-style response…"):
            try:
                out_md = unified_response_llm(st.session_state.openai_api_key, ref_text)
                st.subheader("Response")
                st.markdown(out_md)
                st.session_state.last_referral = ref_text
            except Exception as e:
                st.error("LLM generation failed. Please check your API key and network.\n\n" + str(e))

st.header("Reply with missing information (optional)")
updates = st.text_area("If prompted for missing items, paste your update here and click Generate Updated Response", height=180)

if st.button("Generate Updated Response"):
    if not st.session_state.get("last_referral"):
        st.warning("Please generate the initial response first.")
    else:
        with st.spinner("Generating updated registrar-style plan…"):
            try:
                out_md2 = final_phase_llm(st.session_state.openai_api_key, st.session_state.last_referral, updates)
                st.subheader("Updated Response")
                st.markdown(out_md2)
            except Exception as e:
                st.error("LLM generation failed. Please check your API key and network.\n\n" + str(e))

st.markdown("---")
st.caption("Stateless by default — referral text is not stored. GPT-5 is used in non-streaming mode for consistent registrar-style blocks.")
