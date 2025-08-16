
# PRAB — CUH Registrar-Grade Triage (GPT-5, UI Key, Two-Phase, Concise Plan)

This is a complete Streamlit app using **GPT-5** to generate registrar-style neurosurgical triage with your **August 2025 rules**.

## Features
- **Two-phase flow**:
  1) Initial: Summary + **Plan = missing-data prompts only** (concise whitelist enforced)
  2) Final: Updated Summary + **definitive plan** (single MDT) + VTE line
- **UI key box**: paste your OpenAI API key at runtime (session-only). Optional `.env`.
- **Cranial vs Spinal infection prompts** hard-wired.

## Quick start
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
When prompted, paste your API key (looks like `sk-...`).

## Optional: persistent key
Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
```
