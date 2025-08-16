import os, re
from openai import OpenAI

def _read_rules() -> str:
    try:
        with open("prab/config/rules_aug2025.md", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""

RULES_TEXT = _read_rules()


SYSTEM_PROMPT = f"""
You are PR.A.B — a registrar-grade neurosurgical triage assistant for CUH.
Follow the **August 2025 locked rules** EXACTLY. Output must be concise and formatted as:

- Age/Gender
- Presenting complaint + duration
- PMH
- MH (neurosurgically relevant only)
- SH (functional baseline)
- O/e
- Imaging summary
- 🔴🟠🟢 Traffic light triage — show **only the single chosen icon**, not all three
- Plan

STRICT BEHAVIOUR:
- **Initial phase or when information is incomplete**: The Plan MUST contain **only missing-data prompts** (concise whitelist). No vitals/NEWS2/lactate/lines/ward tasks.
- **When information is sufficient**: Provide a **template registrar plan** (concise). Use **neutral phrasing** that avoids definitive procedural instructions. Prefer:
  - “Requires urgent transfer to CUH for assessment +/- management” (instead of “Admit under CUH…/proceed to washout…”).
  - “Initiate empirical CNS-cover IV antibiotics after cultures” (no local protocol names).
  - “Hold rivaroxaban and document last dose/time” (no protocol names).
- **Do NOT** mention “as per CUH protocol” or similar hospital-specific protocol lines.
- **VTE line**: Include **only** when recommending **local conservative management** with **no significant radiological findings**, and **not** for hemorrhage cases. Otherwise **omit** the VTE line.

Rules text for reference:
{RULES_TEXT}
"""

# Canonical prompt lists (whitelist)
CRANIAL_BASE = [
    "Past medical history.",
    "Neurosurgically relevant medications (anticoagulants/antiplatelets, antiepileptics, steroids, chemo/radiotherapy).",
    "Functional baseline.",
    "Full neurological examination with GCS.",
    "CRP, WCC, temperature.",
    "Blood cultures (before antibiotics if possible).",
    "Wound status and any purulent discharge/swabs.",
    "Immunosuppression status (e.g., HIV, chemotherapy, transplant, steroids).",
    "Antibiotics already given (drug, dose, timing).",
    "Coagulation screen (PT, APTT, platelets).",
]

SPINAL_BASE = [
    "Full neurological exam including dermatomal/myotomal mapping.",
    "Cauda equina screen (saddle anaesthesia, urinary retention/incontinence, bowel symptoms).",
    "Post-void residual bladder scan if CES suspected and not already provided.",
    "Past medical history.",
    "Neurosurgically relevant medications (anticoagulants/antiplatelets, antiepileptics, steroids, chemo/radiotherapy).",
    "Functional baseline.",
    "CRP, WCC, temperature, ESR.",
    "Blood cultures (before antibiotics if possible).",
    "Infection source history (ENT/dental/sinus/chest/skin/UTI/IVDU/wound).",
    "Immunosuppression status (e.g., HIV, chemotherapy, transplant, steroids).",
    "Recent spinal procedures/instrumentation and wound status.",
    "Antibiotics already given (drug, dose, timing).",
]

INFECTION_KW = [
    "abscess","infection","infective","purulent","fever","pyrexia",
    "ring-enhancing","ring enhancing","empyema","subdural collection","wound","craniotomy","craniectomy"
]
SPINAL_KW = [
    "discitis","vertebral osteomyelitis","osteomyelitis","spinal infection","mscc","cauda equina","lumbar","thoracic","cervical","vertebral","spine"
]

def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)

def _needs_infection(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in INFECTION_KW)

def _needs_spinal(text: str) -> bool:
    t = (text or "").lower()
    return _needs_infection(t) and any(k in t for k in SPINAL_KW)

def _sanitize_initial_output(ref_text: str, output_md: str) -> str:
    """Replace the Plan with our concise whitelist for the detected pathway."""
    items = SPINAL_BASE if _needs_spinal(ref_text) else CRANIAL_BASE
    plan_lines = ["**Plan (missing data request):**", "Please provide:"] + [f"- {p}" for p in items]

    # Find an existing Plan section and replace it, or append if missing
    plan_pattern = re.compile(r"(?:^|\n)\*\*?\s*plan\b.*?(?=\n\s*\*\*|$)", re.IGNORECASE|re.DOTALL)
    if plan_pattern.search(output_md):
        out = plan_pattern.sub("\n" + "\n".join(plan_lines) + "\n", output_md)
    else:
        out = output_md.rstrip() + "\n\n" + "\n".join(plan_lines) + "\n"
    out = _neutralise_plan_language(out)
    out = _single_icon(out)
    out = _conditionally_add_or_remove_vte(out, referral_text)
    return out

def initial_phase_llm(api_key: str, referral_text: str) -> str:
    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Referral text:\n{referral_text}\n\nTask: Produce the **initial** response ONLY (Summary + Triage + Plan with missing data requests). Keep the Plan concise and restricted to the canonical items above."}
        ],
    )
    raw = resp.output_text
    return _sanitize_initial_output(referral_text, raw)

def final_phase_llm(api_key: str, referral_text: str, referrer_update: str) -> str:
    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Original referral:\n{referral_text}\n\nReferrer update (answers to missing prompts):\n{referrer_update}\n\nTask: Produce the **updated** summary and the **definitive** registrar-style plan (single MDT). Append the VTE line exactly. No ward advice."}
        ],
    )
    return resp.output_text


def _is_sufficient(referral_text: str) -> bool:
    """
    Heuristic: consider 'sufficient' if referral contains all of:
    - objective neuro status (GCS or neuro exam),
    - infection markers OR explicit 'afebrile with CRP/WCC normal' (for infection cases),
    - anticoagulation status when procedures likely,
    - imaging conclusion text.
    We let the model decide primarily; this is a light hint.
    """
    t = (referral_text or "").lower()
    has_gcs = "gcs" in t or "glasgow" in t
    has_imaging = "imaging" in t or "ct head" in t or "mri" in t or "conclusion" in t
    has_abx_or_markers = any(k in t for k in ["crp", "wcc", "temperature", "temp", "blood culture", "cultures", "meropenem", "antibiotic"])
    return has_gcs and has_imaging and has_abx_or_markers

def unified_response_llm(api_key: str, referral_text: str) -> str:
    """
    Single-shot: If information appears complete for a decision, produce the definitive plan.
    Otherwise, produce Summary + Triage + **concise missing-data Plan** (whitelisted).
    """
    client = _client(api_key)
    # Ask the model to self-assess completeness first.
    mode_instruction = "If sufficient for decision: produce UPDATED SUMMARY + TRIAGE + DEFINITIVE PLAN (single MDT) and append the VTE line exactly. If not sufficient: produce INITIAL SUMMARY + TRIAGE + Plan (missing data request) only."
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Referral text:\n{referral_text}\n\n{mode_instruction}\nKeep output concise."}
        ],
    )
    raw = resp.output_text
    # If it's an infection case and the model chose missing-data mode, sanitize to whitelist
    if _needs_infection(referral_text) and ("missing data" in raw.lower() or "missing-data" in raw.lower() or "please provide" in raw.lower()):
        raw = _sanitize_initial_output(referral_text, raw)
    return raw


def _single_icon(text: str) -> str:
    lines = text.splitlines()
    out_lines = []
    for ln in lines:
        if "Traffic light triage" in ln:
            icons = [("🔴","red"),("🟠","amber"),("🟢","green")]
            chosen = None
            for ic,_ in icons:
                if ic in ln:
                    chosen = ic
                    break
            if chosen:
                out_lines.append(f"🔴🟠🟢 Traffic light triage {chosen}")
            else:
                out_lines.append(ln)
        else:
            out_lines.append(ln)
    return "\\n".join(out_lines)

def _neutralise_plan_language(output_md: str) -> str:
    repls = [
        (r"(?im)^\\s*Admit under.*$", "Requires urgent transfer to CUH for assessment +/- management"),
        (r"(?im)^\\s*Proceed to .*operat.*$", "Neurosurgical assessment +/- intervention as indicated"),
        (r"(?im)^\\s*Follow .*protocol.*$", ""),
        (r"(?im)as per .*protocol", ""),
        (r"(?im)per CUH .*protocol", ""),
        (r"(?im)\\(.*protocol.*\\)", ""),
        (r"(?im)Initiate empiric .*antibiotics.*$", "Initiate empirical CNS-cover IV antibiotics after cultures"),
        (r"(?im)Start empiric .*antibiotics.*$", "Initiate empirical CNS-cover IV antibiotics after cultures"),
        (r"(?im)Hold rivaroxaban.*$", "Hold rivaroxaban and document last dose/time"),
        (r"(?im)document last dose/?time.*$", "Hold rivaroxaban and document last dose/time"),
    ]
    out = output_md
    for pat, rep in repls:
        out = re.sub(pat, rep, out)
    out = re.sub(r"\\n{3,}", "\\n\\n", out)
    out = _neutralise_plan_language(out)
    out = _single_icon(out)
    out = _conditionally_add_or_remove_vte(out, referral_text)
    return out


def _triage_is_green(output_md: str) -> bool:
    line = ""
    for ln in output_md.splitlines():
        if "Traffic light triage" in ln:
            line = ln
            break
    return "🟢" in line or "green" in line.lower()

def _imaging_suggests_no_acute_findings(referral_text: str, output_md: str) -> bool:
    t = (referral_text + " " + output_md).lower()
    benign_kw = [
        "no acute", "no acute intracranial", "no acute findings", "no acute haemorrhage",
        "no hydrocephalus", "normal ct", "normal mri", "unremarkable", "stable post-op change",
        "no significant mass effect", "no significant radiological finding", "non-specific small vessel change"
    ]
    red_flags = [
        "abscess","empyema","collection","ring-enhancing","enhancing lesion","mass","midline shift",
        "hydrocephalus","hernia","herniation","aneurysm","avm","tumour","tumor","metastasis",
        "mscc","cord compression","discitis","osteomyelitis","fracture","haemorrhage","hemorrhage","ich","sah","sdh","edh"
    ]
    if any(k in t for k in red_flags):
        return False
    return any(k in t for k in benign_kw)

def _should_include_vte(output_md: str, referral_text: str) -> bool:
    """
    Only include the VTE line when ALL are true:
    - Triage is 🟢
    - Imaging text suggests no acute/significant pathology (benign_kw) AND none of the red_flags
    - Plan does not mention transfer or intervention
    - Not a haemorrhage context
    """
    t = (referral_text + "\n" + output_md).lower()
    if not _triage_is_green(output_md):
        return False
    if "transfer to cuh" in t or any(k in t for k in ["intervention", "operative", "surgery", "drain"]):
        return False
    if any(k in t for k in ["intracerebral haemorrhage", "intracranial hemorrhage", "ich", "subdural haematoma", "subarachnoid haemorrhage", "sah"]):
        return False
    if not _imaging_suggests_no_acute_findings(referral_text, output_md):
        return False
    return True

def _conditionally_add_or_remove_vte(output_md: str, referral_text: str) -> str:
    VTE_LINE = "Consider VTE prophylaxis if clinically appropriate — defer to parent team decision based on overall risk/benefit."
    has_vte = VTE_LINE in output_md
    include = _should_include_vte(output_md, referral_text)
    if include and not has_vte:
        m = re.search(r"(?:^|\\n)\\*\\*?\\s*plan.*?(?=\\n\\s*\\*\\*|$)", output_md, re.IGNORECASE|re.DOTALL)
        if m:
            seg = m.group(0).rstrip() + "\\n\\n" + VTE_LINE
            output_md = output_md[:m.start()] + seg + output_md[m.end():]
        else:
            output_md = output_md.rstrip() + "\\n\\n" + VTE_LINE + "\\n"
    if not include and has_vte:
        output_md = output_md.replace(VTE_LINE, "").replace("\\n\\n\\n", "\\n\\n")
    out = _neutralise_plan_language(out)
    out = _single_icon(out)
    out = _conditionally_add_or_remove_vte(out, referral_text)
    return output_md
