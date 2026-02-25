import json
import os
import time
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from supabase import create_client

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
PREFERENCES_FILE = DATA_DIR / "preferences.jsonl"
PROMPTS_FILE = Path("prompts.json")
MODEL_NAME = "gpt2"


def get_supabase():
    """grab supabase client from secrets, returns None if not configured"""
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]
        return create_client(url, key)
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return tokenizer, model


def generate(prompt, tokenizer, model, seed=1, temperature=0.7, top_p=0.95, max_new_tokens=90):
    set_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def save_label(entry):
    # always write locally as a fallback
    with open(PREFERENCES_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

    # push to supabase if we have it
    sb = get_supabase()
    if sb:
        row = {
            "example_id": entry["example_id"],
            "timestamp": entry["timestamp"],
            "prompt": entry["prompt"],
            "response_a": entry["response_A"],
            "response_b": entry["response_B"],
            "preference": entry["preference"],
            "reason": entry.get("reason", ""),
            "gen_metadata": json.dumps(entry["gen"]),
        }
        try:
            sb.table("preferences").insert(row).execute()
        except Exception as e:
            st.warning(f"Supabase write failed: {e}")


def load_all_labels():
    # try supabase first
    sb = get_supabase()
    if sb:
        try:
            resp = sb.table("preferences").select("*").order("timestamp", desc=True).execute()
            entries = []
            for row in resp.data:
                entries.append({
                    "example_id": row["example_id"],
                    "timestamp": row["timestamp"],
                    "prompt": row["prompt"],
                    "response_A": row["response_a"],
                    "response_B": row["response_b"],
                    "preference": row["preference"],
                    "reason": row.get("reason", ""),
                    "gen": json.loads(row["gen_metadata"]) if row.get("gen_metadata") else {},
                })
            return entries
        except Exception:
            pass

    # fallback: read local jsonl
    if not PREFERENCES_FILE.exists():
        return []
    entries = []
    with open(PREFERENCES_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def to_dpo(entries):
    # convert raw labels to DPO pairs, skip ties
    pairs = []
    for e in entries:
        if e["preference"] == "A":
            pairs.append({"prompt": e["prompt"], "chosen": e["response_A"], "rejected": e["response_B"]})
        elif e["preference"] == "B":
            pairs.append({"prompt": e["prompt"], "chosen": e["response_B"], "rejected": e["response_A"]})
    return pairs


def load_prompts():
    if PROMPTS_FILE.exists():
        with open(PROMPTS_FILE) as f:
            return json.loads(f.read())
    return []


def main():
    st.set_page_config(page_title="Human Preference Collector", layout="wide")
    st.title("Human Preference Collector")

    sb = get_supabase()
    if sb:
        st.caption("✓ Connected to Supabase")
    else:
        st.caption("Local-only mode (no Supabase credentials)")

    tokenizer, model = load_model()

    # prompt input
    st.subheader("Prompt")
    prompts = load_prompts()
    if prompts:
        options = {f"{p['id']}. [{p['category']}] {p['prompt'][:80]}...": p["prompt"] for p in prompts}

        def on_prompt_select():
            sel = st.session_state.get("prompt_selector", "(type your own)")
            if sel != "(type your own)":
                st.session_state["prompt_input"] = options[sel]

        with st.expander("Load from curated dataset"):
            st.selectbox("Select a prompt:", ["(type your own)"] + list(options.keys()),
                         key="prompt_selector", on_change=on_prompt_select)

    prompt = st.text_area("Enter your prompt:", height=80, key="prompt_input")

    # generation settings
    with st.expander("Generation Settings"):
        st.markdown("**Common Settings**")
        c1, c2 = st.columns(2)
        with c1:
            max_new_tokens = st.slider("max_new_tokens", 10, 300, 90)
            top_p = st.slider("top_p", 0.0, 1.0, 0.95, step=0.05)

        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Response A**")
            seed_a = st.number_input("seed_A", value=1, step=1)
            temp_a = st.slider("temperature_A", 0.1, 2.0, 0.7, step=0.05, key="temp_a")
        with cb:
            st.markdown("**Response B**")
            seed_b = st.number_input("seed_B", value=2, step=1)
            temp_b = st.slider("temperature_B", 0.1, 2.0, 1.0, step=0.05, key="temp_b")

        st.caption("Keep seeds fixed for reproducibility, vary temperature for diversity.")

    if st.button("Generate A/B", type="primary", use_container_width=True):
        if not prompt.strip():
            st.warning("Please enter a prompt first.")
        else:
            with st.spinner("Generating Response A…"):
                a = generate(prompt, tokenizer, model, seed=int(seed_a),
                             temperature=temp_a, top_p=top_p, max_new_tokens=max_new_tokens)
            with st.spinner("Generating Response B…"):
                b = generate(prompt, tokenizer, model, seed=int(seed_b),
                             temperature=temp_b, top_p=top_p, max_new_tokens=max_new_tokens)

            st.session_state["response_A"] = a
            st.session_state["response_B"] = b
            st.session_state["gen_meta"] = {
                "model": MODEL_NAME,
                "A": {"seed": int(seed_a), "temperature": temp_a, "top_p": top_p, "max_new_tokens": max_new_tokens},
                "B": {"seed": int(seed_b), "temperature": temp_b, "top_p": top_p, "max_new_tokens": max_new_tokens},
            }
            st.session_state["current_prompt"] = prompt
            st.session_state.pop("saved_this_round", None)

    # responses
    if "response_A" in st.session_state and "response_B" in st.session_state:
        st.markdown("---")
        st.subheader("Candidate responses")
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Response A**")
            st.text_area("", value=st.session_state["response_A"], height=200, disabled=True, key="disp_a")
        with cb:
            st.markdown("**Response B**")
            st.text_area("", value=st.session_state["response_B"], height=200, disabled=True, key="disp_b")

        with st.expander("Show generation metadata"):
            st.json(st.session_state["gen_meta"])

        st.markdown("---")
        st.subheader("Your preference")
        pref = st.radio("Select one:", ["A", "B", "tie"], horizontal=True, key="pref_radio")
        reason = st.text_input("Optional: why?",
                               placeholder="e.g., more cautious, fewer hallucinations, clearer reasoning",
                               key="reason_input")

        c_save, c_info = st.columns([1, 2])
        with c_save:
            if st.button("Save label", use_container_width=True):
                entry = {
                    "example_id": str(int(time.time() * 1000)),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "prompt": st.session_state["current_prompt"],
                    "response_A": st.session_state["response_A"],
                    "response_B": st.session_state["response_B"],
                    "preference": pref,
                    "reason": reason,
                    "gen": st.session_state["gen_meta"],
                }
                save_label(entry)
                st.session_state["saved_this_round"] = True
        with c_info:
            st.caption("Saved labels append to a local JSONL file. You can combine files across students later if you want.")

        if st.session_state.get("saved_this_round"):
            st.success(f"Saved to {PREFERENCES_FILE}" + (" + Supabase" if sb else ""))

    # dataset stats + download
    st.markdown("---")
    st.subheader("Dataset")

    all_labels = load_all_labels()
    dpo_pairs = to_dpo(all_labels)

    st.write(f"**Raw labels:** {len(all_labels)}")
    st.write(f"**DPO pairs (non-ties):** {len(dpo_pairs)}")

    c1, c2 = st.columns(2)
    with c1:
        if all_labels:
            raw = "\n".join(json.dumps(e) for e in all_labels)
            st.download_button("Download raw JSONL", raw, file_name="preferences_raw.jsonl",
                               mime="application/jsonl", use_container_width=True)
        else:
            st.button("Download raw JSONL", disabled=True, use_container_width=True)
    with c2:
        if dpo_pairs:
            dpo = "\n".join(json.dumps(e) for e in dpo_pairs)
            st.download_button("Download DPO JSONL", dpo, file_name="preferences_dpo.jsonl",
                               mime="application/jsonl", use_container_width=True, type="primary")
        else:
            st.button("Download DPO JSONL", disabled=True, use_container_width=True)

    if all_labels:
        st.subheader("Recent entries")
        st.json(list(reversed(all_labels[-10:])))


if __name__ == "__main__":
    main()