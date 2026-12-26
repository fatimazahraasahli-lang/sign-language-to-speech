import os, subprocess, sys, streamlit as st
st.set_page_config(page_title="Sign Language to Speech", layout="centered")
st.title("Sign Language to Speech")
st.subheader("Recorded signs")
if os.path.isdir("data"):
    for label in sorted(d for d in os.listdir("data") if os.path.isdir(os.path.join("data", d))):
        p = os.path.join("data", label, "landmarks.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                st.write(f"- {label}: {max(0, sum(1 for _ in f) - 1)} samples")
st.divider()
label = st.text_input("Sign label").strip().upper()
if st.button("Run collector") and label:
    proc = subprocess.Popen([sys.executable, "src/collect_data.py"], stdin=subprocess.PIPE, text=True)
    proc.stdin.write(f"{label}\n\n")
    proc.stdin.flush()
    st.success(f"Started recording for {label}")
