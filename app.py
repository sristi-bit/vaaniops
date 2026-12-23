"""Streamlit demo UI for VaaniOps with text and voice input."""
import tempfile
import pathlib
import streamlit as st
from vaaniops.pipeline import answer_query
from vaaniops.voice import handle_voice_query

st.set_page_config(page_title="VaaniOps — Shop-Floor Copilot", page_icon="🛠️", layout="centered")

st.title("VaaniOps")
st.caption("Read-only diagnostic aid — not a certified safety system. LOTO and supervisor escalation remain mandatory.")

# --- Voice input ---
st.subheader("Option 1: Speak your question")
language = st.selectbox("Spoken language", ["en-IN", "hi-IN", "kn-IN"], index=0)
audio_file = st.audio_input("Record a shop-floor query")

if audio_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file.read())
        tmp_path = pathlib.Path(tmp.name)
    try:
        res = handle_voice_query(tmp_path, language=language)
        st.info(f"**Transcript:** {res['transcript']}")
        if res["blocked"]:
            st.error(res["safety_warning"], icon="🛑")
        elif res["page"] is not None:
            st.success(f"**Cited: Page {res['page']} — {res['section']}**")
            st.write(res["answer"])
        else:
            st.warning(res["answer"])
    except RuntimeError as e:
        st.warning(str(e))
    finally:
        tmp_path.unlink(missing_ok=True)

st.divider()

# --- Text input ---
st.subheader("Option 2: Type your question")
query = st.text_input(
    "Ask a shop-floor maintenance question (English, Hindi, Kannada, or code-mixed):",
    placeholder="e.g. what grease grade for this bearing?",
)

col1, col2, col3 = st.columns(3)
if col1.button("Bearing grease"):
    query = "what grease grade for this bearing?"
if col2.button("Vibration check"):
    query = "bearing housing vibrating heavily near drive end"
if col3.button("Live panel (LOTO)"):
    query = "open the live panel and check voltage"

if query:
    res = answer_query(query)
    if res["blocked"]:
        st.error(res["safety_warning"], icon="🛑")
    elif res["page"] is not None:
        st.success(f"**Cited: Page {res['page']} — {res['section']}**")
        st.write(res["answer"])
    else:
        st.warning(res["answer"])