"""
streamlit_app.py
=================
MediGuide frontend - talks to the FastAPI backend (main.py) over HTTP.

WHY A SEPARATE FRONTEND FILE CALLING AN API, INSTEAD OF DOING EVERYTHING
IN ONE STREAMLIT FILE (like DocMind did): This mirrors a real production
setup, where the backend (FastAPI) can be deployed, scaled, and tested
independently of the frontend, and other clients (mobile apps, other
services) could call the same API. It's a more "real" architecture than
a single monolithic Streamlit script.

RUN (with the backend already running separately):
    streamlit run streamlit_app.py
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="MediGuide", page_icon="💊", layout="wide")

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #059669 0%, #0d9488 100%);
        padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem; text-align: center;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; }
    .main-header p { color: rgba(255,255,255,0.9); margin-top: 0.4rem; }
    .severity-major { color: #dc2626; font-weight: bold; }
    .severity-moderate { color: #d97706; font-weight: bold; }
    </style>
    <div class="main-header">
        <h1>💊 MediGuide</h1>
        <p>Offline drug-interaction checking + medical document Q&A</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def api_get(path, params=None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the MediGuide API. Is `uvicorn main:app` running on port 8000?"
    except requests.exceptions.HTTPError as e:
        return None, f"API error: {e.response.json().get('detail', str(e))}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def api_post(path, json_body=None, files=None):
    try:
        r = requests.post(f"{API_BASE}{path}", json=json_body, files=files, timeout=120)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach the MediGuide API. Is `uvicorn main:app` running on port 8000?"
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, f"API error: {detail}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


# Health check banner
health, err = api_get("/health")
if err:
    st.error(err)
else:
    st.caption(
        f"🟢 API healthy — {health['interactions_loaded']} interactions loaded, "
        f"vector store {'ready' if health['vectorstore_ready'] else 'empty (upload a document below)'}"
    )

tab1, tab2 = st.tabs(["🔎 Drug Interaction Checker", "📄 Medical Document Q&A"])

# ---------------------------------------------------------------------------
# TAB 1: DRUG INTERACTION CHECKER
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Check interaction between two drugs")
    col1, col2 = st.columns(2)
    with col1:
        drug_a = st.text_input("Drug A", placeholder="e.g. Warfarin")
    with col2:
        drug_b = st.text_input("Drug B", placeholder="e.g. Aspirin")

    if st.button("Check interaction", type="primary"):
        if not drug_a or not drug_b:
            st.warning("Enter both drug names.")
        else:
            result, err = api_post("/interactions/check", json_body={"drug_a": drug_a, "drug_b": drug_b})
            if err:
                st.error(err)
            elif result["found"]:
                interaction = result["interaction"]
                sev_class = "severity-major" if interaction["severity"] == "Major" else "severity-moderate"
                st.markdown(
                    f"**{interaction['drug_a']} + {interaction['drug_b']}** — "
                    f"<span class='{sev_class}'>{interaction['severity']}</span>",
                    unsafe_allow_html=True,
                )
                st.write(interaction["description"])
            else:
                st.info(result["message"])

    st.markdown("---")
    st.subheader("Search all interactions for a drug")
    search_term = st.text_input("Drug name", placeholder="e.g. Aspirin", key="search_drug")
    if st.button("Search"):
        if not search_term:
            st.warning("Enter a drug name.")
        else:
            result, err = api_get("/interactions/search", params={"drug": search_term})
            if err:
                st.error(err)
            elif result["count"] == 0:
                st.info(f"No interactions found for '{search_term}'.")
            else:
                st.write(f"Found {result['count']} interaction(s):")
                for row in result["results"]:
                    sev_class = "severity-major" if row["severity"] == "Major" else "severity-moderate"
                    st.markdown(
                        f"- **{row['drug_a']} + {row['drug_b']}** "
                        f"(<span class='{sev_class}'>{row['severity']}</span>): {row['description']}",
                        unsafe_allow_html=True,
                    )

# ---------------------------------------------------------------------------
# TAB 2: MEDICAL DOCUMENT Q&A (RAG)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Upload a medical PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded_file and st.button("Process document"):
        with st.spinner("Uploading and embedding document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            result, err = api_post("/qa/upload", files=files)
        if err:
            st.error(err)
        else:
            st.success(
                f"Processed '{result['filename']}': {result['pages_processed']} pages, "
                f"{result['chunks_created']} chunks indexed."
            )

    st.markdown("---")
    st.subheader("Ask a question")
    question = st.text_input("Your question", placeholder="e.g. What are the symptoms described in this document?")
    if st.button("Ask", type="primary"):
        if not question:
            st.warning("Enter a question.")
        else:
            with st.spinner("Searching and generating answer..."):
                result, err = api_post("/qa/ask", json_body={"question": question})
            if err:
                st.error(err)
            else:
                st.markdown("**Answer:**")
                st.write(result["answer"])
                with st.expander("Sources used"):
                    for s in result["sources"]:
                        st.caption(f"{s['source']} — page {s['page']}")

st.markdown("---")
st.caption("⚠️ MediGuide is for informational purposes only and is not a substitute for professional medical advice.")