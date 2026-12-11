import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Research Intelligence Platform", page_icon="📚", layout="wide")


def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=300, **kw)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError:
        st.error(r.json().get("detail", r.text))
    except requests.RequestException as e:
        st.error(f"Cannot reach API at {API}: {e}")
    return None


def show_sources(sources):
    if not sources:
        return
    st.markdown("#### Sources")
    for s in sources:
        with st.expander(f"[{s['id']}] {s['filename']} — page {s['page']}  (score {s['score']})"):
            st.write(s["snippet"])


st.title("📚 AI Research & Knowledge Intelligence Platform")

# ---------------- Sidebar: documents & retrieval settings ----------------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF / DOCX / TXT", type=["pdf", "docx", "txt", "md"],
                             accept_multiple_files=True)
    if files and st.button("Index documents", type="primary"):
        with st.spinner("Parsing, chunking and embedding..."):
            res = call("POST", "/documents",
                       files=[("files", (f.name, f.getvalue())) for f in files])
        for r in (res or {}).get("results", []):
            (st.success if r["status"] == "indexed" else st.error)(
                f"{r['filename']}: {r.get('chunks', r.get('detail'))}"
                + (" chunks" if r["status"] == "indexed" else ""))

    docs = (call("GET", "/documents") or {}).get("documents", [])
    names = {f"{d['filename']} ({d['doc_id'][:6]})": d["doc_id"] for d in docs}
    selected = st.multiselect("Search within (empty = all)", list(names))
    doc_ids = [names[n] for n in selected] or None

    with st.expander("Delete a document"):
        to_del = st.selectbox("Document", [""] + list(names))
        if to_del and st.button("Delete"):
            call("DELETE", f"/documents/{names[to_del]}")
            st.rerun()

    st.header("Retrieval")
    top_k = st.slider("Top-k passages", 2, 12, 6)
    use_exp = st.toggle("Query expansion", True)
    use_rr = st.toggle("Cross-encoder reranking", True)

tabs = st.tabs(["💬 Ask", "📝 Summarize", "⚖️ Compare", "📄 Report", "🔎 Research gaps"])

with tabs[0]:
    q = st.text_input("Ask a question about your documents")
    if st.button("Answer", key="ask") and q:
        with st.spinner("Retrieving and generating..."):
            res = call("POST", "/ask", json={"question": q, "doc_ids": doc_ids, "top_k": top_k,
                                             "use_expansion": use_exp, "use_rerank": use_rr})
        if res:
            st.markdown(res["answer"])
            show_sources(res["sources"])

with tabs[1]:
    pick = st.selectbox("Document to summarize", [""] + list(names), key="sum_pick")
    if st.button("Summarize", key="sum") and pick:
        with st.spinner("Running map-reduce summarization..."):
            res = call("POST", "/summarize", json={"doc_id": names[pick]})
        if res:
            st.markdown(res["summary"])

with tabs[2]:
    cmp_docs = st.multiselect("Select 2+ documents", list(names), key="cmp_docs")
    cq = st.text_input("What should be compared?", key="cmp_q")
    if st.button("Compare", key="cmp") and cq and len(cmp_docs) >= 2:
        with st.spinner("Comparing..."):
            res = call("POST", "/compare",
                       json={"question": cq, "doc_ids": [names[n] for n in cmp_docs]})
        if res:
            st.markdown(res["comparison"])
            show_sources(res["sources"])

with tabs[3]:
    topic = st.text_input("Report topic", key="rep_topic")
    if st.button("Generate report", key="rep") and topic:
        with st.spinner("Planning and writing report..."):
            res = call("POST", "/report", json={"topic": topic, "doc_ids": doc_ids})
        if res:
            st.markdown(res["report"])
            st.download_button("Download .md", res["report"], "report.md")

with tabs[4]:
    gq = st.text_input("Research question", key="gap_q")
    if st.button("Run research agent", key="gap") and gq:
        with st.spinner("Agent is drafting, critiquing and re-searching..."):
            res = call("POST", "/research-gaps", json={"question": gq, "doc_ids": doc_ids})
        if res:
            st.markdown("**Agent steps**\n" + "\n".join(f"- {s}" for s in res["agent_steps"]))
            st.markdown(res["answer"])
            c1, c2 = st.columns(2)
            c1.markdown("#### Still missing\n" + "\n".join(f"- {g}" for g in res["remaining_gaps"]))
            c2.markdown("#### Suggested further research\n"
                        + "\n".join(f"- {g}" for g in res["suggested_research"]))
            show_sources(res["sources"])
