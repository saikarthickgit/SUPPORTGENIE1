"""Knowledge Base — search articles directly, and browse everything indexed
(seed articles + any files you've dropped in data/uploads/).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from ui.components import confidence_bar  # noqa: E402
from ui.state import get_agent  # noqa: E402
from ui.theme import inject_theme  # noqa: E402

st.set_page_config(page_title="Knowledge Base — SupportGenie", page_icon="📚", layout="wide")
inject_theme()

agent = get_agent()

st.markdown('<div class="page-title">Knowledge Base</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Search articles, or browse everything currently indexed.</div>', unsafe_allow_html=True)

query = st.text_input("Search the knowledge base", placeholder="e.g. how do I reset my password?")
if query:
    matches = agent.search_kb(query, k=3)
    if not matches:
        st.info("No matching articles found.")
    for m in matches:
        with st.container(border=True):
            st.markdown(f"**{m['title']}**  ·  `{m['id']}`")
            st.caption(f"Confidence Score: {m['confidence']}%")
            confidence_bar(m["confidence"])
            with st.expander("Expand"):
                st.write(m["snippet"])

st.divider()
seed_docs = [d for d in agent.documents if d.metadata.get("origin") != "upload"]
uploaded_docs = [d for d in agent.documents if d.metadata.get("origin") == "upload"]

st.markdown(f"##### Articles ({len(seed_docs)})")
for doc in seed_docs:
    with st.expander(f"[{doc.metadata['id']}] {doc.metadata['title']}"):
        st.write(doc.page_content.split(". ", 1)[-1])

if uploaded_docs:
    st.divider()
    by_file: dict[str, list] = {}
    for d in uploaded_docs:
        by_file.setdefault(d.metadata["file"], []).append(d)
    st.markdown(f"##### Uploaded files ({len(by_file)})")
    for filename, docs in by_file.items():
        with st.expander(f"📄 {filename} ({len(docs)} sections)"):
            for d in docs:
                st.caption(f"`{d.metadata['id']}`")
                st.write(d.page_content[:300] + ("..." if len(d.page_content) > 300 else ""))
