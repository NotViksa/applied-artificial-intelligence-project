"""A little CSS, kept deliberately small."""

from __future__ import annotations

import streamlit as st

CSS = """
.stApp { background: #ffffff; }

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 100%;
    padding: 1.6rem 3rem 3rem;
}

h1, h2, h3 {
    font-family: Georgia, "Times New Roman", serif;
    letter-spacing: -0.015em;
}

h1 { font-size: 2.4rem; margin-bottom: 1.2rem; }

[data-testid="stTabs"] { margin-bottom: 1.2rem; }

[data-testid="stDataFrame"] { border: 1px solid #e5e5e5; }

* { border-radius: 0 !important; }
"""


def apply() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
