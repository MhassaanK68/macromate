"""Set Streamlit options before `import streamlit` so no `.streamlit/` folder is required."""

import os

_STREAMLIT = {
    "STREAMLIT_GLOBAL_DEVELOPMENT_MODE": "false",
    "STREAMLIT_SERVER_HEADLESS": "true",
    "STREAMLIT_SERVER_MAX_UPLOAD_SIZE": "10",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    "STREAMLIT_CLIENT_TOOLBAR_MODE": "viewer",
    "STREAMLIT_CLIENT_SHOW_ERROR_DETAILS": "none",
    "STREAMLIT_THEME_BASE": "light",
    "STREAMLIT_THEME_PRIMARY_COLOR": "#235C41",
    "STREAMLIT_THEME_BACKGROUND_COLOR": "#F7F8F2",
    "STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR": "#EDF2E3",
    "STREAMLIT_THEME_TEXT_COLOR": "#203E31",
    "STREAMLIT_THEME_FONT": "sans serif",
}


def configure_streamlit():
    for key, value in _STREAMLIT.items():
        os.environ.setdefault(key, value)
