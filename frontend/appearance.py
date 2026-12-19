import json
from pathlib import Path

import streamlit as st
import streamlit.components.v2 as components


PALETTES = json.loads((Path(__file__).resolve().parents[1] / "palettes.json").read_text(encoding="utf-8"))


system_scheme = components.component("documind_system_scheme", js="""
export default function({setStateValue, data}) {
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  let known = data?.known;
  const report = () => {
    if (known !== media.matches) { known = media.matches; setStateValue('dark', known); }
  };
  report();
  media.addEventListener('change', report);
  return () => media.removeEventListener('change', report);
}
""")


def choose_appearance() -> tuple[dict[str, str], bool]:
    detected = system_scheme(key="system_scheme", data={"known": st.session_state.get("dm_system_dark")},
                             on_dark_change=lambda: None)
    if isinstance(detected.dark, bool):
        st.session_state["dm_system_dark"] = detected.dark
    modes = ["system", "light", "dark"]
    saved_mode = st.query_params.get("mode", "system")
    mode = st.selectbox("Mode", modes, index=modes.index(saved_mode) if saved_mode in modes else 0,
                        format_func=str.title, key="appearance_mode")
    dark = (detected.dark is True) if mode == "system" else mode == "dark"
    scheme = "dark" if dark else "light"
    options = [key for key, palette in PALETTES.items() if palette["mode"] == scheme]
    signature = (mode, scheme)
    previous = st.session_state.get("appearance_signature")
    if previous is not None and signature != previous:
        st.session_state["appearance_palette"] = options[0]
    elif st.session_state.get("appearance_palette") not in options:
        saved = st.query_params.get("theme", st.query_params.get(f"{scheme}_theme", ""))
        st.session_state["appearance_palette"] = saved if saved in options else options[0]
    st.session_state["appearance_signature"] = signature
    selected = st.selectbox("Theme", options, format_func=lambda option: PALETTES[option]["name"],
                            key="appearance_palette")
    st.query_params["mode"] = mode
    st.query_params["theme"] = selected
    for legacy in ("light_theme", "dark_theme"):
        if legacy in st.query_params:
            del st.query_params[legacy]
    st.caption("Changing mode starts with its default theme. Choose another theme if you like.")
    return PALETTES[selected], dark


def apply_palette(palette: dict[str, str], dark: bool) -> None:
    marker, ink = ("#7a5ad8", "#fffaff") if dark else ("#ffe775", "#332900")
    colors = ";".join(f"--dm-{name}:{value}" for name, value in palette.items() if value.startswith("#"))
    st.html(
        f"""
        <style>
          :root {{ {colors}; color-scheme: {'dark' if dark else 'light'}; }}
          .stApp {{ background: var(--dm-background); color: var(--dm-text); }}
          #MainMenu {{ display: none; }}
          .stApp :is(input,textarea,select), .stApp [data-baseweb="select"] > div,
          .stApp [data-baseweb="base-input"], .stApp [data-baseweb="input"],
          .stApp [data-baseweb="textarea"] {{ background: var(--dm-surface); color: var(--dm-text); border-color: var(--dm-border); }}
          .stApp input::placeholder, .stApp textarea::placeholder {{ color: var(--dm-muted); }}
          .stApp button:not([kind="primary"]):not([kind="primaryFormSubmit"]) {{ color: var(--dm-text); background: var(--dm-surface); border-color: var(--dm-border); }}
          .stApp [data-baseweb="select"] :is(span,div,input),
          .stApp :is([data-testid="stFileUploaderFileName"],[data-testid="stExpander"],label) {{ color: var(--dm-text); }}
          [data-baseweb="popover"] :is(ul,li), [role="listbox"] {{ background: var(--dm-surface); color: var(--dm-text); }}
          [role="option"][aria-selected="true"] {{ background: var(--dm-selection); }}
          .stApp :is([data-testid="stExpander"],[data-testid="stAlertContainer"]) {{ background: var(--dm-surface); border-color: var(--dm-border); }}
          .stApp [data-testid="stFileUploaderFile"] {{ color: var(--dm-text); }}
          .stApp [data-testid="stExpander"] summary {{ background: var(--dm-selection); color: var(--dm-text); }}
          .stApp :is(small, [data-testid="stFileUploaderFileData"], [data-testid="stFileUploaderDropzoneInstructions"]) {{ color: var(--dm-muted); }}
          .stApp code {{ background: var(--dm-selection); color: var(--dm-accent); }}
          .stApp svg, .stApp [data-testid="stIconMaterial"] {{ color: inherit; }}
          .stApp hr {{ border-color: var(--dm-border); }}
          [role="listbox"] [role="option"] {{ color: var(--dm-text); }}
          [role="listbox"] [role="option"]:is([data-focused], [aria-selected="true"]) {{ background: var(--dm-selection); }}
          [data-testid="stHeader"] {{ background: var(--dm-background); }}
          [data-testid="stSidebar"] {{ background: var(--dm-selection); }}
          .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stHeading"],
          .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stText"] {{ color: var(--dm-text); }}
          .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{ color: var(--dm-muted); }}
          .stApp a, .stApp [role="tab"][aria-selected="true"] {{ color: var(--dm-accent); }}
          .stApp :is([data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"]) {{
            color: var(--dm-text);
          }}
          .stApp :is([data-testid="stFileUploaderDropzone"],[data-testid="stVerticalBlockBorderWrapper"]) {{
            background: var(--dm-surface); border-color: var(--dm-border);
          }}
          .stApp :is(button[kind="primary"],button[kind="primaryFormSubmit"]) {{
            background: var(--dm-button); color: var(--dm-button-text); border-color: var(--dm-button);
          }}
          .stApp :is(button[kind="primary"],button[kind="primaryFormSubmit"]) [data-testid="stMarkdownContainer"] {{
            color: inherit;
          }}
          .stApp :focus-visible {{ outline-color: var(--dm-accent); }}
          .dm-answer, .dm-field, .dm-full-passage {{ line-height: 1.7; color: var(--dm-text); }}
          .dm-full-passage {{ white-space: pre-wrap; }}
          .dm-query-hit, .dm-relevant-sentence {{
            padding: 0 .12em; border-radius: .2em; background: {marker}; color: {ink};
            font-weight: 650; box-decoration-break: clone; -webkit-box-decoration-break: clone;
          }}
        </style>
        """
    )
