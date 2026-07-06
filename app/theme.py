"""Shared dark-technical theme for the SpikeScope Streamlit app (Phase 9.1).

This module is the app's single styling surface. It defines the palette (mirrored
from ``src/viz/plots.py`` so the web app and the static PNG assets read as ONE
product), injects the global CSS, and exposes a few small layout helpers
(hero header, section eyebrow, placeholder panel) that Pages 1 and 2 reuse.

Design intent (per CLAUDE.md, LOCKED): dark-technical base with a
monitoring-product feel, but polished -- strong typography, generous spacing,
never harsh. No emojis anywhere.

9.1 scope is the shell + nav only: this file owns the look; the pages own their
(currently placeholder) structure. Real content/data wiring is 9.2 onward.
"""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Palette -- identical hex values to src/viz/plots.py (kept in sync by hand so
# the app carries no matplotlib/torch import cost just to know its colours).
# ---------------------------------------------------------------------------
# Layered navy-slate neutrals (redesign): the page plane is a soft dark navy,
# not flat near-black, and surfaces climb an elevation ladder (page < panel <
# raised) so the UI has depth. Accent hues are kept STABLE -- their meaning is
# locked into the plots / metrics story, so only the neutrals moved.
BG = "#0f1420"          # page plane (app background) -- soft dark navy, not black
SURFACE = "#161c28"     # panels, cards, sidebar, chart surface
SURFACE_2 = "#1f2735"   # raised / hover surface, chips
BORDER = "#2b3648"      # hairline borders, gridlines (softer, bluer)
BORDER_STRONG = "#3a475c"  # emphasized dividers
FG = "#e6edf3"          # primary text (crisper on the deeper ground)
FG_MUTED = "#9aa7b8"    # secondary text, the telemetry-trace neutral
FG_DIM = "#6b7889"      # tertiary text, chart tick labels, byline
ON = "#58a6ff"          # brand blue (ON channel, probability, primary accent)
OFF = "#f0883e"         # amber (OFF channel, LSTM identity)
ANOM = "#f85149"        # red (anomaly band)
SNN = "#3fb950"         # green (SNN identity, the efficient one)
VIOLET = "#a371f7"      # tuned-threshold accent

# Typography: a calm technical stack. System sans for body so nothing is
# fetched over the network (offline/free per CLAUDE.md); mono for the technical
# eyebrow labels that give the monitoring-product feel.
FONT_SANS = ('-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
             '"Helvetica Neue", Arial, sans-serif')
FONT_MONO = ('"SFMono-Regular", "JetBrains Mono", "Cascadia Code", Consolas, '
             '"Liberation Mono", Menlo, monospace')

# App identity strings (reused across pages / page-config).
APP_NAME = "SpikeScope"
APP_TAGLINE = "Event-driven anomaly detection that stays computationally silent until it matters."
ATTRIBUTION = "Built by Shayan Ansari · 2026"


def _global_css() -> str:
    """The single global stylesheet for the dark-technical shell."""
    return f"""
    <style>
      /* ---- base surfaces & typography -------------------------------- */
      .stApp {{
          background: {BG};
          /* subtle depth: a faint blue glow at the top, so the ground reads
             as a lit surface rather than flat black. */
          background-image: radial-gradient(1100px 550px at 50% -12%,
              rgba(88, 166, 255, 0.06), transparent 70%);
          background-attachment: fixed;
          color: {FG};
          font-family: {FONT_SANS};
      }}
      .block-container {{
          max-width: 1080px;
          padding-top: 3.2rem;
          padding-bottom: 5rem;
      }}
      h1, h2, h3, h4 {{
          font-family: {FONT_SANS};
          color: {FG};
          letter-spacing: -0.01em;
          font-weight: 650;
      }}
      p, li {{ color: {FG}; line-height: 1.7; }}
      a {{ color: {ON}; text-decoration: none; }}
      a:hover {{ text-decoration: underline; }}
      /* breathing room around embedded charts (st.pyplot) */
      [data-testid="stImage"], [data-testid="stImageContainer"] {{
          margin: 0.9rem 0;
      }}

      /* ---- hide default Streamlit chrome for a product feel ---------- */
      #MainMenu {{ visibility: hidden; }}
      footer {{ visibility: hidden; }}
      [data-testid="stDecoration"] {{ display: none; }}

      /* ---- sidebar (the nav lives here) ------------------------------ */
      [data-testid="stSidebar"] {{
          background: {SURFACE};
          border-right: 1px solid {BORDER};
      }}
      [data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}
      /* Streamlit's st.navigation link items */
      [data-testid="stSidebarNav"] a {{
          border-radius: 8px;
          margin: 2px 0;
          color: {FG_MUTED};
          font-size: 0.95rem;
      }}
      [data-testid="stSidebarNav"] a:hover {{
          background: {SURFACE_2};
          color: {FG};
          text-decoration: none;
      }}
      [data-testid="stSidebarNav"] a[aria-current="page"] {{
          background: {SURFACE_2};
          color: {FG};
          box-shadow: inset 3px 0 0 {ON};
      }}

      /* ---- reusable building blocks ---------------------------------- */
      .ss-eyebrow {{
          font-family: {FONT_MONO};
          font-size: 0.72rem;
          letter-spacing: 0.18em;
          text-transform: uppercase;
          color: {FG_MUTED};
          margin-bottom: 0.5rem;
      }}
      .ss-hero {{
          position: relative;
          background:
              radial-gradient(700px 320px at 12% -40%, rgba(88,166,255,0.10), transparent 70%),
              {SURFACE};
          border: 1px solid {BORDER};
          border-radius: 18px;
          padding: 2.6rem 2.6rem 2.1rem 2.6rem;
          margin-bottom: 3rem;
          box-shadow: 0 20px 44px -26px rgba(0,0,0,0.75),
                      inset 0 1px 0 rgba(255,255,255,0.04);
      }}
      .ss-hero h1 {{
          font-size: clamp(2.8rem, 6vw, 4.4rem);
          font-weight: 800;
          letter-spacing: -0.03em;
          line-height: 1.02;
          margin: 0 0 0.9rem 0;
          /* restrained gradient: crisp ink fading into brand blue */
          background: linear-gradient(100deg, {FG} 0%, #9fc7ff 55%, {ON} 115%);
          -webkit-background-clip: text;
          background-clip: text;
          -webkit-text-fill-color: transparent;
      }}
      .ss-hero .ss-tagline {{
          font-size: 1.22rem;
          font-weight: 400;
          color: {FG_MUTED};
          max-width: 46rem;
          line-height: 1.5;
          margin: 0 0 1.6rem 0;
      }}
      .ss-hero-meta {{
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          margin: 0 0 1.6rem 0;
      }}
      .ss-chip {{
          font-family: {FONT_MONO};
          font-size: 0.72rem;
          letter-spacing: 0.04em;
          color: {FG_MUTED};
          background: {SURFACE_2};
          border: 1px solid {BORDER};
          border-radius: 999px;
          padding: 0.3rem 0.75rem;
          white-space: nowrap;
      }}
      /* the signed byline -- mono, tracked, uppercase, accent dot; a real
         signature, clearly distinct from body text yet secondary to the title */
      .ss-attrib {{
          display: inline-flex;
          align-items: center;
          gap: 0.55rem;
          font-family: {FONT_MONO};
          font-size: 0.75rem;
          font-weight: 500;
          letter-spacing: 0.16em;
          text-transform: uppercase;
          color: {FG_DIM};
          padding-top: 1.2rem;
          border-top: 1px solid {BORDER};
      }}
      .ss-attrib::before {{
          content: "";
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: {ON};
          box-shadow: 0 0 10px 1px rgba(88,166,255,0.5);
      }}
      .ss-section-head {{ margin-top: 2.8rem; }}
      .ss-section-title {{
          font-size: 1.6rem;
          font-weight: 700;
          margin: 0 0 0.4rem 0;
      }}
      .ss-card {{
          background: {SURFACE};
          border: 1px solid {BORDER};
          border-radius: 14px;
          padding: 1.6rem 1.8rem;
          margin: 0.7rem 0 1.6rem 0;
          box-shadow: 0 14px 34px -28px rgba(0,0,0,0.7),
                      inset 0 1px 0 rgba(255,255,255,0.03);
      }}

      /* ---- prose + feature grid (plain-language explainers) ---------- */
      .ss-lead {{
          font-size: 1.06rem;
          color: {FG};
          max-width: 52rem;
          margin: 0.4rem 0 1.1rem 0;
          line-height: 1.7;
      }}
      .ss-feature-grid {{
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 1.4rem;
          margin: 1.2rem 0 1.6rem 0;
      }}
      @media (max-width: 720px) {{
          .ss-feature-grid {{ grid-template-columns: 1fr; }}
      }}
      .ss-feature {{
          background: {SURFACE};
          border: 1px solid {BORDER};
          border-radius: 14px;
          padding: 1.4rem 1.4rem;
          box-shadow: 0 14px 34px -28px rgba(0,0,0,0.7),
                      inset 0 1px 0 rgba(255,255,255,0.03);
      }}
      .ss-feature h4 {{ font-size: 1.05rem; margin: 0 0 0.45rem 0; }}
      .ss-feature p {{
          font-size: 0.92rem;
          color: {FG_MUTED};
          margin: 0;
          line-height: 1.6;
      }}

      /* ---- glossary / concept list (term + explanation) ------------- */
      .ss-concept {{
          display: grid;
          grid-template-columns: 240px 1fr;
          gap: 1.4rem;
          padding: 1.15rem 0;
          border-top: 1px solid {BORDER};
      }}
      .ss-concept:last-child {{ border-bottom: 1px solid {BORDER}; }}
      @media (max-width: 720px) {{
          .ss-concept {{ grid-template-columns: 1fr; gap: 0.35rem; }}
      }}
      .ss-concept-term {{
          font-weight: 650;
          color: {FG};
          font-size: 1.02rem;
          line-height: 1.4;
      }}
      .ss-concept p {{
          margin: 0;
          color: {FG_MUTED};
          font-size: 0.95rem;
          line-height: 1.65;
      }}
      .ss-placeholder {{
          background: {SURFACE};
          border: 1px dashed {BORDER};
          border-radius: 12px;
          padding: 1.6rem 1.5rem;
          margin: 0.6rem 0 1.4rem 0;
          color: {FG_MUTED};
      }}
      .ss-placeholder .ss-ph-task {{
          font-family: {FONT_MONO};
          font-size: 0.72rem;
          letter-spacing: 0.12em;
          color: {ON};
          text-transform: uppercase;
      }}
      /* ---- data tables (results) ------------------------------------ */
      .ss-table-wrap {{ overflow-x: auto; margin: 0.7rem 0 1.1rem 0; }}
      .ss-table {{
          border-collapse: collapse;
          width: 100%;
          font-size: 0.9rem;
          font-variant-numeric: tabular-nums;
      }}
      .ss-table th, .ss-table td {{
          padding: 0.5rem 0.7rem;
          text-align: right;
          border-bottom: 1px solid {BORDER};
          white-space: nowrap;
      }}
      .ss-table thead th {{
          color: {FG_MUTED};
          font-weight: 600;
          font-size: 0.74rem;
          letter-spacing: 0.04em;
          text-transform: uppercase;
      }}
      .ss-table td:first-child, .ss-table th:first-child {{ text-align: left; }}
      .ss-table tbody tr:hover {{ background: {SURFACE}; }}
      .ss-table .ss-grp {{ text-align: center; border-left: 1px solid {BORDER}; }}
      .ss-table td.ss-grpcol {{ border-left: 1px solid {BORDER}; }}
      .ss-sub {{
          display: block;
          color: {FG_MUTED};
          font-size: 0.72rem;
          font-family: {FONT_MONO};
      }}

      /* ---- stat tiles (headline KPIs) ------------------------------- */
      .ss-stat-grid {{
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 1.1rem;
          margin: 0.9rem 0 1.4rem 0;
      }}
      @media (max-width: 720px) {{
          .ss-stat-grid {{ grid-template-columns: repeat(2, 1fr); }}
      }}
      .ss-stat {{
          background: {SURFACE};
          border: 1px solid {BORDER};
          border-radius: 14px;
          padding: 1.1rem 1.2rem;
          box-shadow: 0 14px 34px -28px rgba(0,0,0,0.7),
                      inset 0 1px 0 rgba(255,255,255,0.03);
      }}
      .ss-stat-val {{
          font-size: 2.1rem;
          font-weight: 700;
          color: {FG};
          letter-spacing: -0.02em;
          line-height: 1.1;
      }}
      .ss-stat-cap {{
          color: {FG_MUTED};
          font-size: 0.8rem;
          margin-top: 0.3rem;
          line-height: 1.4;
      }}

      /* ---- sub-heading + callout note ------------------------------- */
      .ss-subhead {{
          font-size: 1.1rem;
          font-weight: 650;
          color: {FG};
          margin: 1.3rem 0 0.3rem 0;
      }}
      .ss-note {{
          background: {SURFACE};
          border: 1px solid {BORDER};
          border-radius: 10px;
          padding: 1rem 1.2rem;
          margin: 0.9rem 0 1.3rem 0;
      }}
      .ss-note-title {{
          font-family: {FONT_MONO};
          font-size: 0.72rem;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          color: {FG_MUTED};
          margin-bottom: 0.4rem;
      }}
      .ss-note p {{ margin: 0; color: {FG_MUTED}; font-size: 0.92rem; line-height: 1.6; }}

      /* ---- in-page nav call-to-action (st.page_link) ---------------- */
      [data-testid="stPageLink"] a {{
          background: {SURFACE_2};
          border: 1px solid {ON};
          border-radius: 8px;
          padding: 0.65rem 1rem;
          justify-content: center;
      }}
      [data-testid="stPageLink"] a:hover {{
          background: rgba(88, 166, 255, 0.12);
          text-decoration: none;
      }}
      [data-testid="stPageLink"] a p,
      [data-testid="stPageLink"] a span {{
          color: {ON};
          font-weight: 600;
      }}

      .ss-footer {{
          margin-top: 3rem;
          padding-top: 1.2rem;
          border-top: 1px solid {BORDER};
          color: {FG_MUTED};
          font-size: 0.85rem;
          display: flex;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 0.5rem;
      }}
    </style>
    """


def apply_theme() -> None:
    """Inject the global stylesheet. Call once at the top of every page."""
    st.markdown(_global_css(), unsafe_allow_html=True)


def hero(
    title: str,
    tagline: str,
    eyebrow: str | None = None,
    meta: list[str] | None = None,
) -> None:
    """Render the page hero / masthead: eyebrow, title, one-line tagline,
    optional identity chips, and the ``Built by Shayan Ansari · 2026``
    attribution. ``meta`` is a short list of factual identity tags (what the
    product is), not an explainer -- the plain-language explanation is its own
    section below the header.
    """
    eyebrow_html = f'<div class="ss-eyebrow">{eyebrow}</div>' if eyebrow else ""
    meta_html = ""
    if meta:
        chips = "".join(f'<span class="ss-chip">{m}</span>' for m in meta)
        meta_html = f'<div class="ss-hero-meta">{chips}</div>'
    st.markdown(
        f"""
        <div class="ss-hero">
          {eyebrow_html}
          <h1>{title}</h1>
          <p class="ss-tagline">{tagline}</p>
          {meta_html}
          <div class="ss-attrib">{ATTRIBUTION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, eyebrow: str | None = None) -> None:
    """Render a section heading with an optional mono eyebrow label."""
    eyebrow_html = f'<div class="ss-eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="ss-section-head">{eyebrow_html}'
        f'<div class="ss-section-title">{title}</div></div>',
        unsafe_allow_html=True,
    )


def lead(text: str) -> None:
    """Render a lead / body paragraph in the plain-language explainer style."""
    st.markdown(f'<p class="ss-lead">{text}</p>', unsafe_allow_html=True)


def feature_grid(items: list[tuple[str, str, str]]) -> None:
    """Render a responsive grid of short explainer cards.

    ``items`` is a list of ``(title, body, accent_hex)`` tuples; the accent
    colour is drawn as a left rule so each card carries a semantic hue without
    relying on colour alone to convey meaning (the title states it in words).
    """
    cards = "".join(
        f'<div class="ss-feature" style="border-left:3px solid {accent}">'
        f"<h4>{title}</h4><p>{body}</p></div>"
        for title, body, accent in items
    )
    st.markdown(
        f'<div class="ss-feature-grid">{cards}</div>',
        unsafe_allow_html=True,
    )


def concept_list(items: list[tuple[str, str]]) -> None:
    """Render a glossary-style list of ``(term, explanation)`` pairs.

    Two columns on wide screens (term left, explanation right), stacked on
    narrow screens. Used for the plain-language concept primer.
    """
    rows = "".join(
        f'<div class="ss-concept"><div class="ss-concept-term">{term}</div>'
        f"<p>{body}</p></div>"
        for term, body in items
    )
    st.markdown(rows, unsafe_allow_html=True)


def subhead(text: str) -> None:
    """A lighter heading for a sub-topic within a section."""
    st.markdown(f'<div class="ss-subhead">{text}</div>', unsafe_allow_html=True)


def note(body: str, accent: str | None = None, title: str | None = None) -> None:
    """A bordered callout card (left-accent), e.g. for honesty caveats."""
    accent = accent or FG_MUTED
    title_html = f'<div class="ss-note-title">{title}</div>' if title else ""
    st.markdown(
        f'<div class="ss-note" style="border-left:3px solid {accent}">'
        f"{title_html}<p>{body}</p></div>",
        unsafe_allow_html=True,
    )


def table(html: str) -> None:
    """Render a pre-built ``.ss-table`` inside a horizontal-scroll wrapper."""
    st.markdown(f'<div class="ss-table-wrap">{html}</div>', unsafe_allow_html=True)


def stat_grid(items: list[tuple[str, str, str]]) -> None:
    """Render headline stat tiles. Each item = ``(value, caption, accent_hex)``.

    The accent is a decorative top-rule; the big value stays in foreground ink
    and the caption states the meaning in words (so colour is never the only
    carrier of meaning).
    """
    cards = "".join(
        f'<div class="ss-stat" style="border-top:3px solid {accent}">'
        f'<div class="ss-stat-val">{val}</div>'
        f'<div class="ss-stat-cap">{cap}</div></div>'
        for val, cap, accent in items
    )
    st.markdown(f'<div class="ss-stat-grid">{cards}</div>', unsafe_allow_html=True)


def placeholder(task: str, note: str) -> None:
    """A clearly-marked placeholder panel (shell only; filled in later tasks)."""
    st.markdown(
        f"""
        <div class="ss-placeholder">
          <div class="ss-ph-task">Task {task}</div>
          <div style="margin-top:0.4rem">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer() -> None:
    """A thin footer rule with attribution, matching the asset aesthetic."""
    st.markdown(
        f"""
        <div class="ss-footer">
          <span>{APP_NAME} — spiking-neural-network anomaly detection</span>
          <span>{ATTRIBUTION}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
