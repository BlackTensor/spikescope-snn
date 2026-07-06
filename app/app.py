"""SpikeScope Streamlit app -- entry point and page router (Phase 9.1).

Run with:  streamlit run app/app.py

This is the shell: it applies the dark-technical theme, defines the two pages,
and wires the navigation between them via ``st.navigation`` (sidebar nav is the
mechanism; explicit in-page nav controls are Phase 9.6 / 9.10). Page content is
placeholder-only at 9.1 -- real explainers, the live demo, and the results
wiring land in 9.2 onward.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the app's own directory importable regardless of the working directory
# Streamlit is launched from (so ``import theme`` / ``from pages import results``
# resolve under ``streamlit run``, AppTest, or any CWD).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

import demo
import nav
import theme
from pages import results


def _energy_bracket() -> str | None:
    """The 'Nx to Mx less energy' bracket, read from metrics.json.

    Returns a string like ``"<lo>x to <hi>x"`` (count-everything -> synaptic-op
    basis) so the Page-1 overview never hardcodes the figure. Returns None if
    metrics.json is absent/malformed, in which case the caller uses number-free
    wording (never a fabricated fallback).
    """
    try:
        ep = results.load_metrics()["energy"]["energy_proxy"]
        lo = round(ep["count_everything_basis"]["energy_ratio_lstm_over_snn"])
        hi = round(ep["synaptic_op_basis"]["energy_ratio_lstm_over_snn"])
        return f"{lo}x to {hi}x"
    except Exception:
        return None


def home() -> None:
    """Page 1 -- Home / Live Demo: masthead, plain-language explainers, the live
    SNN demo, and the nav to Results."""
    theme.apply_theme()

    theme.hero(
        title=theme.APP_NAME,
        tagline=theme.APP_TAGLINE,
        eyebrow="Spiking Neural Network · Energy-Aware Anomaly Detection",
        meta=[
            "LIF SNN — built from scratch",
            "NAB · AWS CloudWatch CPU",
            "CPU-only · local",
        ],
    )

    theme.section("What this project does", eyebrow="Overview")
    theme.lead(
        "SpikeScope watches a real server's CPU usage as it streams in and "
        "raises an alert the moment the signal starts behaving abnormally. "
        "What makes it unusual is the model doing the watching: a spiking "
        "neural network, inspired by how biological neurons communicate. "
        "Instead of recalculating on every reading, it stays computationally "
        "silent while things look normal and only \"fires\" when the signal "
        "changes -- the way a smoke alarm stays quiet until there is smoke."
    )
    theme.lead(
        "That event-driven design is the whole point. Because the network "
        "does work only when something happens, it performs far fewer "
        "operations than a conventional model monitoring the same stream. "
        "SpikeScope trains it on real cloud telemetry, then measures -- with "
        "real numbers, not claims -- how much less compute it uses than a "
        "standard LSTM doing the identical job."
    )
    ratios = _energy_bracket()
    energy_body = (
        f"Computing only on events, it uses an estimated {ratios} less "
        "arithmetic energy than a comparably sized LSTM. See Results for the "
        "full, labeled breakdown."
        if ratios else
        "Computing only on events, it uses far less arithmetic energy than a "
        "comparably sized LSTM. See Results for the labeled estimate."
    )
    theme.feature_grid(
        [
            (
                "Stays asleep",
                "While telemetry looks normal, the network barely computes. It "
                "responds to change rather than to the raw level, so a calm "
                "signal keeps it quiet.",
                theme.FG_MUTED,
            ),
            (
                "Fires on change",
                "When an anomaly begins, the incoming signal becomes a burst of "
                "spikes and the network wakes up to flag it, timestamped, as "
                "the data streams.",
                theme.ON,
            ),
            (
                "Uses far less energy",
                energy_body,
                theme.SNN,
            ),
        ]
    )

    theme.section("Basic concepts", eyebrow="Primer")
    theme.lead("Four ideas are enough to follow how SpikeScope works.")
    theme.concept_list(
        [
            (
                "Spiking neural network",
                "A conventional neural network passes smooth numbers between its "
                "units on every step. A spiking network instead communicates "
                "with discrete, all-or-nothing pulses called spikes, like "
                "biological neurons. A unit gathers input over time and stays "
                "quiet until it builds up enough to cross a threshold, then "
                "emits one spike and resets. If little is happening it emits "
                "nothing, so most of the network is silent most of the time. "
                "SpikeScope's neurons are leaky integrate-and-fire (LIF) units, "
                "written from scratch.",
            ),
            (
                "Spike encoding",
                "The raw signal is a stream of real numbers -- CPU usage per "
                "reading -- but the network speaks in spikes, so the signal is "
                "converted first. SpikeScope uses delta encoding: it emits a "
                "spike only when the value moves more than a set amount from "
                "where it last settled. A steady signal produces almost no "
                "spikes; a sharp rise or fall produces a burst. The front end "
                "encodes change, not the level itself.",
            ),
            (
                "Event-driven detection",
                "Because a calm signal creates few spikes, and the neurons only "
                "work when they receive spikes, the network does almost nothing "
                "during normal operation and activates when the input starts "
                "changing. An anomaly that shifts or destabilizes the signal "
                "produces a burst of spikes at its onset, and the network reacts "
                "to that burst. Detection is a side effect of activity rather "
                "than scanning every reading with equal effort.",
            ),
            (
                "The energy angle",
                "Every spike a unit does not emit is arithmetic the hardware "
                "does not perform. A dense model -- here, an LSTM -- computes a "
                "fixed amount of work on every reading whether or not anything "
                "is happening; the spiking network's work scales with how much "
                "is happening. On mostly-normal telemetry that gap is large. "
                "SpikeScope measures it by counting operations and reports it on "
                "the Results page as an estimate, with its assumptions stated.",
            ),
        ]
    )

    theme.section("Live demo", eyebrow="Real trained SNN — CPU inference")
    demo.render()

    # 9.6 -- explicit in-page nav to Page 2 (the sidebar nav also works; this is
    # a clear call-to-action so a reader is never stuck on Page 1).
    theme.section("Results and visualizations", eyebrow="Next")
    theme.lead(
        "Detection quality (SNN vs LSTM), the energy comparison, and the full "
        "visualization gallery are on the Results page."
    )
    st.page_link(RESULTS_PAGE, label="Open Results and Visualizations",
                 width="stretch")

    theme.footer()


# Page objects at module scope so both the nav and the in-page ``st.page_link``
# controls can reference the SAME registered pages. set_page_config must be the
# first Streamlit command, so it runs here (before any st.Page is created).
st.set_page_config(
    page_title=theme.APP_NAME,
    page_icon=None,
    layout="centered",
    initial_sidebar_state="expanded",
)

HOME_PAGE = st.Page(home, title="Home / Live Demo", url_path="home", default=True)
RESULTS_PAGE = st.Page(results.render, title="Results & Visualizations",
                       url_path="results")

# Share the page objects so each page's in-page nav links (9.6 / 9.10) can
# reference the SAME registered pages without importing this entry script.
nav.register(HOME_PAGE, RESULTS_PAGE)


def main() -> None:
    st.navigation(
        {"SpikeScope": [HOME_PAGE, RESULTS_PAGE]},
        position="sidebar",
    ).run()


if __name__ == "__main__":
    main()
