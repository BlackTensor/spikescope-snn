"""Cross-page navigation registry.

The ``st.Page`` objects for this multi-page app (built with ``st.navigation``)
are created in the entry script ``app.py``. A page that wants an in-page
``st.page_link`` to *another* page needs those objects, but importing the entry
script from a page would be circular (and would re-execute it). This tiny module
is the shared handoff: ``app.py`` calls :func:`register` once at startup after
building the pages, and each page reads the objects it needs. It imports nothing,
so there is no import cycle.
"""

from __future__ import annotations

HOME_PAGE = None
RESULTS_PAGE = None


def register(home_page, results_page) -> None:
    """Record the app's page objects for in-page nav links (called by app.py)."""
    global HOME_PAGE, RESULTS_PAGE
    HOME_PAGE = home_page
    RESULTS_PAGE = results_page
