"""Compatibility import surface for Scenario sequence templates.

The implementation lives in :mod:`generation_studio.sequence`; this module
keeps the more discoverable ``sequence_template`` name available to API and
migration adapters without introducing a second domain model.
"""

from .sequence import *  # noqa: F401,F403
