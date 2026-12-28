"""Hypothesis settings shared by the release-script property tests.

Pytest loads this conftest for the modules in this directory only. It sits in
`tests/` rather than in `scripts/release/`, so `--doctest-modules` never
imports it as a documented module of the release driver.

Re-use policy: this file holds only settings. Import no module from here; a
test that needs a different deadline sets it on its own `@settings(...)`.
"""

from hypothesis import settings

# Hypothesis's default 200 ms deadline measures wall-clock time, so on a loaded
# host it fails properties whose logic is correct. These suites check logic,
# not latency. A per-test settings(...) still overrides this profile, so a test
# that needs its own deadline keeps it. This mirrors the profile in
# tests/workflow_contracts/conftest.py; the two suites share no import path.
settings.register_profile("chutoro-no-deadline", deadline=None)
settings.load_profile("chutoro-no-deadline")
