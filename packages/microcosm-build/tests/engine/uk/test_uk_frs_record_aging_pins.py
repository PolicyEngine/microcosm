"""The FRS year ager's pinned engine levels match the installed engine (microcosm#1765)."""

from microcosm.build.uk_runtime import frs_aging
from microcosm.build.uk_runtime import hmrc_uprating as hu


def test_the_aging_pins_match_the_installed_engine() -> None:
    pins = frs_aging.uk_frs_aging_pins()

    assert pins["engine"]["version"] == hu.installed_engine_version()
    assert pins["engine"]["version"] == hu.pinned_engine_version()
    for path, by_instant in pins["values"].items():
        for instant, value in by_instant.items():
            assert hu.live_engine_parameter_value(path, instant) == float(value), (
                path,
                instant,
            )
