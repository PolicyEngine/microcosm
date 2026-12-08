"""The names the SPI support channel's two copy stages share with their readers.

``spi_support_channel`` copies FRS households onto the SPI tape and
``spi_income_band_donors`` reserves income band donors beside them. Both
mint their copies in one field of the copy-id table, at fixed ordinals. The
copy stage that places those copies (``spine_geography``), the band donor
gate (``stage_health``) and the two stages themselves read the field, the
ordinals, the band donor columns and the seating tokens.

This module holds the names alone, nothing that computes, so a reader keys
on the names without keying on a stage's module, every edit to which would
otherwise re-key the reader (the rule ``frs_area_draw_columns`` follows).
The copy kinds and the seating forms are closed sets a reader selects by, so
each reader of one hashes this module.
Each reader held its own spelling before, with a test that held the
spellings equal (microcosm#1815, rule 2 of ``docs/shared-constants.md``).
"""

from __future__ import annotations

from types import MappingProxyType

__all__ = [
    "HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR",
    "PERSON_IS_SPI_INCOME_BAND_CARRIER",
    "SPI_INCOME_BAND_CAPPED_SEATING",
    "SPI_INCOME_BAND_DONOR_CLONE_INDEX",
    "SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN",
    "SPI_INCOME_BAND_FULL_SEATING",
    "SPI_INCOME_BAND_SEATINGS",
    "SPI_SUPPORT_COPY_CLONE_INDEX",
    "SPI_SUPPORT_COPY_ID_FIELD",
    "SUPPORT_CHANNEL_COPY_KINDS",
]

#: The copy-id field both stages mint their copies in.
SPI_SUPPORT_COPY_ID_FIELD = "spi_support_channel"
#: The ordinal an SPI copy takes in that field, and the one an income band
#: donor takes.
SPI_SUPPORT_COPY_CLONE_INDEX = 1
SPI_INCOME_BAND_DONOR_CLONE_INDEX = 2
#: The two copies the support channel makes, by their ordinal.
SUPPORT_CHANNEL_COPY_KINDS = MappingProxyType(
    {
        SPI_SUPPORT_COPY_CLONE_INDEX: "spi_support_copy",
        SPI_INCOME_BAND_DONOR_CLONE_INDEX: "income_band_donor",
    }
)
#: The band donor stage's columns: its donor flag and band on the household,
#: and its carrier flag on the person.
HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR = "household_is_spi_income_band_donor"
SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN = "spi_income_band_donor_lower_bound"
PERSON_IS_SPI_INCOME_BAND_CARRIER = "person_is_spi_income_band_carrier"
#: The two forms the band donor receipt records its seating scale in.
SPI_INCOME_BAND_FULL_SEATING = "full"
SPI_INCOME_BAND_CAPPED_SEATING = "capped"
#: Every form a seating scale takes: the stage records one of them and the
#: gate refuses a receipt that names another.
SPI_INCOME_BAND_SEATINGS = (
    SPI_INCOME_BAND_FULL_SEATING,
    SPI_INCOME_BAND_CAPPED_SEATING,
)
