"""The restamp register as it was reviewed against Chronicle c5e5bf8.

The US feed re-pin to Chronicle 13294b93 (microcosm#1760) emptied
``US_RESTAMPED_SOURCE_PACKAGES``: every package there stamps its own tax year
(PolicyEngine/chronicle#117). The restamp machinery stays for the next
package that does not, so its tests install these five entries, the last
ones reviewed, as the register in force.
"""

from __future__ import annotations

from types import MappingProxyType

from microcosm.build.us_runtime.source_vintage import RestampedSourcePackage

REVIEWED_AT_C5E5BF8 = MappingProxyType(
    {
        "soi-w2-statistics-2020": RestampedSourcePackage(
            package_id="soi-w2-statistics-2020",
            data_year=2020,
            stamped_periods=frozenset([2023]),
            source_file="20in04w2all.xlsx",
            source_sha256="1178d77618cc1d2f873506909eeec660f36e3599854f31337f9dcaec6cfc442f",
            reason="IRS SOI Form W-2 statistics Table 4.B, titled 'Tax Year 2020'. The ty2023 tips return_count, taxpayer_count and amount share their source cells, bytes and values with the ty2020 twins; the ty2023 401(k) and designated Roth 401(k) amounts are cells D22 and D41 of the same table. As of 2026-09-25 TY2020 is the newest W-2 table on irs.gov.",
        ),
        "soi-congressional-district-2022": RestampedSourcePackage(
            package_id="soi-congressional-district-2022",
            data_year=2022,
            stamped_periods=frozenset([2023]),
            source_file="22incd.csv",
            source_sha256="137522878af78d624cfddc0e17cd36ae76a21b7bed166c7bb96ad3243a18a668",
            reason="IRS SOI congressional district data for tax year 2022 (the newest CD release as of 2026-09-25). The single-district states match the TY2022 county file (for example WY N1 280,740), and the US taxable interest is 92.7% of TY2022 Table 1.4 against 39.4% of TY2023 (PolicyEngine/chronicle#117).",
        ),
        "soi-state-2022": RestampedSourcePackage(
            package_id="soi-state-2022",
            data_year=2022,
            stamped_periods=frozenset([2023]),
            source_file="22in54us.xlsx",
            source_sha256="5e58050449c07c2e941f280c60d597784047f02ee1fa93dc1aed64fc1ea493f6",
            reason="IRS SOI Historic Table 2 US totals, titled 'Tax Year 2022'.",
        ),
        "soi-ira-roth-contributions-2022": RestampedSourcePackage(
            package_id="soi-ira-roth-contributions-2022",
            data_year=2022,
            stamped_periods=frozenset([2023]),
            source_file="22in06ira.xlsx",
            source_sha256="c1fb0894cb09d2486be4510b7e6ce0b8597787725b928ab8813f577d9fb13183",
            reason="IRS SOI IRA Table 6 (Roth contributions), titled 'Tax Year 2022'.",
        ),
        "soi-ira-traditional-contributions-2022": RestampedSourcePackage(
            package_id="soi-ira-traditional-contributions-2022",
            data_year=2022,
            stamped_periods=frozenset([2023]),
            source_file="22in05ira.xlsx",
            source_sha256="31ce9dd2fe631b336170af339bd7e9de86901cd20dbfd4cb8fb1c9a1d55cd90f",
            reason="IRS SOI IRA Table 5 (traditional contributions), titled 'Tax Year 2022'.",
        ),
    }
)
