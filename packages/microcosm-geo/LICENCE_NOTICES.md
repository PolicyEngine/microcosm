# Data Source Notices & Licences for `microcosm-geo`

The packaged geography spines in `microcosm.geo.data` are derived solely from
public-domain US federal data and UK Open Government Licence v3.0 statistical
geographies.

## United States (`us_block_spine_2020.npz`, `us_county_names.json`, `ct_planning_region_tracts.json`, `ct_town_fmr_areas.json`)

- **U.S. Census Bureau** — 2020 Census PL 94-171 Redistricting Data; the 2020
  Census Block Assignment Files (BAF) for state legislative districts
  (SLDU/SLDL), incorporated places and census designated places, and school
  districts (SDUNI/SDELM/SDSEC, as 7-digit NCES LEAIDs); the 119th
  Congressional District Block Equivalency File (NationalCD119.txt); and the
  2020 ZCTA5-to-tabulation-block and 2020 tract-to-PUMA relationship files.
  Works of the U.S. federal government are in the public domain under
  17 U.S.C. § 105.
- **Office of Management and Budget (OMB)** — Core Based Statistical Area (CBSA)
  delineations (public domain).
- **U.S. Census Bureau** — the Connecticut county-subdivision to 2022
  planning-region crosswalk, the 2020 Census Block Assignment File for
  Connecticut county subdivisions, and 2020 Census PL 94-171 Redistricting
  Data, which together give 880 of the 883 2020 Connecticut tracts their 2022
  planning region (`ct_planning_region_tracts.json`; public domain). The other
  three are coastal-water tracts with no county subdivision.
- **Derived from U.S. Census Bureau data** — 2022 planning-region plus
  county-subdivision codes for those 880 Connecticut tracts and their blocks
  (`ct_town_fmr_areas.json`; public domain).

## United Kingdom (`uk_oa_spine_2021.npz`)

- **Office for National Statistics (ONS) & Nomis**:
  - Contains National Statistics data © Crown copyright and database right 2021–2025.
  - Contains OS data © Crown copyright and database right 2021–2025.
  - Licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **National Records of Scotland (NRS)**:
  - Census 2022 Output Area lookups, Data Zone / Intermediate Zone hierarchy,
    Parliamentary Constituency (2024) and Electoral Ward (2022) lookups.
  - © Crown copyright 2022–2025, licensed under the Open Government Licence v3.0.
- **Northern Ireland Statistics and Research Agency (NISRA)**:
  - Census 2021 Data Zone (DZ2021) hierarchy, population, and Parliamentary
    Constituency (2024) lookups.
  - © Crown copyright 2021–2025, licensed under the Open Government Licence v3.0.
- **Broad Rental Market Areas (BRMA)**:
  - Valuation Office Agency (VOA, England), Rent Officers Wales (Wales),
    Scottish Government (Scotland), and Northern Ireland Housing Executive
    (NIHE, Northern Ireland) administrative area mappings (Open Government
    Licence v3.0).

**Exclusion of Royal Mail PAF / Postcode Directory:** `uk_oa_spine_2021.npz`
intentionally excludes ONS Postcode Directory / Royal Mail Postcode Address File
(PAF) and Land & Property Services (Northern Ireland) postcode data so that the
published `microcosm-geo` wheel remains 100% redistributable under OGL v3.0 and
public-domain terms.
