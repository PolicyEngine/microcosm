The US national fiscal refresh can fit three counts of children under 18
in SPM units with at least four children under 18. Pass
`--large-family-targets` to use the March 2024–2026 CPS ASEC averages.
The bands use all members’ wages and include both $30,000 and $75,000
in the middle band. The default fit is unchanged. Both modes report the
final share of children in these families and counts by wage band.

To reproduce the counts, run `tools/count_us_large_family_children.py`
with one `--archive` per local Census ZIP and `--out counts.json`.
Use the original archive names. The tool verifies the archive and person
file hashes and rounds each year's weighted count before averaging.
