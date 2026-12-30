# US tax items in a finished file

Run from the checkout with the US extra installed. Choose a private output
path. The JSON includes individual gift amounts and weights even though it
omits record identifiers. Keep it out of commits and public reports.

```sh
uv run --no-sync python tools/report_us_tax_items.py \
  --h5 "$H5" --ledger-facts "$FACTS" --out "$PRIVATE_DIR/items.json" \
  --maximum-microsim-batch-size 5000
```

Supply a finished Microcosm H5 with its year and filing inputs, and a
Chronicle consumer facts JSONL or artifact directory. A batch size of zero
runs the whole file at once. The tool reads the original household weights
and assigns each filing tax unit its household's weight. Two returns in one
household contribute separately. The filing flag is
`files_return_for_aca_ptc`.

## Reading the table

Each difference is 100 times the model minus the IRS value, divided by the
IRS value. A difference of exactly 10% in either direction holds. Dollars
and returns receive separate verdicts. A zero IRS denominator gives no
percentage. The national totals for itemized gifts, deductible capital losses
and self-employed health premiums are judged. For gifts, both comparisons
in an AGI band depend on that band's share of IRS dollars. All classes below
$100,000 enter one band before the 2% test. Brackets include the lower
edge and exclude the upper edge.

The tool reads a single latest national vintage per table. It uses the
release's projection factors for dollars, leaving counts and the fixed-limit
capital loss deduction at source. The fact list contains the contributing
IRS source record names. A missing optional measure appears as `no fact`.
Missing required measures, duplicate rows, inconsistent periods and invalid
partitions stop the report. Exit status 2 means the run failed. Status 0
means the report was written, including when comparisons miss.

For each return let c be its weight times its amount. Records counts nonzero
contributions. The effective number is (sum c)² / sum(c²). One large
contribution can pull it close to one even with many returns. The ten
largest contributions are ranked across all batches, with file order
breaking ties. In the $10 million and higher AGI band, cash and non-cash
shares each use that component's weighted total among filing itemizers.
These are gifts before deduction limits, so their sum can differ from
the deduction. The screen shows only their combined top-ten shares.
