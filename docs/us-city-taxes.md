# City taxes and Denver relief

Compare a finished US population with the same households given resident
inputs. The report reads the HDF5 file without changing it. No build runs it.

```sh
uv run --no-sync python tools/report_us_city_taxes.py population.h5 \
  --year 2024 --batch 2000 --json-out cities.json --markdown-out cities.md
```

| Input | Rule |
| --- | --- |
| `in_denver` | Household in county 08031 |
| `in_wilmington` | Household in state 10, place 77580 |
| `in_yonkers` | Household in state 36, place 84000 |
| `pa_philadelphia_wage_tax_resident` | Person in county 42101 |
| `pa_philadelphia_wage_tax_taxable_wages` | Resident’s positive `employment_income_before_lsr`, zero otherwise |

A missing column, state, county or place withholds every input that needs it
across the file. An empty place code means that the home's block lies in no place,
so it counts as an answer when the home has a block. Place codes require
block geography in these files.
Conflicting inputs, a block outside its county or missing Philadelphia
resident wages stop the comparison.

City figures cover **residents only**. Positive wages describe workers.
Wilmington also taxes self-employment, Yonkers uses state tax liability,
and Denver pays property tax relief. We cannot locate nonresident workers
or assign their city earnings, Philadelphia’s reduced rate or Denver’s
occupational tax. Check local tax before refundable credits for Yonkers.

The report weights people by household, rounds counts to thousands and
dollars to millions, and suppresses groups under ten records. Missing-home
counts are unweighted. Changed benefits appear by state even when rounding
hides the difference.
