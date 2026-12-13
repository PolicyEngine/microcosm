# Load an uncertified US annual candidate

Use the opt-in loader for experiments with a trusted local directory from the
annual static-aging builder. The builder writes `annual_manifest.json` after
completing the candidate. Certification requires separate acceptance and release
checks that bind the annual files to the tested runtime. [Annual builder and release guide](us-annual-static-aging.md)

```python
from microcosm.build.us_annual_candidate import load_uncertified_us_annual_candidate

candidate = load_uncertified_us_annual_candidate(
    "/path/to/annual-candidate",
    years=(2024, 2027),
)
dataset = candidate.dataset  # Native policyengine_us.data.USMultiYearDataset
assert candidate.years == (2024, 2027)
```

Choose distinct years listed in the manifest. The dataset holds exactly those
years, with any gaps left in place. The loader checks the selected files'
digests, periods, ids and row alignment, and carries their existing inputs and
weights without another round of projection. It checks every year's manifest
entry, but it does not open the files for the years you leave out, so those
files may be missing. Keep the files stable during loading.

Select every year your analysis reads, including years that policy lookbacks
need. The engine does not stop when a year is missing:

- If an earlier year is selected, the engine may carry that year's input
  forward, uprated if the variable has an uprating series. With
  `years=(2024, 2027)`, the 2025 weights are the 2024 weights times population
  growth. The builder's 2025 file is never read.
- If no earlier year is selected, there is nothing to carry forward. An input
  that the engine cannot work out with a formula takes its default value. With
  `years=(2027,)`, every household's 2026 weight is 1.

For a local-area candidate, supply `base_h5="/path/to/base.h5"` if you select the
base year. The loader checks that caller-supplied file against the base digest
in the manifest. Projected local-area years can be loaded on their own.

Keep the ordinary default dataset as a comparison under the same analysis
settings and installed engine. This gives you a reference for how the
candidate's projected inputs and weights affect results. In later analysis,
identify the data as an uncertified candidate and record
`candidate.manifest_sha256` and each `candidate.artifacts[year].sha256`.
Report `candidate.builder_engine_version` and
`candidate.installed_engine_version` separately. The first is the
PolicyEngine-US version that the annual builder ran with, and the second is the
one that runs your analysis. Neither says which version produced the base file,
which the builder copies or leaves in place. `candidate.parent_release` is the
base build's ID, as the manifest records it. `candidate.builder_version`
records the Microcosm build package version.

When working directly with a single trusted raw H5, use `us_dataset_through`
with the file's own year as the end year. Passing the raw single-year dataset
to `Microsimulation` can project its inputs again into later years.

```python
from policyengine_us.data import USSingleYearDataset

from microcosm.frame.adapters.policyengine_us import us_dataset_through

raw = USSingleYearDataset(file_path="/path/to/microcosm_us_2027.h5")
dataset = us_dataset_through(raw, end_year=2027)
```
