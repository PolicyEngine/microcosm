# December TANF and child credit test

The kit computes eight paths: four arms (O, T, C, J), each from December's starting weights and from the same weights with 5% noise. Only `judge.py` interprets them, with the limits of `RULE.md`. No release file or registry changes. A GPT job built it on 30 December 2026; the hub changed the draw, the solver's steps, the judge and the gate afterwards (see the git log).

## Running on the test branch

Put this directory's contents in `.github/us-read/` of a Microcosm test copy and the workflow in `.github/workflows/us-read.yml`. The push trigger matches only `us-read-*`.

- `make_yml.py gate` prints a workflow with only the three first checks. Run it first.
- `make_yml.py 1500` writes the full workflow. `make_yml.py 3000 RUN_ID` prints the repeat: the eight fits alone, on the inputs that run RUN_ID prepared. It counts only if `judge.py` answered "rerun".

The jobs need the public December H5 and diagnostics, the `surface` artifact of run 52053833166 (kept until 26 January 2027) and PolicyEngine/chronicle at `00151520f356529d93725ccda1167d9fa2cb6454`. They import Microcosm at `15dab735d3` for the engine rows and at `1671db23e9` for the fits, and check both lockfiles, both release tools and the installed model.

Inputs that one job hands to the next are ordinary artifacts, kept for two days, the assembled inputs of the fits for three weeks. Every fit, every log and the draw's table go only into sealed envelopes, kept for 30 days. Only the public certificate is here. Never put the private key or an opened result on the branch.

Decrypt each of the eight `sealed-solve-*` artifacts into its own folder on the hub:

```bash
mkdir -p "$destination" && openssl cms -decrypt -binary -inform DER -in "$envelope" -recip public.pem -inkey "$key" | tar -xf - -C "$destination"
```

After the rule is final, run `python -B judge.py "$opened_root" --json "$report_file"` with the same kit. A repeat goes behind the first eight runs, never alone: `--repeat "$opened_repeat"`. It checks file and script hashes, inputs, arms, steps, weights and finite values, then prints the result.

## The programs

1. `common.py` pins both tools, the file, the official figures and the saved steps. `blocks.py` cuts a share of the file and reads the raw survey answers beside it: cash assistance (asked from age 15), wages plus self-employment income per member, and the build's own key. `payable.py` measures yearly TANF and the paid months, 48 state programs by month and three by year.
2. `gate.py` comes first. December's whole matrix must give its published estimates. One block with donor homes and one with ACS homes go through every engine step with December's flags, and their rows must equal that matrix. The ACS block then gets a draw and goes through once more. `fit()` must equal the release tool's `calibrate_surface` on made-up numbers, in the same sparse arithmetic as the real fits.
3. `draw.py` makes one draw per state, the same as `acs_local_tanf_take_up.py` in the build. `against_build.py` proves that on made-up families.
4. `remake.py` computes every engine row again with the new flags and poverty with both. `districts.py` recovers the unfitted district targets from the pinned feed. `targets.py` applies the four growth factors and the TANF rows' weights. `assemble.py` puts both matrices together and compares the first and last block with December.
5. `solve.py` follows the release tool's batches of 400 steps and saves each batch end and the three steps at which the pick must agree. `results.py` binds and checks the outputs. `judge.py` holds the decision.
6. `run.sh` holds each job under 13.5 GB and seals its output.

## Choices that the rule leaves open

- A year's payment from California's, Colorado's or North Carolina's program counts for 12 months.
- "No" means that somebody in the unit was 15 or older and all of that age have a recorded `PAP` of zero. The file doesn't tell whether each of them answered this or the Census Bureau filled it in. "Reached" means at least the official number.
- The federal tax row is income tax liability. The feed has no district total for EITC dollars, so the four amounts by number of children are added up. B3 leaves out states with one district.
- Child groups: an ACS home is married if the householder has a spouse there, a donor home if its head has a spouse line. Poverty uses the county thresholds; deep poverty is half of them.
- A cap of five times the starting weight is checked with a tolerance of one in a billion.
