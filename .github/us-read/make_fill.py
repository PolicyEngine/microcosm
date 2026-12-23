"""The two fills, as amounts per person row. usage: make_fill.py <h5> <csv_hus.zip> <folder of draw inputs> <out.npz>

survey: a survey owner household with no amount takes one from a 2024 ACS owner in the same state, age-65+ and SNAP cell at a similar income rank.
both:   also, a tax-file owner household with no amount takes the amount its own survey record got. That is the rule in the design. Where the survey record
        has no weight, so it drew nothing, the tax-file household takes a draw of its own.
"""
import glob, sys, zipfile
import numpy as np, pandas as pd
import acs_draw
from common import index, reader
h5, hus, folder, out = sys.argv[1:]
z = zipfile.ZipFile(hus); names = sorted(n for n in z.namelist() if n.lower().endswith(".csv") and "hus" in n.lower()); assert len(names) == 2, names
parts = []
for n in names:
    top = pd.read_csv(z.open(n), nrows=0).columns; st = "STATE" if "STATE" in top else "ST"; assert "TAXAMT" in top, "no dollar amount of property tax"
    x = pd.read_csv(z.open(n), usecols=[st, "HINCP", "TAXAMT", "TEN", "FS", "R65", "NP", "WGTP"]).rename(columns={st: "STATE"}); parts.append(x[(x.NP > 0) & (x.WGTP > 0)])
p = pd.concat(parts, ignore_index=True); own = p[p.TEN.isin([1, 2])]
homes, total = own.WGTP.sum(), (own.TAXAMT.fillna(0) * own.WGTP).sum(); assert abs(homes / 86_635_506 - 1) < .01 and abs(total / 370_014_207_600 - 1) < .02, "the ACS owners don't match the published tables"
p[["TAXAMT", "HINCP"]] = p[["TAXAMT", "HINCP"]].fillna(0); p.to_parquet("pums.parquet")
hh, pp, ph, heads, block = index(reader(h5))
got = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{folder}/**/draw-*.parquet", recursive=True))], ignore_index=True).set_index("household_id"); assert len(got) == len(hh) and got.index.is_unique
got = got.loc[hh.household_id.values]; hh["old"], hh["snap"], hh["income"], hh["weight"] = got.old.values, got.snap.values, got.income.values, hh.household_weight.astype(float)
drawn = acs_draw.draw(hh, acs_draw.donors("pums.parquet"), 0)
arm = hh.household_support_clone_index.values > 0; assert (hh.household_support_channel.astype(str).eq("asec").values == ~arm).all(), "the two ways to name the halves disagree"
own, none = hh.owner.values, hh.tax.values == 0
twin = hh[~arm & own & (hh.weight.values > 0)]; assert twin.household_source_id.is_unique
at = pd.Series(twin.index.values, index=twin.household_source_id.values).reindex(hh.household_source_id.values).values; has = np.isfinite(at)
carried = drawn.copy(); carried[arm & has] = drawn[at[arm & has].astype(int)]
stored = pp.real_estate_taxes.values.astype(float); survey, both = stored.copy(), stored.copy()
a, b = ~arm & own & none, arm & own & none
survey[heads[a]] = both[heads[a]] = drawn[a]; both[heads[b]] = carried[b]
assert (survey >= stored).all() and (both >= survey).all() and np.isfinite(both).all()
np.savez_compressed(out, survey=survey, both=both, tax_file_without_twin=np.flatnonzero(b & ~has), person_id=pp.person_id.values)
print("fills written: pass")
