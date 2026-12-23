"""core_all.py for the 14 formulas its Connecticut county stopped: the same three arms, without Connecticut (its planning region isn't in the 2024 county table) and South Dakota (46001 isn't a county). Usage: core_spm.py core_all.py OUT.json"""
import sys
source = open(sys.argv[1]).read()
wanted = ("deep_poverty_gap deep_poverty_line in_deep_poverty in_poverty person_in_poverty poverty_gap poverty_line spm_unit_geographic_adjustment spm_unit_is_in_deep_spm_poverty spm_unit_is_in_spm_poverty "
          "spm_unit_reference_spm_threshold spm_unit_spm_threshold spm_unit_spm_threshold_housing_portion spm_unit_unadjusted_spm_threshold").split()
for old, new in (("STATES = [1, 2, 4, 5, 6, 8, 9, 10,", "STATES = [1, 2, 4, 5, 6, 8, 10,"), ("44, 45, 46, 47,", "44, 45, 47,"), ("for name in sorted(SYSTEM.variables):\n    v =", f"for name in {wanted!r}:\n    v =")):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
sys.argv = ["core_all.py", sys.argv[2]]
exec(compile(source, "core_spm", "exec"))
