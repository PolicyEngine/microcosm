The UK release checks include a Universal Credit coverage check (microcosm#1876). `uk_universal_credit_coverage` is a release-blocking terminal entry in `uk/gates.json`. It refuses a build when either of these is more than 10% from the figure the build calibrates to:

- Great Britain benefit units on Universal Credit (`dwp.uc.households`, DWP Stat-Xplore households);
- Universal Credit spend (`obr.universal_credit`, the OBR's spend).

The check reads the calibration's own relative errors for the two targets' rows at the build's calibration period, the figures `uk_target_fit` reads. A target with no calibration row fails the check, and no reviewed exclusion can excuse a row: changing the tolerance needs a reviewed edit to the entry. It runs in the national calibration step (`UK_CALIBRATION_GATE_SCOPE`, now eight entries) and in the local-area build, whose failed national checks stop the export. It replaces the fixed-figure Universal Credit check that .py runs (`uk_uc_floor`).

The check is the `named_target_fit` function (`uk_named_target_fit_gate`), added to the allowed check functions with its UK binding. The release contract's copy of the entries, its calibration-step scope and the moved digests change with it: the full check set's policy, manifest and fingerprint, and the calibration step's manifest and policy. Builds made before this change cannot be certified with the new code, because their calibration-step reports lack the new check.
