"""Evaluate the UK firm tax parity inputs with policyengine-uk (pe-uk session only).

Run by the policyengine-uk session, in its own environment, never in
microcosm's venv. It imports policyengine-uk and nothing from microcosm:

    python -I tools/evaluate_uk_firm_tax_parity_fixture.py \
        --inputs <microcosm>/packages/microcosm-build/tests/fixtures/uk/firm_tax_parity_2024/parity_inputs.csv \
        --policyengine-uk-root /Users/vahid/firm-engine-plan/policyengine-uk \
        --expected-commit 14babd3d8 \
        --out-dir <new empty directory>

Before computing anything it refuses unless:

- ``--policyengine-uk-root`` is a git checkout with no uncommitted change, at
  a commit starting with ``--expected-commit``;
- every ``.py`` and ``.yaml`` file of the imported ``policyengine_uk`` package
  equals the checkout's file of the same path, and the two trees hold the
  same set of such files (``__pycache__`` ignored);
- ``--inputs`` has the sha256 given by ``--expected-inputs-sha256`` (if set).

After computing, it refuses (writing nothing) unless every input reads back
equal to the file in its variable's stored dtype, and every output is in its
variable's stored dtype (float32 for floats). An enum input is decoded by its
variable's own ``possible_values`` whatever form ``calculate`` returns (an
``EnumArray``, or integer codes as policyengine-core 3.34.9's cache can give);
the form is recorded.

It writes into ``--out-dir`` (which must be empty or absent):

- ``parity_outputs.csv``: ``row_id`` and each output variable at period 2024,
  floats as the shortest repr of the float32 policyengine-uk stores,
  booleans as True/False;
- ``parity_parameters.json``: the 2024 value of every parameter the doubles
  copy, read with the same call the formulas make;
- ``provenance.json``: the commit, versions, where policyengine-core is
  installed from and the sha256 of its ``simulations/simulation.py`` (a version
  string does not identify a fork), the enum read-back forms, input and output
  sha256s and the command line.

Tier 2 step T2 pre-registration, section 5, layer 2, hand-off H1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PERIOD = 2024

INT_COLUMNS = {"firm_employees", "firm_employees_below_secondary_threshold"}
BOOL_COLUMNS = {
    "firm_claims_employment_allowance",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_single_director_company",
    "firm_in_england",
    "firm_is_rhl_property",
    "firm_is_sme",
    "firm_is_bank",
    "firm_vat_voluntarily_registered",
    "firm_applies_partial_exemption_de_minimis",
}
ENUM_COLUMNS = {"firm_legal_form", "firm_region"}
META = ["row_id", "family", "role", "edge", "note"]

OUTPUTS = [
    # VAT
    "firm_vat_taxable_turnover",
    "firm_vat_registered",
    "firm_output_vat",
    "firm_partial_exemption_recovery_share",
    "firm_recoverable_input_vat",
    "firm_vat_liability_if_registered",
    "firm_vat",
    # NIC, EA, levy
    "firm_class_1_earnings_above_secondary_threshold",
    "firm_employer_ni_before_allowance",
    "employment_allowance_eligible",
    "employment_allowance",
    "firm_employer_ni",
    "apprenticeship_levy",
    # Business rates
    "firm_rates_in_england",
    "firm_business_rates_multiplier",
    "firm_gross_business_rates",
    "firm_small_business_rate_relief",
    "firm_charitable_rate_relief",
    "firm_retail_hospitality_leisure_rate_relief",
    "firm_business_rates_reliefs",
    "firm_business_rates",
    # Corporation tax and bank surcharge
    "firm_liable_to_corporation_tax",
    "firm_rd_expenditure_credit",
    "firm_taxable_profit",
    "firm_marginal_relief",
    "corporation_tax_before_credits",
    "corporation_tax",
    "firm_rdec_excess_payable",
    "bank_surcharge",
    # Intermediates, so a mismatch can be located without a second run
    "firm_paybill_after_minimum_wage",
    "firm_prior_year_secondary_class_1_liabilities",
    "firm_claims_rd_sme_relief",
    "firm_augmented_profits",
]

# name -> function of the parameter node at 2024 (the formulas' own paths).
PARAMETERS = {
    "vat.registration.threshold": lambda p: p.gov.hmrc.vat.registration.threshold,
    "vat.standard_rate": lambda p: p.gov.hmrc.vat.standard_rate,
    "vat.reduced_rate": lambda p: p.gov.hmrc.vat.reduced_rate,
    "vat.partial_exemption.rounding_threshold": lambda p: (
        p.gov.hmrc.vat.partial_exemption.rounding_threshold
    ),
    "vat.partial_exemption.de_minimis.monthly_limit": lambda p: (
        p.gov.hmrc.vat.partial_exemption.de_minimis.monthly_limit
    ),
    "vat.partial_exemption.de_minimis.input_tax_share": lambda p: (
        p.gov.hmrc.vat.partial_exemption.de_minimis.input_tax_share
    ),
    "vat.partial_exemption.de_minimis.simplified.in_effect": lambda p: (
        p.gov.hmrc.vat.partial_exemption.de_minimis.simplified.in_effect
    ),
    "vat.partial_exemption.de_minimis.simplified.monthly_limit": lambda p: (
        p.gov.hmrc.vat.partial_exemption.de_minimis.simplified.monthly_limit
    ),
    "vat.partial_exemption.de_minimis.simplified.exempt_supplies_share": lambda p: (
        p.gov.hmrc.vat.partial_exemption.de_minimis.simplified.exempt_supplies_share
    ),
    "national_insurance.class_1.employer_scale.components[1].threshold": lambda p: (
        p.gov.hmrc.national_insurance.class_1.employer_scale.components[1].threshold
    ),
    "national_insurance.class_1.employer_scale.components[1].rate": lambda p: (
        p.gov.hmrc.national_insurance.class_1.employer_scale.components[1].rate
    ),
    "national_insurance.employment_allowance.amount": lambda p: (
        p.gov.hmrc.national_insurance.employment_allowance.amount
    ),
    "national_insurance.employment_allowance.prior_year_liabilities_limit": lambda p: (
        p.gov.hmrc.national_insurance.employment_allowance.prior_year_liabilities_limit
    ),
    "national_insurance.employment_allowance.excludes_single_director_companies": lambda p: (
        p.gov.hmrc.national_insurance.employment_allowance.excludes_single_director_companies
    ),
    "apprenticeship_levy.rate": lambda p: p.gov.hmrc.apprenticeship_levy.rate,
    "apprenticeship_levy.allowance": lambda p: p.gov.hmrc.apprenticeship_levy.allowance,
    "business_rates.multipliers.small_business": lambda p: (
        p.gov.hmrc.business_rates.multipliers.small_business
    ),
    "business_rates.multipliers.standard": lambda p: (
        p.gov.hmrc.business_rates.multipliers.standard
    ),
    "business_rates.multipliers.high_value": lambda p: (
        p.gov.hmrc.business_rates.multipliers.high_value
    ),
    "business_rates.multipliers.small_business_rhl": lambda p: (
        p.gov.hmrc.business_rates.multipliers.small_business_rhl
    ),
    "business_rates.multipliers.standard_rhl": lambda p: (
        p.gov.hmrc.business_rates.multipliers.standard_rhl
    ),
    "business_rates.multipliers.small_business_threshold": lambda p: (
        p.gov.hmrc.business_rates.multipliers.small_business_threshold
    ),
    "business_rates.multipliers.high_value_threshold": lambda p: (
        p.gov.hmrc.business_rates.multipliers.high_value_threshold
    ),
    "business_rates.multipliers.small_business_applies_to_empty_and_charities": lambda p: (
        p.gov.hmrc.business_rates.multipliers.small_business_applies_to_empty_and_charities
    ),
    "business_rates.reliefs.small_business.full_relief_threshold": lambda p: (
        p.gov.hmrc.business_rates.reliefs.small_business.full_relief_threshold
    ),
    "business_rates.reliefs.small_business.taper_end_threshold": lambda p: (
        p.gov.hmrc.business_rates.reliefs.small_business.taper_end_threshold
    ),
    "business_rates.reliefs.small_business.rhl_full_relief_threshold": lambda p: (
        p.gov.hmrc.business_rates.reliefs.small_business.rhl_full_relief_threshold
    ),
    "business_rates.reliefs.small_business.rhl_taper_end_threshold": lambda p: (
        p.gov.hmrc.business_rates.reliefs.small_business.rhl_taper_end_threshold
    ),
    "business_rates.reliefs.charity.rate": lambda p: (
        p.gov.hmrc.business_rates.reliefs.charity.rate
    ),
    "business_rates.reliefs.retail_hospitality_leisure.rate": lambda p: (
        p.gov.hmrc.business_rates.reliefs.retail_hospitality_leisure.rate
    ),
    "business_rates.reliefs.retail_hospitality_leisure.cap": lambda p: (
        p.gov.hmrc.business_rates.reliefs.retail_hospitality_leisure.cap
    ),
    "corporation_tax.main_rate": lambda p: p.gov.hmrc.corporation_tax.main_rate,
    "corporation_tax.small_profits_rate": lambda p: (
        p.gov.hmrc.corporation_tax.small_profits_rate
    ),
    "corporation_tax.small_profits_rate_applies": lambda p: (
        p.gov.hmrc.corporation_tax.small_profits_rate_applies
    ),
    "corporation_tax.marginal_relief.lower_limit": lambda p: (
        p.gov.hmrc.corporation_tax.marginal_relief.lower_limit
    ),
    "corporation_tax.marginal_relief.upper_limit": lambda p: (
        p.gov.hmrc.corporation_tax.marginal_relief.upper_limit
    ),
    "corporation_tax.marginal_relief.fraction": lambda p: (
        p.gov.hmrc.corporation_tax.marginal_relief.fraction
    ),
    "corporation_tax.rd_relief.expenditure_credit.rate": lambda p: (
        p.gov.hmrc.corporation_tax.rd_relief.expenditure_credit.rate
    ),
    "corporation_tax.rd_relief.merged_scheme_in_effect": lambda p: (
        p.gov.hmrc.corporation_tax.rd_relief.merged_scheme_in_effect
    ),
    "bank_surcharge.rate": lambda p: p.gov.hmrc.bank_surcharge.rate,
    "bank_surcharge.allowance": lambda p: p.gov.hmrc.bank_surcharge.allowance,
}

# name -> function of the parameter node at the previous year (2023), read as
# firm_prior_year_secondary_class_1_liabilities reads it: parameters(period.last_year)
# (step N0, pe-uk 14babd3d8).
PREVIOUS_YEAR_PARAMETERS = {
    "previous_year.national_insurance.class_1.employer_scale.components[1].threshold": lambda p: (
        p.gov.hmrc.national_insurance.class_1.employer_scale.components[1].threshold
    ),
    "previous_year.national_insurance.class_1.employer_scale.components[1].rate": lambda p: (
        p.gov.hmrc.national_insurance.class_1.employer_scale.components[1].rate
    ),
}


class RefusalError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.suffix not in {".py", ".yaml"}:
            continue
        out[path.relative_to(root).as_posix()] = _sha256(path)
    return out


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _verify_checkout(root: Path, expected_commit: str, package_dir: Path) -> dict:
    commit = _git(root, "rev-parse", "HEAD")
    if not commit.startswith(expected_commit):
        raise RefusalError(f"checkout is at {commit}, expected {expected_commit}")
    dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise RefusalError(f"checkout has uncommitted changes:\n{dirty}")
    checkout_tree = _tree(root / "policyengine_uk")
    package_tree = _tree(package_dir)
    if checkout_tree != package_tree:
        only_checkout = sorted(set(checkout_tree) - set(package_tree))
        only_package = sorted(set(package_tree) - set(checkout_tree))
        differ = sorted(
            k
            for k in set(checkout_tree) & set(package_tree)
            if checkout_tree[k] != package_tree[k]
        )
        raise RefusalError(
            "imported policyengine_uk differs from the checkout: "
            f"{len(only_checkout)} only in checkout {only_checkout[:5]}, "
            f"{len(only_package)} only in package {only_package[:5]}, "
            f"{len(differ)} differ {differ[:5]}"
        )
    return {
        "commit": commit,
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "files_compared": len(checkout_tree),
    }


def _read_inputs(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    if columns[: len(META)] != META:
        raise RefusalError(f"unexpected leading columns {columns[: len(META)]}")
    ids = [r["row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RefusalError("duplicate row_id")
    return columns[len(META) :], rows


def _value(column: str, text: str):
    if column in BOOL_COLUMNS:
        if text not in {"True", "False"}:
            raise RefusalError(f"{column}: bad boolean {text!r}")
        return text == "True"
    if column in INT_COLUMNS:
        return int(text)
    if column in ENUM_COLUMNS:
        return text
    return float(text)


def _enum_names(raw, variable) -> tuple[list[str], str]:
    """Member names of an enum input, and the form ``calculate`` returned."""
    import numpy as np
    from policyengine_core.enums import Enum, EnumArray

    if isinstance(raw, EnumArray):
        return [str(v) for v in raw.decode_to_str()], "EnumArray"
    arr = np.asarray(raw)
    kind = arr.dtype.kind
    if kind in "iu":
        decoded = EnumArray(arr, variable.possible_values).decode_to_str()
        return [str(v) for v in decoded], f"integer codes ({arr.dtype})"
    if kind in "US":
        return [str(v) for v in arr], f"strings ({arr.dtype})"
    if kind == "O":
        names = []
        for v in arr:
            if isinstance(v, Enum):
                names.append(v.name)
            elif isinstance(v, str):
                names.append(v)
            else:
                raise RefusalError(
                    f"enum {variable.name}: object value of type {type(v).__name__}"
                )
        return names, "objects"
    raise RefusalError(f"enum {variable.name}: unexpected dtype {arr.dtype}")


def _core_install(module) -> dict:
    """Where policyengine-core comes from: path, dist metadata, a file hash."""
    from importlib import metadata

    package = Path(module.__file__).resolve().parent
    record = {
        "package_dir": str(package),
        "simulation_py_sha256": _sha256(package / "simulations" / "simulation.py"),
    }
    try:
        dist = metadata.distribution("policyengine-core")
        record["dist_version"] = dist.version
        direct = dist.read_text("direct_url.json")
        record["direct_url"] = json.loads(direct) if direct else None
    except metadata.PackageNotFoundError:
        record["dist_version"] = None
    return record


def _format(value) -> str:
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (np.floating, float)):
        return repr(float(np.float32(value)))
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--policyengine-uk-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-inputs-sha256")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise RefusalError(f"{args.out_dir} is not empty")
    inputs_sha = _sha256(args.inputs)
    if args.expected_inputs_sha256 and inputs_sha != args.expected_inputs_sha256:
        raise RefusalError(
            f"inputs sha256 {inputs_sha} != expected {args.expected_inputs_sha256}"
        )

    import numpy as np
    import policyengine_core
    import policyengine_uk
    from policyengine_core.periods import period as make_period
    from policyengine_uk import Simulation

    package_dir = Path(policyengine_uk.__file__).resolve().parent
    checkout = _verify_checkout(
        args.policyengine_uk_root.resolve(), args.expected_commit, package_dir
    )

    input_columns, rows = _read_inputs(args.inputs)
    firms = {
        row["row_id"]: {c: {PERIOD: _value(c, row[c])} for c in input_columns}
        for row in rows
    }
    started = time.time()
    simulation = Simulation(situation={"firms": firms})
    population = simulation.populations["firm"]
    if population.count != len(rows):
        raise RefusalError(
            f"simulation has {population.count} firms, inputs have {len(rows)}"
        )
    ids = list(population.ids)
    if [str(i) for i in ids] != [r["row_id"] for r in rows]:
        raise RefusalError("simulation firm order differs from the input order")
    # Read every input back and compare it with the file, so a row order
    # change or an input silently left at its default refuses.
    readback = {}
    enum_forms = {}
    system = simulation.tax_benefit_system
    for column in input_columns:
        variable = system.get_variable(column)
        raw = simulation.calculate(column, PERIOD)  # once per column
        got = np.asarray(raw)
        if column in ENUM_COLUMNS:
            got_names, enum_forms[column] = _enum_names(raw, variable)
            want = [row[column] for row in rows]
        elif column in BOOL_COLUMNS:
            got_names = [bool(v) for v in got]
            want = [_value(column, row[column]) for row in rows]
        else:
            got_names = [float(v) for v in got]
            want = [float(np.float32(_value(column, row[column]))) for row in rows]
        bad = [
            rows[i]["row_id"]
            for i, (g, w) in enumerate(zip(got_names, want, strict=True))
            if g != w
        ]
        if bad:
            raise RefusalError(
                f"input {column} reads back differently on rows {bad[:5]}"
            )
        if column not in ENUM_COLUMNS and got.dtype != np.dtype(variable.dtype):
            raise RefusalError(
                f"input {column} reads back as {got.dtype}, stored dtype is "
                f"{np.dtype(variable.dtype)}"
            )
        readback[column] = str(got.dtype)

    results = {}
    for name in OUTPUTS:
        values = np.asarray(simulation.calculate(name, PERIOD))
        stored = np.dtype(system.get_variable(name).dtype)
        if values.dtype != stored or (
            values.dtype.kind == "f" and values.dtype != np.float32
        ):
            raise RefusalError(
                f"output {name} is {values.dtype}; stored dtype is {stored}, "
                "and floats must be float32"
            )
        results[name] = values
    dtypes = {name: str(values.dtype) for name, values in results.items()}

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["row_id", *OUTPUTS])
    for i, row in enumerate(rows):
        writer.writerow(
            [row["row_id"], *(_format(results[name][i]) for name in OUTPUTS)]
        )
    outputs_bytes = buf.getvalue().encode()

    # The same call a formula makes: parameters(period) with the Period object.
    p = simulation.tax_benefit_system.parameters(make_period(PERIOD))
    parameters = {}

    # Each value with the Python (or numpy) type the formulas receive: a
    # Python scalar keeps float32 arithmetic float32, a numpy float64 does not.
    def _entry(value):
        if isinstance(value, (bool, np.bool_)):
            plain = bool(value)
        elif isinstance(value, (int, np.integer)):
            plain = int(value)
        else:
            plain = float(value)
        return {
            "value": plain,
            "type": type(value).__module__ + "." + type(value).__name__,
        }

    for name, getter in PARAMETERS.items():
        parameters[name] = _entry(getter(p))
    previous = simulation.tax_benefit_system.parameters(make_period(PERIOD).last_year)
    for name, getter in PREVIOUS_YEAR_PARAMETERS.items():
        parameters[name] = _entry(getter(previous))
    try:
        from policyengine_uk.model_api import MONTHS_IN_YEAR, WEEKS_IN_YEAR

        parameters["constants.WEEKS_IN_YEAR"] = _entry(WEEKS_IN_YEAR)
        parameters["constants.MONTHS_IN_YEAR"] = _entry(MONTHS_IN_YEAR)
    except ImportError:
        parameters["constants.unavailable"] = {"value": True, "type": "n/a"}
    parameters_bytes = (
        json.dumps(parameters, indent=2, sort_keys=True) + "\n"
    ).encode()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "parity_outputs.csv").write_bytes(outputs_bytes)
    (args.out_dir / "parity_parameters.json").write_bytes(parameters_bytes)
    provenance = {
        "purpose": "UK firm tax parity fixture, tier 2 step T2 layer 2 (hand-off H1)",
        "period": PERIOD,
        "policyengine_uk": {
            **checkout,
            "root": str(args.policyengine_uk_root),
            "package_dir": str(package_dir),
            "version": getattr(policyengine_uk, "__version__", None),
        },
        "policyengine_core_version": getattr(policyengine_core, "__version__", None),
        "policyengine_core_install": _core_install(policyengine_core),
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "inputs": {"file": args.inputs.name, "sha256": inputs_sha, "rows": len(rows)},
        "parity_outputs.csv": {
            "sha256": hashlib.sha256(outputs_bytes).hexdigest(),
            "variables": OUTPUTS,
            "dtypes": dtypes,
            "input_readback_dtypes": readback,
            "enum_readback_forms": enum_forms,
        },
        "parity_parameters.json": {
            "sha256": hashlib.sha256(parameters_bytes).hexdigest()
        },
        "seconds": round(time.time() - started, 2),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": [sys.executable, *sys.argv],
    }
    (args.out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(
        f"wrote {args.out_dir}: {len(rows)} rows, {len(OUTPUTS)} outputs, {len(parameters)} parameters"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RefusalError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
