"""Shared options for IRS target compilation, checkpointing and scoring."""

from argparse import ArgumentParser


def add_arguments(parser: ArgumentParser) -> None:
    parser.add_argument("--separate-dependent-returns", action="store_true")
    parser.add_argument("--dependent-voluntary-filing-share", type=float)


def validate(args, parser: ArgumentParser) -> None:
    share = args.dependent_voluntary_filing_share
    if args.separate_dependent_returns and share is None:
        parser.error(
            "--separate-dependent-returns requires --dependent-voluntary-filing-share."
        )
    if share is not None:
        if not args.separate_dependent_returns:
            parser.error(
                "--dependent-voluntary-filing-share requires --separate-dependent-returns."
            )
        if not 0 <= share <= 1:
            parser.error("--dependent-voluntary-filing-share must be between 0 and 1.")


def options(share: float | None) -> dict:
    """Only pass a new keyword to the engine and audit when enabled."""
    if share is None:
        return {}
    if not 0 <= share <= 1:
        raise ValueError("Dependent voluntary filing share must be between 0 and 1.")
    return {"dependent_voluntary_filing_share": float(share)}


def settings(share: float | None) -> dict:
    """Preserve legacy identities exactly when separation is off."""
    if share is None:
        return {}
    return {"separate_dependent_returns": True, **options(share)}


def h5_attributes(share: float | None) -> dict[str, str]:
    """The streamed US writer requires text at the H5 root."""
    return {name: str(value) for name, value in settings(share).items()}


# The head-to-head scorer passes one population string to every worker for
# both files and records it in the yardstick and scorecard reuse identity.
PREFIX = "filers+dependent-returns@"


def population(share: float | None) -> str:
    return "filers" if share is None else f"{PREFIX}{float(share)}"


def parse_population(value: str) -> str:
    if value in ("filers", "all-tax-units"):
        return value
    if value.startswith(PREFIX):
        share = float(value.removeprefix(PREFIX))
        settings(share)
        return population(share)
    raise ValueError(f"Unknown SOI population {value!r}")
