"""UK FRS household-grain stochastic assignments.

Two flags drawn against the take-up contract's rates (a first home and a
property purchase), and one stored uniform: the Warm Home Discount receipt
draw. The TV licence inputs are the LCFS stage's, imputed from the diary's
licence payments and levelled to the BBC (microcosm#2040).

policyengine-uk reads ``warm_home_discount_random_draw`` as an input where a
dataset carries it and hashes the household id it holds where it does not.
That id is not always the frame's: the engine stores ids in 32 bits, and where
a simulation's stored ids would repeat, the adapter gives it ranks in their
place (``microcosm.frame.adapters.engine_identifiers``). A batched pass ranks
each geographic clone's rows on their own, so every clone of a household then
takes one rank and one draw, and a whole-frame pass another. The stored column
is a uniform keyed on each household's own id, so every clone has its own
draw, geographic clone 0's is the one-clone frame's, and every engine call
from this stage on reads one value, whatever ids the engine holds
(microcosm#1815). A copy a later stage makes keeps its parent's draw, as it
keeps the two flags.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import (
    assign_binary_from_rate,
    stable_identity_uniforms,
)
from microcosm.build.uk_runtime.frs_take_up import (
    take_up_signal_outputs,
    uk_take_up_signal_receipt,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.take_up_contract import UKTakeUpContract
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

#: The two flags the stage draws against the take-up contract's rates.
FRS_HOUSEHOLD_FLAG_OUTPUT_COLUMNS = (
    "main_residential_property_purchased_is_first_home",
    "property_purchased",
)
#: policyengine-uk's Warm Home Discount receipt draw, a stored input: a
#: uniform on [0, 1) keyed on the household's own id (microcosm#1815).
WARM_HOME_DISCOUNT_DRAW_COLUMN = "warm_home_discount_random_draw"
FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS = (
    *FRS_HOUSEHOLD_FLAG_OUTPUT_COLUMNS,
    WARM_HOME_DISCOUNT_DRAW_COLUMN,
)
UK_HOUSEHOLD_DRAW_DECLARED_SEEDS = {
    output: 0 for output in FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS
}


@dataclass(frozen=True)
class UKFRSHouseholdDrawsStageTransform:
    """Whole-stage callable for UK household stochastic draws."""

    contract: UKTakeUpContract
    stage: SourceStageSpec
    last_receipt: Mapping[str, object] | None = field(default=None, init=False)

    def __call__(self, frame: Frame) -> Frame:
        result = add_frs_household_draws(frame, contract=self.contract)
        # The two flags at the stage's weights, for the stage-time take-up
        # signal gate (microcosm#1095); the stored uniform is no flag.
        object.__setattr__(
            self,
            "last_receipt",
            uk_take_up_signal_receipt(
                result,
                outputs=take_up_signal_outputs(FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS),
                contract=self.contract,
            ),
        )
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_receipt is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                "stage": "frs_household_draws",
                "take_up_signal": dict(self.last_receipt),
            }
        }


@fragmentation_warnings_silenced()
def add_frs_household_draws(frame: Frame, *, contract: UKTakeUpContract) -> Frame:
    household = copy_for_pandas_writes(frame.table("household"))
    derived = derive_frs_household_draws(household, contract=contract)
    for column in FRS_HOUSEHOLD_DRAW_OUTPUT_COLUMNS:
        household[column] = derived[column].to_numpy()
    result = uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result)
    return result


def derive_frs_household_draws(
    household: pd.DataFrame, *, contract: UKTakeUpContract
) -> pd.DataFrame:
    ids = household["household_id"].to_numpy()
    values = pd.DataFrame(index=household.index)
    for output, key in (
        ("main_residential_property_purchased_is_first_home", "first_time_buyer_rate"),
        ("property_purchased", "property_purchase_rate"),
    ):
        values[output] = assign_binary_from_rate(
            _draws(ids, output), contract.rate(key)
        )
    # The Warm Home Discount receipt draw the engine reads: the uniform
    # itself, keyed on the household's own id (microcosm#1815).
    values[WARM_HOME_DISCOUNT_DRAW_COLUMN] = np.asarray(
        _draws(ids, WARM_HOME_DISCOUNT_DRAW_COLUMN), dtype=np.float64
    )
    return values


def _draws(ids: np.ndarray, output: str) -> np.ndarray:
    return stable_identity_uniforms(
        ids, seed=UK_HOUSEHOLD_DRAW_DECLARED_SEEDS[output], salt=output
    )
