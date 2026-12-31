# map_to_entity has two directions:
#   1. Source entity is BELOW the target -> rows are summed up into the target.
#   2. Source entity is ABOVE the target -> values are projected (broadcast) down.
# For same-level access, read the column directly.
data = simulation.output_dataset.data

# Rule 1 (sum up): SPM-unit SNAP -> household totals
household_snap = data.map_to_entity(
    source_entity="spm_unit",
    target_entity="household",
    columns=["snap"],
    how="sum",
)

# Rule 2 (project down): a household column repeats for each person in the household
person_decile = data.map_to_entity(
    source_entity="household",
    target_entity="person",
    columns=["household_income_decile"],
    how="project",
)

# Same-level: just read the column off the entity table directly.
household_net_income = data.household["household_net_income"]

print(household_snap[["snap"]].head())
print(person_decile[["household_income_decile"]].head())
print(household_net_income.head())
