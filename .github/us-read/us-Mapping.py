# simulation comes from the setup step above
data = simulation.output_dataset.data

# Aggregate SPM-unit SNAP to household level
household_snap = data.map_to_entity(
    source_entity="spm_unit",
    target_entity="household",
    columns=["snap"],
    how="sum",
)

# Project a household variable down to each person
person_household_tax = data.map_to_entity(
    source_entity="household",
    target_entity="person",
    columns=["household_tax"],
    how="project",
)

print(household_snap[["snap"]].head())
print(person_household_tax[["household_tax"]].head())
