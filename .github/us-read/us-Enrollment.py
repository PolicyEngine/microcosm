import pandas as pd

# simulation comes from the setup step above
people = simulation.output_dataset.data.map_to_entity(
    source_entity="spm_unit",
    target_entity="person",
    columns=["snap"],
    how="project",
)

plain = pd.DataFrame(people[["snap"]])
plain["is_child"] = simulation.output_dataset.data.person["is_child"].to_numpy()
plain["person_weight"] = simulation.output_dataset.data.person["person_weight"].to_numpy()

snap_people = plain.loc[plain["snap"] > 0, "person_weight"].sum()
snap_children = plain.loc[
    (plain["snap"] > 0) & (plain["is_child"]),
    "person_weight",
].sum()

print(f"SNAP recipients: {snap_people:,.0f}")
print(f"Children in SNAP units: {snap_children:,.0f}")
print(plain.head())
