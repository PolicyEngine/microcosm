import pandas as pd

# simulation comes from the setup step above
households = simulation.output_dataset.data.household[
    ["household_net_income", "household_weight"]
]

print(households.head())

# Once you convert to plain pandas, weighting is your responsibility.
plain = pd.DataFrame(households)
weighted_mean = simulation.output_dataset.data.household["household_net_income"].mean()
plain_mean = plain["household_net_income"].mean()
manual_mean = (
    plain["household_net_income"] * plain["household_weight"]
).sum() / plain["household_weight"].sum()

print(f"MicroSeries mean: ${weighted_mean:,.0f}")
print(f"Plain pandas mean (unweighted): ${plain_mean:,.0f}")
print(f"Manual pandas mean: ${manual_mean:,.0f}")
