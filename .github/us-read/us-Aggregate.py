from policyengine.outputs import Aggregate, AggregateType

# Outputs follow a construct -> .run() -> read result lifecycle.
# simulation comes from the setup step above.
agg = Aggregate(
    simulation=simulation,
    variable="eitc",
    aggregate_type=AggregateType.SUM,
)
agg.run()

print(f"Total EITC: ${agg.result / 1e9:.1f}B")
