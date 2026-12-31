# simulation comes from the setup step above
eitc = simulation.output_dataset.data.tax_unit["eitc"]

# MicroSeries keeps survey weights attached.
print(type(eitc).__name__)
print(f"Weighted total EITC: ${eitc.sum() / 1e9:.1f}B")
print(f"Weighted mean EITC: ${eitc.mean():,.0f}")
