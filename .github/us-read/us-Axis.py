# simulation comes from the setup step above
output = simulation.output_dataset.data

print(
    {
        "person": len(output.person),
        "tax_unit": len(output.tax_unit),
        "spm_unit": len(output.spm_unit),
        "household": len(output.household),
    }
)

print("tax-unit variables:", list(output.tax_unit.columns))
print("household variables:", list(output.household.columns))
