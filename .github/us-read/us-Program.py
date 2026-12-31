# analysis comes from the full reform analysis step above
programs = analysis.program_statistics.dataframe

print(programs.to_string(index=False))
