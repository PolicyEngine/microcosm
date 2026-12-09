The shared atomic area draw (`atomic_geography.assign_atomic`) and its mapping
check (`validate_geography`) now work on arrays, one draw cell at a time,
where they looped over the households one by one. The areas are the same, bit
for bit: the old loop is kept as a test reference, and tests hold the array
code to it on random invented supports and on the UK declaration. On invented
data of 250,000 households the draw took about a ninth of the time. A table
with a missing assignment basis is now refused by name, where the loop failed
with a `TypeError` (#1815).
