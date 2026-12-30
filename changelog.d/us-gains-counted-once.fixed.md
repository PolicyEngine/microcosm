The US national base now counts the largest capital gains once. Tax-file copies
drew their gains, and were set to an average, from the whole tax file, and the
capital gains tail then copied the largest returns again. After the tail adds its
copies, the build now sets the other tax-file copies' five gains columns, by sign,
to the returns that the tail didn't copy: no larger a share of holders, the same
average, and short-term plus long-term gains below the tail's cutoff.
`--puf-gains-level whole_tax_file` gives the earlier gains, and Route A passes the
level that its `PUF_GAINS_LEVEL` names. The tail stage's record names the setting
and adds up gains by half of the file, and the tail manifest moves to schema
version 3 where the step runs.
Short-term gains can now use room left under the cutoff by long-term gains.
The record shows how far the holder share can exceed its target when the last return is kept.
