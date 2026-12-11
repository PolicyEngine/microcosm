The UK spine now stores `warm_home_discount_random_draw`, the Warm Home
Discount receipt draw that policyengine-uk reads as an input. The
`frs_household_draws` stage writes it as a uniform keyed on each household's
own id, and the release keeps it. Before, the engine hashed the household id
it held: a 32-bit id or, where those would repeat, a rank within one engine
pass. A pass that ranks each geographic clone on its own then gave every
clone of a household one draw. Each clone now has its own draw, and clone 0's
is the one-clone spine's. A copy that a later stage makes keeps its parent's
draw (#1815).
