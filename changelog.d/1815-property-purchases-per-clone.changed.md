`property_purchases` fits each kind's purchasers and prices to HMRC's Stamp Tax totals within each geographic clone, at the clone count times the weights (#1815). One fit over every clone set one event threshold and one price scale for all of them, so clone 0's purchases moved with the other clones' stocks. Each clone now meets the targets as a one-clone spine does.

- `impute_property_purchase_prices_within_clones` runs the unchanged fit on each clone's households. With one clone it is the plain fit on the same arrays.
- **Receipt.** On more than one clone a kind's figures are clone 0's, in one-clone weights, with a `clones` block: the largest relative deviation of a clone's fitted transactions from the target and the largest value shortfall share, over the clones whose figures the receipts give.
- **Gate.** `property_purchases` holds that block to the kind's own limits.
- **Surface.** The stage's surface is finite and did not carry `household_clone_index`; it now declares it, or the fit would read every row as one clone. The declared `threshold` and `price` texts say "within each geographic clone".
- **What moves.** At one clone, nothing. Above one clone, which households buy and at what price.
- **Tests** (invented households). At two and four clones whose later clones hold other stock, clone 0's prices and receipt are the one-clone fit's bit for bit, every clone meets the value target at one-clone weights, and one fit over every clone does move clone 0's purchases; the gate on the clones block.
