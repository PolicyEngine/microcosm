The sign gate that every regime-gated QRF draws its zeros from (`microcosm.fit.qrf`) now takes the shared regularised classifier's settings, the defaults of `BoostedClassifierSettings`. It stops boosting on a held-out fifth of the donor rows, dealt by class, with each household's rows kept together where the fit names households. On a small donor its leaf minimum falls, so that a tree can still grow every leaf. scikit-learn's default classifier memorised a small donor's rows. The cross-fitted calibration then pulled every row's log-odds toward the class rate, so groups that the predictors separate drew too close together (microcosm#2040). Used in-sample, the same gate drew rare classes far from their rates.

The shared classifier's default L2 penalty moves from 1 to 0. scikit-learn does not rescale sample weights, so on grossing weights the penalty was a small share of most leaves' hessians (more on the rarest classes), yet it made a fit depend on the weights' scale: a US release that multiplies every household weight by one factor re-drew some values. The US bedrooms classifier takes the defaults, so its penalty moves too; the APS occupation and SPI employment shell classifiers declare their own settings and do not change.

Shares at prior weights. Each is a full spine built from main, then the same build with this change; donor shares in brackets:
- households with no TV licence: private renters 27.2% → 31.1% (LCFS 33.3%), social renters 25.2% → 27.3% (28.4%), owners outright 10.0% → 8.2% (5.6%), all households 16.6% → 16.8% (16.3%);
- households with a prepayment meter: social renters 25.8% → 31.0% (LCFS 34.4%), all households 11.20% → 11.47%;
- company owners with a share of their company's income: 24.7% → 42.2% (SPI 45.2%).

Most other imputed columns move by less than 1% in their weighted mean. Rare columns with long tails move more, because the draws that land in the tail change.

Held out on the sign gates of a main build (152 gates in nine stages), the new gate has a lower log-loss on 129 gates, and its group shares are closer to the donors'. Two near-deterministic housing-shell gates lose some sharpness, but their group shares are no further from the donors'.

The gate also replaces scikit-learn's own early-stopping split, which refused a sign class of one row in a donor of more than 10,000 rows.

Every US regime-gated QRF uses the gate in-sample: 224 target fits over 141 columns in the production build, so a US build's imputed zeros change too. On the UK gates scored in-sample, the new gate keeps the group spread and brings rare classes close to their rates.

A UK spine build takes about 10 minutes longer. The gate can boost up to 500 rounds at half the learning rate, where scikit-learn stopped at 100.
