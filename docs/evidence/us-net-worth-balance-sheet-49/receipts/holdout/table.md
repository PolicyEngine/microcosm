splits: [(919, 4595, 27.1), (919, 4595, 25.6), (919, 4595, 27.1)]
| Measure | SCF truth | Today | This PR |
|---|---|---|---|
| Weighted total, ratio to truth | 1 | 1.09 / 1.26 / 1.18 | 0.94 / 0.97 / 0.93 |
| Share negative | 7.3% / 7.2% / 8.5% | 6.6% / 6.7% / 7.0% | 6.4% / 7.1% / 6.4% |
| Share above $10M | 1.83% / 1.70% / 1.52% | 2.10% / 2.21% / 2.34% | 1.25% / 1.67% / 1.45% |
| p99 | $15.0M / $12.9M / $13.4M | $14.4M / $17.8M / $18.9M | $12.0M / $14.5M / $14.5M |
| KS against truth | – | 0.037 / 0.041 / 0.039 | 0.035 / 0.041 / 0.047 |
| Wasserstein-1 on asinh, against truth | – | 0.158 / 0.152 / 0.121 | 0.147 / 0.075 / 0.146 |
| Age × income-quintile cells (30): weighted mean KS | – | 0.210 / 0.196 / 0.231 | 0.198 / 0.181 / 0.189 |
| Same cells: mean absolute asinh median error | – | 0.362 / 0.357 / 0.404 | 0.314 / 0.282 / 0.301 |
| Liquid above net worth | 10.0% / 9.4% / 9.9% | 11.9% / 12.0% / 11.2% | 8.7% / 8.9% / 7.9% |
| Liquid above net worth and net worth positive (share of all) | 2.8% / 2.2% / 1.3% | 5.1% / 5.0% / 4.1% | 2.2% / 1.7% / 1.5% |
cells [30, 30, 30]
tenure before zeros [{'owner_drawn_no_home': 0.0, 'nonowner_drawn_home': 0.0, 'mortgage_drawn_no_mortgage': 0.0, 'no_mortgage_drawn_mortgage': 0.0}, {'owner_drawn_no_home': 0.0, 'nonowner_drawn_home': 0.0, 'mortgage_drawn_no_mortgage': 0.0, 'no_mortgage_drawn_mortgage': 0.0}, {'owner_drawn_no_home': 0.0, 'nonowner_drawn_home': 9.600907392908354e-05, 'mortgage_drawn_no_mortgage': 0.0, 'no_mortgage_drawn_mortgage': 0.0}]
rank corr owners [{'truth': 0.5055026526534346, 'cond9_tenure': 0.5349916155328057, 'cond9_tenure_shared_seed': 0.7760323843517981}, {'truth': 0.545497851571538, 'cond9_tenure': 0.521754779220816}, {'truth': 0.48361514543073214, 'cond9_tenure': 0.5234624056246006}]
liquid prefix identical [{'bank_account_assets': True, 'stock_assets': True, 'bond_assets': True}, {'bank_account_assets': True, 'stock_assets': True, 'bond_assets': True}, {'bank_account_assets': True, 'stock_assets': True, 'bond_assets': True}]
n_estimators [100, 100, 100] lean [True, True, True]
