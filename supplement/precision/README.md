# Precision of the local rewiring contrasts

This directory contains only new derived measurements and verification code for the 8,192-order sensitivity analysis. No raw map data or private graph snapshots are included. The original 512-order trajectories are unchanged.

## Reconstruct the reported intervals

Use Python 3.10+ with NumPy 1.22+ and the `data` directory in the R215 reproducibility release (`v1.1.1-r215`). Run from this directory, substituting the actual path to the release data.

```console
python check_differences.py --release /path/to/R215/data --results .
```

Alternatively, supply a ZIP containing the three original CSVs under `data/`. The program checks the published 27 non-baseline differences and nine zero identities, then uses the new aggregate peak counts and point estimates to check `precision_differences.csv` in place or generate it if missing. It compares the linear empirical quantiles from the expanded product of 1,000 independently seeded bootstrap peaks per graph with integer-grid convolution of the two histograms. The million pairwise differences represent the empirical product distribution. They are not a million independent simulations. The counts in `high_order_counts.csv` are sparse on grid index 0 to 400. The peak coordinate is the grid index divided by 400. Missing bins have zero count.

A baseline record in `high_order_estimates.csv` carries the smallest chain seed of that city only to identify the archived copy. All three copies of that starting graph had the same file hash, ordered edges and topology within each city. Each city uses one common new baseline estimate. The other rows identify the nine distinct stage-3 graphs. The estimator seeds run from 2026121200 through 2026121211 in city order (Bengaluru, Osaka, Tehran), with the shared starting graph first and terminal graphs in ascending chain-seed order. The bootstrap seed is the estimator seed plus 7,919. The simulation uses exactly the original R215 canonical estimator and does not change the rewiring. Conditional differences are terminal minus baseline. Intervals that touch zero include zero. Each interval describes numerical variability for one fixed graph pair, without simultaneous coverage or causal attribution.

## What the intervals cannot establish

Reconstructing the intervals from derived counts does not regenerate the original map snapshots or their rewiring histories. Verification of graph identity and full simulation from the archived graphs are separate steps. A new download of a city is not a substitute for the precise archived graph. The 512-order and 8,192-order runs differ in their seeds and treatment of identical baseline copies. They are independent Monte Carlo checks on the same graphs, not nested runs or independent city samples.

