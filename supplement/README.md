# Reproducing the numerical checks and figures

Use the original analysis and derived data at https://doi.org/10.5281/zenodo.22971494 (v1.1.1-r215). Extract the release to a directory called R215 containing data, scripts, protocol and assets. Substitute that directory for R215 below. This supplement contains additions to that version. It has no raw network files and makes no network requests.

## Archive integrity

The archived source ZIP uses LF endings where some original SHA-256 entries correspond to CRLF or mixed endings. To check every listed file against the original digests, run the following command. It tries line-ending changes only and stops on a mismatch. The optional new directory contains the matched bytes for running the original release tests. The manifest is checked against the digest of the archived file list (LF line endings). To run the original tests from checked/ with pytest installed, use python -m pytest -o pythonpath=scripts -q tests. On Windows use a short extraction path and a short writable NUMBA_CACHE_DIR for compiled kernels. Keep the downloaded directory intact.

    python verify_archive.py R215 --copy checked

## From derived tables

Use Python 3.12 with NumPy, pandas, Matplotlib and PyMuPDF. Tested versions appear in requirements.txt. Run in an extracted working copy. Keep assertions enabled. The commands use paths relative to this directory.

    python check_derived.py R215 > derived.json
    python decision_example.py R215
    python paired_decisions.py R215
    python precision/check_differences.py --release R215/data --results precision
    python figures/draw_ress.py R215 --out rebuilt

At an individual target, equality means acceptance, and equality at either margin boundary triggers referral. The comparisons allow eight binary64 machine epsilons in absolute probability for round-off after subtraction. The example checks all 161 grid targets from 15% to 55% against exact fractions for every primary evaluation window. Interval lengths for continuous target weighting do not depend on endpoint conventions. Table S7 reports false acceptances at 17 equally spaced targets, counting equality as acceptance. The first command checks that these counts match the archived grid_unsafe values, which exclude ties. The archived grid_safe values also exclude ties and are not used for the equality-inclusive rule or reported in Table S7.

The first command recomputes the reference checks, power-family cost comparisons, order statistics, target-weighted decisions, coverage, and sensitivity results. The second checks the Vienna point estimate and numerical interval, uses interval intersections to compute the share of decisions changed among referrals in 19 windows, evaluates the 35% and 40% targets separately, and counts the original 27 non-baseline intervals that include zero. The helper decision_weights.py computes the four categories in Figure 5 for each window, including both types of error after referral. Panel c counts referrals and reversals separately at exact targets and on the open intervals between successive cutoffs. The third command checks the decision shares for 284 ordinary and 142 connected controls and the within-window pairing, city bootstrap, omissions and endpoint sensitivity in Supplementary Section S4.1. The fourth reconstructs the intervals from peak counts and estimates, checks the supplied precision_differences.csv without overwriting it, or creates the file if absent. The plotter repeats this calculation before drawing Figure 4. See precision/README.md for definitions. The fifth draws all six figures in PDF, SVG and PNG and writes figure_checks.json. The archived Vienna map retains its attribution. The supplied vector layer contains the original illustrative switches. Fonts may change layout. Compare values and rendered panels before comparing file hashes.

The historical fields unsafe_integrated and safe_integrated denote false acceptances and false rejections relative to a topological calculation. Neither is an observed service failure. Decision shares use integral weights. Counts of targets do not increase the number of cities.

## Road subsets

Tables S24 and S25 are separate calculations. The first uses windows.csv (12 central disks); the second uses window_ring_diagnostic.csv (three radial subsets in each of 71 cities). Both use 2048 edge orders per graph. The latter uses seed 20260905 throughout. The former uses a separate city-indexed seed schedule. check_derived.py verifies the budgets, graph sizes and degree-moment predictions on the overlapping disks, and reports the largest absolute peak difference in nested_overlap. Neither set enlarges any city window.

## Optional simulation with matching source graphs

Only this step needs access to the original graph snapshots and the additional scientific packages listed in requirements.txt. A fresh map extraction cannot reproduce the original graphs exactly. Input identities are listed in precision/input_audit.csv. Use a directory containing the matching NumPy archives with n_nodes and edges arrays. The script matches files by SHA-256, including the order of the edges. It uses the canonical estimator from the original release. It refuses to replace an existing output directory.

    python precision/repeat_from_snapshots.py --release R215 --graphs SNAPSHOTS --out simulation --run
    python precision/check_differences.py --release R215/data --results simulation

Omit --run for an input check alone. Each of three starting graphs is evaluated once. The nine terminal graphs each receive their own run. The job list and seeds are determined from input_audit.csv before loading any outcomes. The script never resumes from previous results. The seed schedule is specified in precision/README.md. Compare the numerical columns and peak counts, ignoring time stamps and run times. The separate precision/stage_checks.csv reports connectivity and length summaries for the 36 archived stages. It is a derived input, not a reconstruction of the switching history.

## Separate check with fresh rewiring and simulation seeds

    python independent_controls.py R215

This reads the new_control_peaks.csv observations, checks graph and seed identities, and recomputes the two paired disagreement shares and equal-member lower bounds. The original 426 rewired graphs have distinct topology hashes but only 414 distinct simulation seeds. One control shared an order seed with one reference case. Nine order seeds also occurred among the control bootstrap seeds. The additional run uses the same 71 observed road peaks and different control graphs. Its 64-bit seeds are the first eight bytes of SHA-256 in big-endian order on the UTF-8 string road-pairs-v1|city|kind|replicate|role. The role is swap, repair or order. The bootstrap seed equals the order seed plus 7919. All streams in the new control run have distinct seeds. Read the large integer seed fields as strings or arbitrary-precision integers to preserve all digits.

To regenerate the file in a new location, use the matching 71 reference road NPZ files, the exact release scripts, and the simulation requirements listed above. The directory should directly contain the snapshot names listed in the registry.

    python independent_controls.py R215 --snapshots ROAD_SNAPSHOTS --out new_run.csv --workers 4

The observed graph and its control have the same node degrees. Over a uniform target band the share of differing direct decisions is the absolute difference of their accepted shares. Half of that share is a lower bound on misclassification when both graph members have equal weight, both mistakes cost the same, and the rule must issue a common binary decision. This bound uses the constructed pairs. It does not estimate an error rate on a population of roads.

For the comparison in Section 5.2, use the connected group in the output of paired_decisions.py. Its mean_degree_error entry gives the share of all comparisons misclassified on each side and their equal-weight average. These values use unrounded acceptance shares over the full 15-55% target band. Do not sum the separately rounded error percentages in Table 2.

SHA256SUMS.txt covers the distributed working files before any runs. Data remain subject to the terms of their respective providers. See the original release for the source registry and attribution.
