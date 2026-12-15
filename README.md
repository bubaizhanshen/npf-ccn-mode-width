# NPF, aerosol mode width and cloud condensation nuclei

Python code for comparing aerosol size distributions and cloud condensation
nuclei (CCN) predictions during new particle formation (NPF). The analyses
test whether an error in the number of particles above the activation diameter
can compensate for an initial CCN underestimate.

## Start with the simulation

Use Python 3.13 and install the tested dependencies from the repository root.
The following experiment needs no observations or network access once installed.

```bash
python -m pip install -r requirements.txt
python src/simulation.py results/simulation
```

The experiment varies particle diameter, mode width, measurement noise and
activation diameter bias. It writes recovery statistics to `known_truth.csv`
and the grid of candidate widths and hygroscopicities to `identifiability.csv`.
The random seed is 121526. In the latter file, `multi` is the mean relative
error across three supersaturations. To require agreement at every setting,
apply the tolerance separately to the three residuals, not to this mean.

## Observational inputs

Use quality-controlled, time-aligned observations prepared locally. Sources
include [EBAS](https://ebas.nilu.no/) and the
[European event classifications](https://doi.org/10.6084/m9.figshare.25375978.v2).
The scripts start after instrument screening and time alignment. They do not
download observations or classify raw spectra. Keep input and output files
outside the source tree. Use a separate output directory for each station.

### Activation and width selection

```bash
python src/activation.py inputs/FI0050R results/FI0050R
python src/selection.py inputs/FI0050R results/FI0050R
```

Supply two files with a common prefix such as `inputs/FI0050R`, in identical
row order. Each row represents one valid observation interval.

- The CSV has a header and columns `day` (UTC calendar date), `tag` (1 for
  NPF, 0 for reference, missing for unclassified), and `lo`, `hi`, `top`
  (CCN concentrations in particles per cubic centimeter at 0.2%, the
  intermediate setting and 1.0% supersaturation). The intermediate setting
  is 0.5% at Hyytiälä and 0.4% at Vavihill. Include all eligible intervals
  for calibration and at least two years with NPF events.
- The NPZ contains `N`, a floating point matrix of bin-integrated particle
  counts per cubic centimeter (intervals by channels), and `edges`, a vector
  of log10 dry diameter boundaries in nm with one more element than channels.
  Use a common grid spanning 10–450 nm. Integrate number densities over their
  log diameter intervals before fitting.

`spectra.py` fits nonnegative mixtures of lognormal components. Full fits
conserve measured total number. For reconstruction, each fit uses only
channels outside the withheld blocks and never rescales to the full total.

`activation.py` holds out each test year during calibration and compares
broad and flexible fits at 1.0% supersaturation. It computes daily means,
gives days equal weight and repeats calibration with paired monthly weights.
In `retrain.csv`, positive gain denotes lower CCN mean absolute error for
the flexible fit. `calibration_change.csv` compares calibration on NPF days
with calibration on all days. `diagnostics.csv` reports size error in percent
and CCN quantities in particles per cubic centimeter.

`selection.py` uses earlier years to choose widths for each subsequent test
year. The main criteria are CCN error at 1.0% (M1), average relative CCN error
at three settings (M2), size distribution error (M3), the sum of normalized
M2 and M3 errors (M4), and M2 with M3 within 5% of its minimum (M5).
In `annual_selection.csv` and `summary.csv`, `blind`, `wide_gap` and
`small_gap` give reconstruction errors in percent for 12, 6 and 18 equal
log diameter blocks, respectively. Each fold withholds every third block.

### Station comparison

```bash
python src/network.py inputs/network results/network
```

Place four aligned files in the input directory.

- `grids.json` maps each grid ID to increasing mobility diameter centers
  in nm. The grid must cover the full 12.5–100 nm interval and resolve
  the flanks of the central band.
- `segments.csv` maps each zero-based row number to a `site` and `grid`.
- `native.npz` holds UTC integer hours since 1970-01-01 (`stamp`), zero-based
  segment indices (`fid`) and a matrix `x`. The first two columns are
  integrated counts over 25–50 and 12.5–100 nm on the original measurement
  grid. Weight boundary channels by their fractional overlap in log diameter.
  Keep unique hours in chronological order within each station.
- `tags.csv` has a header and four columns in order, date, station ID,
  event status and confidence. Use status 1 for NPF and 0 for reference.
  Conflicting labels and days without a valid label are excluded.

The station comparison uses a grid-specific upper limit for modes with
geometric standard deviation 1.59. A day needs all ten hours from 08:00
through 17:00 UTC. Two consecutive exceedances after the 10% perturbation
define a sustained peak. The comparison matches event and reference days
within station and calendar month, requires at least six matched months
and 20 days in each group, and excludes DE0044R and DE0055B in the primary
sample. Average the station frequencies in `stations.csv` with equal weights.
