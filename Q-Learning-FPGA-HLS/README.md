# Q-Learning for FPGA Design Optimization

This is my project on using Q-learning to choose HLS (high-level synthesis)
settings for FPGA designs. Instead of trying every possible configuration, an
agent learns to pick configurations from measured data.

I used the **HLSDataset** benchmark, so no FPGA board or synthesis tool is
needed. The data already contains latency and resource usage for thousands of
designs.

## What the project does

Each measured design is treated as a state, and the agent can move to
neighbouring designs that differ in one HLS knob (PARA, PIPE or TILE). It is
compared against a random design, a random walk, a greedy walk and an
exhaustive oracle, on benchmarks that were never seen during training.

## Results

The main result is a negative one:

- A random walk does better than tabular Q-learning.
- The gap is small but the bootstrap confidence interval stays above zero, so
  the result is not just noise.

The numbers are in `results/tables/` (for example
`confidence_intervals.csv` for the bootstrap confidence intervals) and the
plots are in `results/figures/`.

## Files

```
src/          code (data loading, environment, Q-learning, baselines)
tests/        unit tests
notebooks/    data exploration, training and results notebooks
configs/      experiment settings (default.json)
data/raw/     HLSDataset csv used by the project
results/      tables, figures and the trained Q-table
```

## Data

The csv in `data/raw/` comes from the public HLSDataset
([UT-LCA/ML4Accel-Dataset](https://github.com/UT-LCA/ML4Accel-Dataset),
Wei et al., ASAP 2023). After cleaning I use 3,820 designs from 28 benchmarks.

## Notes

- Latency is in clock cycles, not seconds, because the main csv has no clock
  frequency column.
- The state is a coarse bucket of the metrics, so different designs can end up
  in the same state.
- The oracle only works because every benchmark has a few hundred measured
  points.
