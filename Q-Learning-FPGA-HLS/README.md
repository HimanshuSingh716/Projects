# Q-Learning for FPGA Design Optimization

This is my project on using Q-learning to choose HLS (high-level synthesis)
settings for FPGA designs. Instead of trying every possible configuration, an
agent learns to pick configurations from measured data.

I used the **HLSDataset** benchmark, so no FPGA board or synthesis tool is
needed. The data already contains latency and resource usage for thousands of
designs.

## What the project does

- **Experiment A:** treats each measured design as a state and lets the agent
  move to neighbouring designs that differ in one HLS knob. Compared against
  random design, random walk, greedy walk and an exhaustive oracle.
- **Experiment B:** groups designs into 8 "archetypes" based on their loop
  directives and lets the agent pick an archetype for each benchmark.

## Results

The main result is a negative one, which I kept in the report/write-up:

- In Experiment A a random walk does better than tabular Q-learning.
- In Experiment B Q-learning is slightly better than random, but the difference
  is not statistically significant.

The numbers are in `results/tables/` (for example
`confidence_intervals.csv` for the bootstrap confidence intervals) and the
plots are in `results/figures/`.

## How to run

```bash
python3 -m pip install -r requirements.txt

python -m src.train     # runs both experiments and writes files to results/
python -m pytest -q     # runs the unit tests
```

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
- The state in Experiment A is a coarse bucket of the metrics, so different
  designs can end up in the same state.
- The oracle only works because every benchmark has a few hundred measured
  points.
