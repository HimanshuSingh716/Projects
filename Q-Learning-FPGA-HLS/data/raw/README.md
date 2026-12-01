# Data

`hlsyn_design_space_plot_data.csv` is the only data file the code needs. It is
from the HLSDataset benchmark:

- https://github.com/UT-LCA/ML4Accel-Dataset
- Wei, Arora, Li & John, "HLSDataset", ASAP 2023, arXiv:2302.10977

`design_id` encodes the HLS knobs (PARA, PIPE, TILE) and the other columns have
latency in cycles plus LUT/FF/BRAM/DSP usage.
