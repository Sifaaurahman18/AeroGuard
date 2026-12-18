# Dataset: NASA C-MAPSS Turbofan Engine Degradation Simulation

**Simulated** run-to-failure data generated with the C-MAPSS simulator. It is not real flight
telemetry.

- Source: NASA Prognostics Center of Excellence, mirrored at
  <https://zenodo.org/records/15346912> (DOI 10.5281/zenodo.15346912, CC-BY-4.0)
- Archive: `CMAPSSData.zip`, 12,425,978 bytes, MD5 `79a22f36e80606c69d0e9e4da5bb2b7a`
- Get it: `bash scripts/download_data.sh`
- Citation: A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for
  Aircraft Engine Run-to-Failure Simulation", Proc. 1st International Conference on
  Prognostics and Health Management (PHM08), Denver, CO, 2008.

## Verified contents

| Subset | Train engines | Train rows | Test engines | Test rows | Conditions | Fault modes |
|---|---|---|---|---|---|---|
| FD001 | 100 | 20,631 | 100 | 13,096 | 1 | 1 (HPC) |
| FD002 | 260 | 53,759 | 259 | 33,991 | 6 | 1 (HPC) |
| FD003 | 100 | 24,720 | 100 | 16,596 | 1 | 2 (HPC, fan) |
| FD004 | 249 | 61,249 | 248 | 41,214 | 6 | 2 (HPC, fan) |

Engine and row counts were measured from the files. Conditions and fault modes come from the
bundled `readme.txt`.

## Errors in the bundled readme

- FD004 engine counts are swapped: it states 248 train and 249 test. The files contain 249
  train and 248 test engines, and `RUL_FD004.txt` has 248 values.
- It numbers the columns up to "sensor measurement 26". There are 26 columns in total:
  engine ID, cycle, 3 operational settings and 21 sensors.
