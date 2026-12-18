# Sample inputs

Engines taken from the official test files of NASA C-MAPSS (simulated data), NASA Prognostics
Center of Excellence, CC-BY-4.0, <https://zenodo.org/records/15346912>.

- `sample_fd001.csv`: test engines 1, 20, 34, 76 and 100 of FD001 (sea level).
- `sample_fd004.csv`: test engines 2, 15 and 40 of FD004 (six operating conditions).
- `sample_mixed.csv`: both sets, renumbered 1 to 8, to show automatic model routing.

Format: CSV with columns `unit_id, cycle, setting_1..3, sensor_1..21`. The original
whitespace-separated C-MAPSS text format (26 columns, no header) is also accepted.
