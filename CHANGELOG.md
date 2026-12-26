# Changelog

## 0.2.0

Breaking: `integrate`, `compare_methods`, `phase_to_midi` and the projections return `Result`; `drift_report`, `sample` and the series methods return `Option`.

- Constrained steps are now RATTLE and use the masses.
- `compare_methods` compares the system you give it.
- MIDI files have a delta time before every event.
- NaN and infinite input is an error; `check_energy_conservation` is false for fewer than two points.
