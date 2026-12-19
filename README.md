# WorldST

This is the code of WorldST, a simulation-based dataset of aligned multi-plan response trajectories for traffic,
power and water systems. It generates the six WorldST subsets, checks their replays, runs the closed-loop component
(Interact) and evaluates predictors on the data. The dataset, its file layout and the metrics are described in the paper.

## Installation

```bash
git clone https://github.com/yutong-xia/WorldST.git
cd WorldST
pip install -r requirements.txt
```

Tested with Python 3.10 on Linux. The generators run their replays in forked worker processes; where `fork` is
missing (Windows) they run the replays one after the other. The traffic subsets also need
[CityFlow](https://github.com/cityflow-project/CityFlow), built from its repository (`pip install .` in a clone).

## Quick Start

```bash
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_w40.yaml --day-seed 20001 --out out/WorldST-W40 --workers 8
PYTHONPATH=src python -m worldst.check out/WorldST-W40/day_20001
PYTHONPATH=src python -m worldst.interact --config configs/generation/worldst_w40.yaml --day-dir out/WorldST-W40/day_20001
PYTHONPATH=src python -m worldst.evaluate --metrics configs/metrics/worldst_w40.yaml --data out/WorldST-W40
```

These commands generate one WorldST-W40 day, check its replays, run one Interact episode and evaluate the reference
predictor, which ignores the plan.

## Data

WorldST records how one system state evolves under different plans. At each branch point, the simulator state, the
observed history and the exogenous scenario are fixed, and every alternative plan is replayed from that point for 16
decisions. The response of a plan is its future minus the future under the reference plan, frame by frame.

| Subset | System | Action | Units | Decision | Branch points | Alternative plans |
|---|---|---|---:|---:|---:|---:|
| WorldST-T16 | Hangzhou road layout | phase hold | 16 | 30 s | 800 | 26,400 |
| WorldST-T196 | New York road layout | phase hold | 196 | 30 s | 800 | 17,600 |
| WorldST-P59 | power grid | line outage | 59 | 20 min | 800 | 31,199 |
| WorldST-P186 | power grid | line outage | 186 | 20 min | 800 | 19,200 |
| WorldST-W40 | Net2 water system | pipe closure | 40 | 30 min | 800 | 29,602 |
| WorldST-W119 | Net3 water system | pipe closure | 119 | 30 min | 800 | 19,600 |

The main state fields of each replay (F frames, N intersections, L lines, P links):

| Domain | Fields | Shape | Content |
|---|---|---|---|
| Traffic | `lane_count`, `lane_wait` | (F, N, 12) | vehicles and waiting vehicles per incoming lane, every 10 s |
| Power | `rho_pct`, `line_status` | (F, L) | line loading in % of the thermal limit, line status, every 5 min |
| Power | `served_load_mw`, `valid` | (F,) | total served load; `valid` is False after a blackout |
| Water | `flow_lps`, `link_status` | (F, P) | link flow in L/s, open or closed status, every 15 min |

Every array also carries `frame_t`, the time index of the frame arrays (those with one row per frame), shared by a
branch and the reference. Traffic replays also store arrays on other axes: per-second arrays (`*_1s`, one row per
second), the departure log (`dep_id`, `dep_entry`, `dep_route`, one row per vehicle) and the hash and decision lists;
`worldst.data` reads each kind with its own accessor and refuses a frame read of an array without a frame axis. The paper lists all stored
fields. The repeat replays that the generator writes to check reproducibility are not part of the hosted data.

The dataset is hosted on Hugging Face: <https://huggingface.co/datasets/yutongxia/WorldST>. Each subset comes as an
`index.csv`, a `SHA256SUMS` list and one archive per day, which unpacks to the layout the generators write; the power
and water subsets add one archive of Record trajectories per day under `record/`. Download, check and unpack one
subset (the `hf` command comes with `pip install huggingface_hub`):

```bash
hf download yutongxia/WorldST --repo-type dataset --include "WorldST-W40/*" --local-dir data
cd data/WorldST-W40 && sha256sum -c --quiet SHA256SUMS && for f in day_*.tar record/day_*.tar; do tar -xf "$f"; done
```

Read a branch point and the response of one of its plans:

```python
from worldst.data import days
day = days("out/WorldST-W40")[0]
bp = next(day.branch_points())
print(bp.root_id, bp.response(bp.branch_ids[0], "flow_lps").shape)   # (32, 40): 16 decisions x 2 frames, 40 links
```

## Generation

```bash
PYTHONPATH=src python -m worldst.fetch_assets --out assets                  # CoLight files of the traffic subsets
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_t16.yaml --day-seed 9401 --out out/WorldST-T16 --assets assets --workers 8
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_t196.yaml --day-seed 10001 --out out/WorldST-T196 --assets assets --workers 8
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_p59.yaml --day-seed 30001 --out out/WorldST-P59 --workers 8
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_p186.yaml --day-seed 31001 --out out/WorldST-P186 --workers 8
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_w40.yaml --day-seed 20002 20003 --out out/WorldST-W40 --workers 8
PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_w119.yaml --day-seed 21001 --out out/WorldST-W119 --workers 8
PYTHONPATH=src python -m worldst.record --config configs/generation/worldst_w40.yaml --day-dir out/WorldST-W40/day_20001 --policy no_action random pressure_aware low_demand
```

`--day-seed` takes any day listed in the configuration, `--resume` keeps replays already stored (it refuses a day
whose configuration or baseline differs from the run that started it; `run_fingerprint.json` in the day directory records
them), and `--only` selects replays by identifier pattern. Grid2Op downloads its environments on first use (`--grid2op-data DIR` reads
them from `DIR`). Record trajectories of the traffic subsets are part of every generated day; `worldst.record`
adds them for the power and water subsets and refreshes `index.csv` (`worldst.check` verifies them when stored;
`--require-record` fails a day without them). With the tested simulator versions, generated days match the dataset
bitwise.

## Interact and Evaluation

```bash
PYTHONPATH=src python -m worldst.interact --config configs/generation/worldst_t16.yaml --day-dir out/WorldST-T16/day_9401 --branch-point 1 --assets assets
```

A model enters the Interact and the evaluator as a predictor, an object with `predict(history, plans)` that returns the
predicted future of each candidate plan; `src/worldst/predictors.py` documents the arrays of each domain:

```python
from worldst.traffic.planner import Planner, predictor_scorer
controller = Planner("my_model", predictor_scorer(my_predictor))
```

`worldst.switching.interact.PredictorPlanner(my_predictor)` is the power and water counterpart. `worldst.evaluate` reports
the paper's metrics with the thresholds in `configs/metrics/`; `--split test` selects the split, and
`--predictor truth` scores the stored futures as a check.

## Repository Structure

```text
configs/generation/   scenario, time grid, plan design and day list of each subset
configs/locations/    action locations and their split
configs/metrics/      evaluation thresholds and cost settings
configs/power/        line parameters of the two power grids
src/worldst/          entry points (generate, check, interact, record, evaluate, fetch_assets), metrics, data, predictors
src/worldst/traffic/  CityFlow scenario, demand, plan design, replay, checks and Interact
src/worldst/switching/ Grid2Op and WNTR replays, plan design, checks, Record policies and Interact
tests/                plan design and metric tests
```

## Code Reference

- https://github.com/cityflow-project/CityFlow
- https://github.com/wingsweihua/colight
- https://github.com/Grid2op/grid2op
- https://github.com/Grid2op/lightsim2grid
- https://github.com/e2nIEE/pandapower
- https://github.com/USEPA/WNTR
- https://github.com/OpenWaterAnalytics/EPANET

## License

Code: MIT, see `LICENSE`. Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

The citation is to be announced.
