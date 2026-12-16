# Assembly Line Balancing Laboratory

Interactive Streamlit application for the **Simple Assembly Line Balancing Problem (SALBP)**. Supports SALBP-1 (minimize stations for a target cycle time) and SALBP-2 (minimize cycle time for a fixed number of stations).

## Features
- Built-in example, editable task table, and CSV upload.
- Validation of positive task times, unique task IDs, predecessor references, and acyclic precedence.
- Interactive precedence network.
- Ranked Positional Weight, Largest Candidate, Most Followers, and Shortest Task Time heuristics.
- Optional PuLP/CBC mixed-integer optimization.
- Workstation loading charts, task allocations, idle-time charts, utilization, efficiency, balance delay, smoothness index, and theoretical station lower bound.
- Cycle-time / station-count sensitivity experiments.
- CSV downloads for tasks, assignments, station metrics, and summary.

## Installation
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV format
Required columns: `task`, `time`, `predecessors`. Separate predecessor IDs with semicolons or commas; leave blank if there are none.

```csv
task,time,predecessors
A,4,
B,6,A
C,5,A
D,7,B;C
```

## Metrics
- Total work: sum of task durations.
- Efficiency: total work / (stations × cycle time) × 100%.
- Balance delay: 100% − efficiency.
- Idle time: total station capacity minus total work.
- Smoothness index: square root of the sum of squared differences between maximum station load and each station load.
- Theoretical station lower bound: ceiling(total work / cycle time).

## Methods
The heuristic repeatedly chooses an eligible task (all predecessors assigned to an earlier or current station) that fits remaining station capacity. Ranked Positional Weight includes task duration and all transitive successor durations. The optional MIP model assigns each task to exactly one station and enforces capacity and precedence.

`Optimal` indicates proven optimality. `Feasible` indicates a feasible solution but not necessarily a proven optimum. Heuristics do not guarantee global optimality.

## Assumptions and limitations
Deterministic task times, one product model, serial paced line, indivisible tasks, station-level precedence. The basic SALBP model excludes worker skills, ergonomics, zoning, parallel stations, equipment constraints, stochastic times, breakdowns, buffers, and rework. Validate inputs and assumptions before industrial use.


## Streamlit Cloud / PuLP troubleshooting
The optimization variables are created individually for compatibility rather than
through `LpVariable.dicts()`. The project pins PuLP 2.9.0 for a reproducible
environment. After changing `requirements.txt`, redeploy or reboot the Streamlit
Cloud app so the new dependency is installed. If CBC is unavailable, the app
reports an optimization warning and the heuristic balancing result remains usable.
