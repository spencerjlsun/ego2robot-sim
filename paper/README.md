# Reproducing the report

The source directory contains LaTeX, vector diagrams, panel images, plot scripts and the bibliography. Every table in the paper uses commands in `facts.tex` derived from the release tables.

From this directory, run the numerical audit with Python 3.10 or newer.

    python source/verify_paper_numbers.py

To recreate the plots and PDF, install the Python dependencies in the repository root and run the following in the source directory.

    python figures.py
    python facts.py
    tectonic Ego2Robot_Paper.tex

The two-camera examples use a 20 Hz source-to-robot time map. The first two study tables distinguish the simulated scene from the operator-registered trajectories. The strict acceptance numerator includes all required checks. Each policy result pools three seeds with 50 fixed test reset indices per seed. The bootstrap in the registration analysis resamples episodes in pairs.

The main API ledger records unique model attempts and includes both matched ablation arms. It assigns no cost to repeated consumption of one cached interpretation. The earlier 15-case vision and camera ledger is separate. All timing fields are in seconds. Stage durations overlap across jobs. The elapsed interval counts those overlaps once.
