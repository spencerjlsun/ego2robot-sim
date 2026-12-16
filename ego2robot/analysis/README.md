# Study export

Run the [experiments](../README.md) and the additional controls to completion. Then run these scripts from the repository root.

    python ego2robot/analysis/headline.py
    python ego2robot/analysis/panels.py
    python ego2robot/analysis/collect.py
    cd paper/source
    python facts.py
    python figures.py
    tectonic Ego2Robot_Paper.tex

The collector replaces the published results with the new run. Use a clean checkout and keep your previous run separately. The observed wall times depend on hardware and concurrency. The numerical checker also works directly on the committed tables without any source videos.
