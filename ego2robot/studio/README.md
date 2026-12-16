# Research film

The 150-second edit uses the 20 Hz replay exports, the paired study data and an original 48 kHz stereo score. Source excerpts are retimed, cropped and composited. See [credits](../../docs/data/film-credits.csv). Font selection uses the macOS Helvetica Neue and Menlo system fonts.

After reproducing the five experiments and earlier controls, run from the project root.

    python ego2robot/analysis/headline.py
    python ego2robot/studio/score.py
    python ego2robot/studio/film.py

The editor writes Ego2Robot.mp4 alongside film.py. The compressed project-page version uses H.264, AAC audio and an MP4 front index. Run audit.py after generating both versions to verify every decoded frame and the end-card QR links.
