# Synchronized hand viewer

The viewer matches five demonstrations to two sets of 23 robot joints. Each recording shares the 30 Hz replay clock. The default view uses the registered source camera. The workcell and close-up switches change both robot videos while keeping the human recording, playback position, speed and contact readings in sync.

## Rebuild

Use Python 3.10 or later from the repository root.

```sh
python ego2robot/studio15/site/build.py --docs docs
python -m http.server 8000 --directory docs
```

Open [the hand comparison](http://localhost:8000/#dexterity). For a particular task, use a link such as [the bottle in the workcell](http://localhost:8000/?hand=suz_011&view=wide#dexterity). Valid camera names are `ego`, `wide` and `close`. A [film chapter](http://localhost:8000/?chapter=68) opens at its start in seconds.

The script refreshes the hand section of the existing gallery, robot transfer text, film entry points and production measurements. It reads `hand/signals.csv`, `supplement.csv`, `usage.json` `conversion_stages.json` and `conversion_time.json`. The hand player uses bundled traces, so scrubbing and switching cameras do not need a telemetry request. The numbers show simulated normal loads in newtons, sampled every frame and displayed to two decimals. The meter spans 0 to 2.5 N.

## Playback

One click on an object starts its replay. Use the slider to pause at a precise frame, or jump to lift or release. The player holds all streams during buffering and resumes together. If one file fails to load, Retry requests the same frame again. Direct film links start muted when the browser requires a playback gesture for sound.

For the die and stapler the iiwa can obscure the grasp in the original view. Its Contact inset uses a synchronized close-up of the same trajectory. Toggle it to inspect the unmodified frame. The alternate approach link opens an independent diagnostic clip with a different base installation and reversed finger contacts. The main viewer and force traces retain the measured trial.
