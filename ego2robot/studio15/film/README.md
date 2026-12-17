# Ego2Robot: Generating Object-Centric Robot Demonstrations from Egocentric Videos with Astra

**Jianli Sun and Yonglin Tian**

Institute of Automation, Chinese Academy of Science

The 114-second cut pairs demonstrations with simulation at 1920 × 1080 and 30 frames per second. The 20 chapters include two mobile tasks, all five single-load Allegro transfers, and a matched failed grasp. The music is synthesized locally.

Run from the repository root with the dependencies in requirements.txt.

```sh
python ego2robot/studio15/film/cut.py --root . --out film_build
python ego2robot/studio15/film/verify.py --root . --out film_build
```

Use `--preview` to inspect stills, `--chapters 12 13` to render selected zero-based chapters, or `--assemble` to remux all previously rendered chapters. The output contains the MP4, captions, chapter metadata, source references and verification files. Fonts default to Helvetica Neue, Georgia and Andale Mono on macOS, with DejaVu fallbacks.

## Editorial map

- At 00:00 the human, source-view and workcell cuts show the same fruit transfer. The next shot overlays the wrist projection on the registered view.
- At 00:10 shared tray and staggered packing motions show gripper contact. The screw cap, drawer, eraser, bore tool and whisk follow. The board plot samples the simulated normal force. YouCook2 appears through the simulated tool and workcell views.
- At 00:50 the Project Aria route and Humyn Labs pickup use their original 15 Hz clocks with speed factors on screen. The mobile pickup chapter cuts between the three placements and two travel intervals. The JSON lists inclusive source-frame ranges.
- At 01:03 the Panda and KUKA iiwa 14 transfer the bottle. At 01:08 the five Allegro shots pair the source and the registered robot view with a cut from contact detail to the full workcell and back. All views use the same robot timestamp. The three contact bars read the simulated index, middle and thumb forces in newtons every 32nd physics tick.
- At 01:39 a Panda and Allegro hand attempt the same die pickup with and without preload. The counts pool five tasks on each of two arms. At 01:44 the comparison card reports median image error, the kinematic feasibility test for two Allegro installations and strict passes in the inference and disturbance studies.
- At 01:50 the workcell view of the tray accompanies the dataset size, both authors, their affiliation and the project address.

The verifier checks the title and credits in the MP4 metadata and captions, decodes the film, checks its audio and caption clocks, compares sampled panels against their media files, and validates the contact displays against the released force arrays. Source and license credits are listed in [credits.html](../../../docs/credits.html).
