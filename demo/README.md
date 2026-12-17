# The demo set

Eight frames chosen to show the project's story in a live demo, and the record of why each one
is here.

## What it is

`demo_set.json` lists the frames. For each one it records the reason it was picked and, for
every restoration arm, what the detector did on that frame: how many annotated objects it
matched on the raw frame, how many on the arm's restored frame, how many objects were lost or
gained, and the change in per-image AP@0.5. Those numbers are copied from the failure-case table
of a finished Stage 3 run (`<stamp>_failure_cases/failure_cases_all.csv`), so every claim about a
frame is a number that run produced, not a description written by hand.

The set is chosen to cover both directions, one frame per arm per category:

- **where restoration cost the most** - the frame on which an arm lost the largest number of
  objects that the detector had matched on the raw frame;
- **where restoration gained objects back** - a frame on which an arm matched objects the raw
  frame did not;
- **where restoration changed nothing** - a busy frame on which an arm left every matched object
  alone, which is what "unchanged" looks like in the app;
- and a busy frame to fill the set, so the demo has at least one picture with many objects.

## Build it

The images are not in this repository. ExDark permits scholarly publication of results, not
redistribution of its photographs, so the frames stay on the machine that has the dataset and
`demo/images/` is git-ignored. Build the folder from a finished run:

```bash
python scripts/find_failure_cases.py --stage3-run outputs/runs/<stamp>_stage3
python scripts/make_demo_set.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

`make_demo_set.py` writes `demo/images/<image id>.jpg` and rewrites `demo/demo_set.json` with the
paths it copied. On a machine where the recorded frame paths do not exist, point it at the
converted test tree:

```bash
python scripts/make_demo_set.py --frames-root data/processed/exdark_yolo/images/test
```

It refuses rather than guessing: no failure-case table, or a frame that is on no disk it can see,
is reported by name and the rest of the set is still written.

## Show it

```bash
streamlit run app/streamlit_app.py
```

Then *Compare arms* for a frame from the converted test split, or *Upload a picture* for any file
from the laptop. Both pages draw the raw frame and each restored frame side by side with the
detector's boxes, report whether each arm improved, left unchanged or degraded that frame against
the raw one, and list the objects gained and lost with their confidences. The *Upload a picture*
page also shows the share of the three states across the whole evaluated set, per arm.

Two settings are worth knowing before a demo:

- **The confidence shown** starts at 0.25, the threshold the project's confusion matrices use.
  The detector itself always runs at the protocol's floor of 0.001, which is what mAP integrates;
  a box has to reach the shown value to be drawn and to enter the verdict, or the picture is a
  wall of 0.00 boxes.
- **The dataset-level shares** are read from the newest run directory that holds per-image
  records, and the page names the run it read. If that is the Protocol B remeasurement rather
  than the Protocol A Stage 3 run, the shares describe Protocol B.
