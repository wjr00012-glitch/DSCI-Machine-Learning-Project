# DSCI Machine Learning Project

This folder organizes the three technical activities in the assignment:

1. MNIST handwritten digits
2. Audio classification and clustering (`barbie` vs `puppy`)
3. Neurophysiological data with MNE-Python

## Important before you submit

- Run the scripts on your own computer and keep the output plots/results.
- The audio script expects audio files in `audio/data/barbie/` and `audio/data/puppy/`.
  Put the assignment-provided audio files in the matching folders. Do not upload
  restricted/confidential data to public repositories.
- The MNE scripts may download public example data when first run. This can take time
  and requires internet access.
- Replace all `[ADD ...]` notes in `evidence/latex_report.tex` and add genuine screenshots.
- The GroupMe and Engage evidence must be screenshots of your own membership/access.
  This project cannot join services or create those screenshots for you.
- Do not claim that a task ran successfully until you have run it and checked the output.

## Setup

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Activate it:

Windows:
```bash
.venv\Scripts\activate
```

Mac/Linux:
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

If MNE installation fails, try installing it separately with:
`pip install mne`.

## Run the activities

From this project folder:

```bash
python mnist/mnist_project.py
python audio/audio_project.py
python neurophysiology/mne_overview.py
python neurophysiology/mne_strf.py
```

Each script saves plots and/or result files into its own `outputs` folder.

## Suggested GitHub contents

Commit source code, README, requirements, and non-sensitive screenshots/results.
Do not commit private, restricted, or confidential datasets. Add data folders to
`.gitignore` if your instructor or dataset owner requires that.

## Video recording checklist

Use `evidence/video_outline.md` as a speaking guide. Show the source code and the
actual output from your computer. Fill in the real accuracy scores and observations
after running the scripts.
