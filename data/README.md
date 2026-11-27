# Competition Data

The dataset (`soil-grain-size-from-photos.zip`) is hosted under [GitHub Releases](https://github.com/syahzman/MCTA-4364-MACHINE-VISION-/releases/download/v1.0-dataset/soil-grain-size-from-photos.zip) and originally sourced from the [Kaggle Competition Page](https://www.kaggle.com/competitions/soil-grain-size-from-photos/data). Place the extracted contents inside this `data/` directory before running the scripts (a single nested folder level is supported, as the baseline searches recursively).

| File / Folder | Description |
|---|---|
| `Training_labels_updated.csv` | 24 soil IDs with 11 laboratory grain-size percentages per soil |
| `ppm_updated.csv` | Camera models, native image resolutions, and pixels-per-millimetre (`ppm`) calibration |
| `sample_submission.csv` | Submission template containing test IDs, row order, and target columns |
| `Training-All_Photos_updated/` | 127 labelled soil training images (`.jpg`) |
| `Test_All_Photos/` | 35 test images across 10 soil samples (`.jpg`) |

**Source & License:** Lukas Leibold and Enrico Soranzo, *Predicting Soil Grain Size Distributions from Images* (Kaggle, 2026), GRID/BOKU — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (subject to the Kaggle competition [rules](https://www.kaggle.com/competitions/soil-grain-size-from-photos/rules)).
