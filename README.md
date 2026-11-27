# Predicting soil grain-size distributions from photographs

MCTA 4364 Machine Vision · Semester 1, 2026/2027 · Track 1 (Kaggle)

| Group | Full name | Matric number |
|---|---|---|
| Representative / Member A | [NUR SYAHZMAN AZIQ BIN MOHD SHAHMADI] | [2310037] |
| Member B | [AHMAD SYAHMI WAJDI BIN AHMAD SHURKI] | [2310663] |

Kaggle team: **[SYAHZMAN & SYAHMI]**

## Task and data

Estimate the percentage of a soil sample’s mass finer than each of 11 particle diameters from 0.002 to 200 mm. Each row combines all photographs of one physical sample. The supplied archive has 24 labelled soils (127 photos) and 10 hidden-test soils (35 photos). Labels are continuous, cumulative percentages. The training images come from three Android phone models and the test images from two iPhones.

[Competition](https://www.kaggle.com/competitions/soil-grain-size-from-photos) · [Dataset, attribution and folder layout](data/README.md) · [Competition metric](https://www.kaggle.com/competitions/soil-grain-size-from-photos/overview/evaluation)

## Reproduce on Windows

Tested on Python 3.12. Open PowerShell **inside the extracted repository folder**, where this README and `requirements.txt` are visible. In File Explorer, click the address bar, type `powershell`, and press Enter.

1. Extract the competition dataset ZIP under `data/`. The small GitHub package contains the code and results. The large competition ZIP contains the input photos.
2. Run:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe src/soil_grain_solution.py --data-dir data --output results/submission.csv
   ```

   If your installed interpreter is Python 3.13, you can use `py -3.13 -m venv .venv` for the first line. The measured run used 3.12. If the Windows Python launcher is unavailable and `python --version` reports 3.12, use `python -m venv .venv` for the first line. These commands call the virtual-environment interpreter directly, so PowerShell script activation is unnecessary. On macOS/Linux use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.
3. At the end the program reports **89.8889** for the training-fold mean, **39.6459** for the adjusted image model and **22/24** soils improved. The final all-data fit selects 12 principal components and Ridge alpha 0.1. Small floating-point differences can occur across platforms.

| Path | Purpose |
|---|---|
| `src/soil_grain_solution.py` | Load files, group photos by soil, extract features, run nested validation, and predict the hidden test set |
| `src/make_figures.py` | Recreate training, pipeline and held-out case figures |
| `data/README.md` | Input filenames, source and licence |
| `results/submission.csv` | Adjusted model’s 10 test curves for Kaggle |
| `results/validation_predictions.csv` | Laboratory, reference and image predictions for every held-out soil |
| `results/validation_summary.csv` | Per-soil EMD, number of views and outer-fold tuning choices |
| `results/nominal/validation_summary.csv` | Original crop comparison on the same outer folds |
| `figures/` | Figures used in the progress report |
| `requirements.txt`, `requirements-figures.txt` | Tested model and optional plotting dependencies |

## Pipeline

1. Read the phone and exact soil ID from each filename. Apply the camera calibration at the stored JPEG dimensions. Effective pixels/mm = native pixels/mm × stored long edge / native long edge.
2. Crop a central 100 mm square and resize to 192 × 192. Extract 50 colour and texture descriptors per photograph: RGB summaries, grey histogram and quantiles, high-pass responses, gradients, Fourier energy and entropy.
3. Concatenate the mean and standard deviation of those features across a soil’s photos and the log of one plus the view count. This gives 101 features per soil. No data augmentation was applied.
4. Fit standardization, principal component analysis (PCA) and multi-output Ridge regression. Clip predictions to 0–100, apply a running maximum across diameters and set the 200 mm value to 100.

## Validation and results

Each outer fold holds out one complete soil (23 train, 1 validation). In each outer training set, inner folds (22 train, 1 validation) select among 2, 3, 5, 8 or 12 principal components and alpha 0.1, 1, 10 or 100. Standardization, PCA and Ridge are fitted again within each training fold. After validation, all 24 labels are used to tune and fit the model for the 10 test IDs.

| Model | Mean log-weighted EMD ↓ | MAE, percentage points ↓ | Soils beating the reference |
|---|---:|---:|---:|
| Training-fold mean curve | 89.8889 | 16.34 | Reference |
| Image features, nominal camera calibration | 42.2368 | 7.68 | 21/24 |
| Image features, resolution-adjusted calibration | 39.6459 | 7.21 | 22/24 |

EMD sums absolute percentage differences at the left edge of the 10 intervals, weighted by the change in log10 diameter, then averages over soils. MAE averages all 11 outputs, including the fixed endpoint. All values above are local. The Android-to-iPhone change is outside the scope of these training folds.

For the nominal comparison, use a separate output directory:

```powershell
.\.venv\Scripts\python.exe src/soil_grain_solution.py --data-dir data --crop-mode nominal --output results/nominal/submission.csv
```

To regenerate the figures after running the adjusted model:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-figures.txt
.\.venv\Scripts\python.exe src/make_figures.py --data-dir data --results results --figures figures
```

## Sources and AI assistance

- Data, photos and target curves: Lukas Leibold and Enrico Soranzo, *Predicting Soil Grain Size Distributions from Images*, Kaggle, 2026. The data licence is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure crops and resizing are adaptations. [Kaggle data](https://www.kaggle.com/competitions/soil-grain-size-from-photos/data)
- Competition metric: E. Soranzo, *GRID Deliverable 10.2*, section 4. [GRID report](https://grid.boku.ac.at/deliverables/260121_D10_2_Kaggle_competition_results_HA.pdf)
- Library implementations: [Pillow](https://pillow.readthedocs.io/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), and [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html).
- Independent public project notes also identify the resized training images. We checked the stored image dimensions against the calibration CSV and reproduced both crop variants on this archive. [Resolution note](https://github.com/vitalclick/Predicting-Soil-Grain-Size)
- The initial image descriptors, pooling and Ridge baseline came from the group’s AI-assisted starter files. OpenAI ChatGPT also assisted with checking scale, revising the implementation, running validation and preparing the report and figures. Model weights are learned from the supplied training soils.
