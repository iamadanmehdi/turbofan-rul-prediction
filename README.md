# Predicting Jet Engine Remaining Useful Life (RUL) with Machine Learning

A machine learning project that predicts how many operating cycles a jet engine has left before it fails, using its sensor readings. It also tests how well the model holds up when sensors are noisy or stop working.

**Author:** Syed Muhammad Adan Mehdi ([@iamadanmehdi](https://github.com/iamadanmehdi))

## Links

- YouTube demo: _add link_
- Medium article: https://medium.com/@adanmehdi62/i-built-a-model-that-predicts-how-long-a-jet-engine-has-left-then-broke-its-sensors-1e02b6840a1e
- DEV.to article: https://dev.to/adan_mehdi/predicting-jet-engine-life-with-a-decision-tree-fh7

## Problem Statement

Jet engines wear out with use. Maintaining them on a fixed schedule either replaces healthy parts too early or risks missing a failing one. If we can predict the **Remaining Useful Life (RUL)** of an engine, maintenance can be done at the right time. Real sensors are also imperfect, so a model that works on clean data may fail when readings are noisy or missing.

## Proposed Solution

Train models on NASA's turbofan degradation data to predict RUL, then test how much the error grows when the sensor data is damaged, and whether retraining on damaged copies of the data helps.

This is **supervised learning (regression)**. Every training engine runs until failure, so the true remaining life is known for every row: `RUL = last cycle of the engine - current cycle`.

## Key Features

- Loads and explores the NASA C-MAPSS FD001 data
- Calculates the RUL label for every training row (capped at 125 cycles)
- Removes sensors that never change (7 removed, 14 kept)
- Adds a 10-cycle rolling average of every sensor (28 features in total)
- Engine-wise train/validation split, so no engine appears in both groups
- Compares Linear Regression with a Decision Tree and tunes the tree's depth on validation data
- Evaluates on the official test set with RMSE, MAE and NASA's asymmetric scoring function
- Robustness experiment: simulated sensor noise and dead sensors, with and without retraining on damaged data
- Interactive Gradio demo

## Tools and Technologies

Python, Google Colab, Pandas, NumPy, scikit-learn, Matplotlib, Gradio

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set**, subset **FD001**, from the NASA Prognostics Data Repository.

- `train_FD001.txt`: 100 engines run until failure (20,631 rows)
- `test_FD001.txt`: 100 engines stopped before failure (13,096 rows)
- `RUL_FD001.txt`: the true remaining life of each test engine
- Each row has the engine number, cycle number, 3 operating settings and 21 sensor readings

The data is **simulated**, not recorded from real flights. The data files are not included in this repository. Download them from NASA (search "NASA Prognostics Data Repository turbofan engine degradation") and place `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` next to the notebook.

## Project Structure

```
.
├── Turbofan_RUL_Project.ipynb   # full pipeline: data, models, evaluation, robustness, demo
├── README.md
├── requirements.txt
└── images/                      # screenshots and result graphs
```

## Installation and Setup

The project is designed to run in Google Colab.

1. Open `Turbofan_RUL_Project.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Click **Connect**.
3. Drag `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into the Files panel on the left and wait until the upload finishes.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook Turbofan_RUL_Project.ipynb
```

and change the `data` path in the notebook to the folder that holds the three files.

## How to Run

Run the notebook cells from top to bottom:

1. Load the data and calculate RUL
2. Remove flat sensors and add rolling-average features
3. Split the training engines into training and validation groups
4. Train Linear Regression and Decision Trees of different depths
5. Evaluate on the official test engines
6. Run the robustness experiment
7. Launch the Gradio demo and open the public link it prints

## Results

### Validation (20 held-out training engines)

| Model | RMSE |
|---|---|
| Linear Regression | 21.37 |
| Decision Tree, depth 3 | 20.29 |
| **Decision Tree, depth 5** | **18.12** |
| Decision Tree, depth 8 | 19.13 |
| Decision Tree, depth 10 | 20.45 |
| Decision Tree, depth 15 | 23.64 |

Depth 5 was chosen. Deeper trees memorise the training engines and do worse on new ones (overfitting).

### Test (100 official test engines)

| Model | RMSE | MAE | NASA score |
|---|---|---|---|
| Linear Regression | 21.80 | 17.53 | **1576** |
| **Decision Tree (depth 5)** | **20.91** | **15.43** | 1868 |

Lower is better for every metric. The Decision Tree has the smaller average error, but a worse NASA score. NASA's score punishes overestimating the remaining life more than underestimating it, so a few large overestimates hurt it.

### Robustness (test RMSE in cycles)

| Damage | Trained on clean data | Trained with damaged copies |
|---|---|---|
| None | **20.91** | 21.80 |
| Noise 0.25 | **21.01** | 21.76 |
| Noise 0.5 | 22.25 | **21.59** |
| Noise 1.0 | 24.28 | **22.53** |
| 1 dead sensor | 22.86 | **21.81** |
| 2 dead sensors | 23.63 | **21.64** |
| 3 dead sensors | **23.07** | 24.00 |
| 4 dead sensors | 27.92 | **25.66** |

Noise is simulated as random values added to each sensor, scaled by the sensor's standard deviation. A dead sensor is simulated by replacing its readings with the training average. The damage is artificial and only used to study how the model reacts.

Findings:

- Damaged sensors make the error grow, up to about 28 cycles with 4 dead sensors.
- Retraining on damaged copies of the training data helps for moderate and heavy damage, but costs about 0.9 cycles on clean data.
- It does not win everywhere (for example at 3 dead sensors). The differences are small and the damage is random, so they should not be over-interpreted.

### Screenshots

Add your images to the `images/` folder and update the file names below.

![Predicted vs actual](images/predicted_vs_actual.png)
![Robustness graphs](images/robustness.png)
![Gradio demo](images/demo.png)
![Decision tree](images/tree.png)
![Feature importance](images/feature_importance.png)

## Limitations

- The data is simulated and covers only one operating condition and one fault type (FD001).
- RUL is capped at 125 cycles, so engines far from failure all look alike to the model.
- A single Decision Tree is simple and gives blocky predictions.
- The damage in the robustness test is random, so results vary between runs.
- This is a student project, not a safety-certified maintenance system.

## Future Improvements

- Try the other C-MAPSS subsets (FD002 to FD004), which have more operating conditions and fault types
- Try more models and compare them
- Tune the rolling-window size and the RUL cap
- Test more kinds of sensor failure

## License

Educational project. The dataset belongs to NASA.
