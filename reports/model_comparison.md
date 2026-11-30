# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train R2 % | Val R2 % | Gap pp | Train RMSE | Eligible | Status |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0.0547 | 0.2372 | 17.0972 | 77.52 | 72.77 | 4.75 | 5.4769 | Yes | eligible_but_below_r2_tolerance |
| Random Forest | 9.7682 | 2.5857 | 64.2058 | 81.82 | 75.45 | 6.37 | 4.9249 | Yes | finalist_runner_up |
| Extra Trees | 9.4008 | 1.4305 | 48.0012 | 82.54 | 75.93 | 6.61 | 4.8263 | Yes | finalist_runner_up |
| Gradient Boosting | 0.2319 | 2.6299 | 9.96 | 81.74 | 76.88 | 4.86 | 4.9359 | Yes | finalist_runner_up |
| Hist Gradient Boosting | 0.3378 | 1.0237 | 19.3644 | 82.68 | 77.08 | 5.59 | 4.8076 | Yes | champion |

**Champion:** Hist Gradient Boosting
