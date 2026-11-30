# **PRODUCTION DATA DISTRIBUTION HEALTHY**

### Monitoring Summary
- **Evaluation Timestamp:** `2026-11-30T05:05:58.222925+00:00`
- **Drifted Features:** **0 of 10** (0.0%)
- **Dataset Drift Threshold:** `50.0%`
- **Reference Training Samples:** `16000`
- **Production Inference Samples:** `200`

### Statistical Drift Tests (Kolmogorov-Smirnov & Chi-Square)
| Feature | Test | Status | p-value | Statistic | Summary |
|---|---|---|---|---|---|
| `passenger_count` | `ks_2samp` | OK | `0.9582` | `0.0354` | `ref=1.31 vs prod=1.22` |
| `trip_distance` | `ks_2samp` | OK | `0.6654` | `0.0509` | `ref=3.08 vs prod=3.19` |
| `pickup_hour` | `ks_2samp` | OK | `0.5040` | `0.0578` | `ref=14.33 vs prod=13.97` |
| `is_weekend` | `ks_2samp` | OK | `0.5695` | `0.0549` | `ref=0.26 vs prod=0.20` |
| `vendor_id` | `chi2` | OK | `0.8396` | `0.3498` | `top ref='2' vs prod='2'` |
| `ratecode_id` | `chi2` | OK | `0.6133` | `3.5667` | `top ref='1' vs prod='1'` |
| `store_and_fwd_flag` | `chi2` | OK | `0.7899` | `0.4718` | `top ref='N' vs prod='N'` |
| `pu_location_id` | `chi2` | OK | `0.9667` | `162.1992` | `top ref='161' vs prod='236'` |
| `do_location_id` | `chi2` | OK | `0.8310` | `199.8789` | `top ref='236' vs prod='161'` |
| `time_period` | `chi2` | OK | `0.2785` | `3.8471` | `top ref='afternoon' vs prod='evening'` |

---
### Action & Continuous Training Status
**No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance.
