# Gaze-based Biometrics for Multifactor Authentication

Code and data for the paper

> **Gaze-based Biometrics for Multifactor Authentication: Evaluating Impostor Rejection Under Limited Enrollment Data**
> O. Koutroumpas, I. Katoikos, C. A. Fidas — University of Patras. *Submitted to IEEE Access.*

The work started as a diploma thesis at the University of Patras (*"Study and Development of a Secure Authentication System Using Eye Tracking"*).

## Overview

Username–password login checks the credential, not the person who types it. This project tests whether **eye movements recorded while a user types the password** can serve as a **passive second factor**. The goal is to reject an impostor who already has the correct credentials, without adding a separate authentication task.

- **Threat model:** the impostor knows the valid username and password.
- **Stimulus:** typing the credentials itself, with no dedicated gaze task.
- **Focus:** how performance changes as **enrollment data become scarce**.

The study is a **single-subject feasibility study**. It characterizes one per-user verifier; it does not estimate performance across a population of users.

## Dataset

| | |
| --- | --- |
| Eye tracker | Pupil Labs Neon (head-worn), 200 Hz |
| Participants | 19 (1 genuine user, 18 impostors) |
| Attempts | 238 in total: 119 genuine + 119 impostor (7 per impostor, 7 lost to data loss) |
| Credentials | Fixed and shared by all participants |
| Features | 113 per attempt: fixation, saccade, physiological (pupil, eyelid, inter-pupil distance) and blink features, summarized with median, skewness, kurtosis, CV and MAD |

Gaze directed at the credential note placed below the keyboard is removed, so the features describe credential entry only. The data are de-identified and released with the participants' consent.

## Method

Authentication is treated as binary classification (genuine = 1, impostor = 0).

- **Pipeline:** `StandardScaler → RFE (Linear SVM ranker) → classifier`, tuned with a grouped inner cross-validation that minimizes the **EER**. The number of selected features (10/20/40/80) is one of the tuned hyperparameters.
- **Classifiers:** Logistic Regression, Linear SVM, RBF SVM, Random Forest and MLP.
- **Splits:** subject-independent on the impostor side, so test impostors are never seen in training. Every experiment is repeated over **100 seeds** and reported as mean [95% bootstrap CI].
- **Metrics:** EER (primary), FAR and FRR at the EER threshold, ROC AUC, and FAR @ FRR = 1%.
- **Setting A:** a 70/30 train/test split, used as the baseline.
- **Setting B:** the training fraction is reduced from 70% to 10%. At 30% and below, the training folds are augmented with Gaussian noise (3 copies per sample).

## Results (summary)

**Mean EER (%) over 100 seeds**, by training fraction. The 70% column is Setting A.

| Model | 70% | 50% | 30% | 15% | 10% |
| --- | --- | --- | --- | --- | --- |
| Linear SVM | **0.89** | 2.27 | 4.32 | 8.72 | 15.89 |
| Logistic Regression | 1.23 | 2.78 | 4.52 | 8.57 | 15.94 |
| MLP | 1.16 | 2.21 | 4.32 | 8.56 | 15.91 |
| RBF SVM | 1.21 | **2.04** | **3.14** | **4.22** | **6.82** |
| Random Forest | 2.52 | 3.87 | 5.35 | 9.11 | 13.74 |

- **Plenty of enrollment data:** at 70% training, every model has an EER of 0.89–2.52% and an AUC above 99.6%.
- **Scarce enrollment data:** the **RBF SVM** degrades most gracefully. It reaches an EER of **4.22%** with only 17 genuine training attempts (15%), while the linear models and the MLP are at about 8.6%.
- **Feature drift:** 56 of the 113 features change across the genuine user's attempts (OLS trend, Benjamini–Hochberg q < 0.05). After those features are removed, the RBF SVM still reaches an EER of 2.45% at 70% training and 6.59% at 15%. Authentication therefore does not rely only on features that change with practice.
- **Sampling rate:** resampling the recordings to 100, 50 and 30 Hz raises the EER moderately (+0.7 to 1.8 points for the RBF SVM at 30 Hz) and leaves the ranking of the models unchanged.

The full per-metric tables and the statistical tests are in the paper.

## Repository structure

```
data/                  per-attempt recordings (genuine/, impostors/user_*/), incl. agg_session.csv
data_resampled/        the same recordings resampled to 200/100/50/30 Hz
config/                params.yml (feature list), familiarity.yaml (drift screen), resample.yml
experiment/            web login interface + Flask server used to record with the Neon tracker
preprocess/            filtering, segmentation and feature extraction
preprocess_data.py     raw recordings -> per-attempt features (agg_session.csv)
setting_a.py           Setting A (70/30 baseline)
setting_b.py           Setting B (training-fraction sweep, with augmentation)
setting_b_no_augment.py  Setting B without augmentation (ablation)
familiarity/           temporal-drift screen and Wilcoxon baseline-vs-reduced test
downsample/            sampling-rate analysis (resampling, checks, tables)
utils/                 metrics, augmentation, plotting and summary tables
```

## Reproducing the results

Requirements: Python 3 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn` and `pyyaml`. The `experiment/` app also needs the packages in `experiment/requirements.txt`.

The processed per-attempt features (`agg_session.csv`) are already in `data/`, so the experiments can be run directly:

```bash
# Main experiments
python setting_a.py                     # Setting A
python setting_b.py                     # Setting B
python setting_b_no_augment.py          # augmentation ablation
python utils/summary_tables.py          # Markdown tables -> results/tables/

# Feature drift
python familiarity/familiarity_effect.py --data-root data/genuine --out results/familiarity
python setting_b.py --drift-reduced     # 57 drift-free features -> setting_b_fam_effect_*
python familiarity/wilcoxon_familiarity.py

# Sampling rate
python downsample/resample_data.py --src data --out data_resampled --freqs 200 100 50 30
python setting_b.py --data-dir data_resampled/50hz --tag _50hz   # repeat for each rate
python downsample/frequency_tables.py --freqs 200 100 50 30
```

By default all 113 features are used; `--drift-reduced` (in `setting_a.py` / `setting_b.py`) keeps only the features listed in `config/familiarity.yaml`. Each script also supports `--models`, `--seeds`, `--ratios` and `--tag`; run it with `--help` for details. Outputs are written to `results/`, which is not committed. To rebuild the features from raw exports, run `python preprocess_data.py --data_dir <raw_data_dir>`.

## Citation

If you use this code or data, please cite the paper (citation will be updated on publication) and the archived release:

```bibtex
@misc{koutroumpas2026eyetracking,
  author       = {Koutroumpas, Orestis},
  title        = {Passive Eye-Movement Biometrics for Credential-Entry Authentication Under Scarce Enrollment: A Single-Subject Feasibility Study},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.24628564}
}
```

## License

Released under the [MIT License](LICENSE).
