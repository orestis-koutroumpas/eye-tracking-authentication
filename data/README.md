# Dataset

Eye-tracking recordings of credential entry, collected for the paper *Gaze-based Biometrics for Multifactor Authentication: Evaluating Impostor Rejection Under Limited Enrollment Data* (University of Patras).

## Collection

| | |
| --- | --- |
| Device | Pupil Labs Neon (head-worn), 200 Hz, gaze in scene-camera pixels |
| Task | Log in to a web form with a fixed username and password (identical for all participants) |
| Participants | 19 adults: 1 genuine user and 18 impostors |
| Attempts | 119 genuine (one 5-hour session) + 119 impostor (7 per impostor; 7 recordings lost to data loss) = 238 |
| Labels | genuine = 1, impostor = 0 |

The credentials were on a written note below the keyboard. Gaze samples directed at the note were removed: samples whose gaze y lies above both the 60th percentile of the recording's gaze y and 850 px. The remaining data describe credential entry only.

## Folder layout

```
data/
├── genuine/
│   └── genuine_<attempt>-<id>/              119 attempts of the genuine user
└── impostors/
    └── user_<k>/                            18 impostors (user_0 ... user_17)
        └── user_<k>_<attempt>-<id>/         up to 7 attempts each
```

`<attempt>` is the attempt number (in recording order) and `<id>` is a short recording identifier.

## Files per attempt

All timestamps are in nanoseconds relative to the start of the recording.

| File | One row per | Main columns |
| --- | --- | --- |
| `gaze.csv` | gaze sample (200 Hz) | `gaze x/y [px]`, `azimuth/elevation [deg]`, `fixation id`, `blink id` |
| `fixations.csv` | fixation | start/end, `duration [ms]`, `fixation x/y [px]`, `azimuth/elevation [deg]`, `dispersion [px]`, distance, angle and time from the previous fixation, `region` (`screen`/`keyboard`), `transition` (1 = region change), `threshold y [px]` |
| `saccades.csv` | saccade | start/end, `duration [ms]`, `amplitude [px]`, `amplitude [deg]`, `mean velocity [px/s]`, `peak velocity [px/s]`, `main sequence ratio`, `Q ratio` |
| `blinks.csv` | blink | start/end, `duration [ms]` |
| `3d_eye_states.csv` | eye-state sample | left/right `pupil diameter [mm]`, eyeball centre and optical axis, eyelid angles `[rad]` and apertures `[mm]`, `distance between pupils center [mm]` |
| `agg_session.csv` | attempt (1 row) | the 113 features used in the paper, plus `label` |

The events (fixations, saccades, blinks) come from the Pupil Labs detectors. The fixation region is assigned per recording by splitting fixation y into two clusters (k-means); fixations below the threshold are `keyboard`, above it `screen`.

The 113 features are median, skewness, kurtosis, coefficient of variation and median absolute deviation of the fixation, saccade, physiological and blink signals, plus rate and dwell-time features. `preprocess/features.py` computes them and the paper lists them in its feature table.

## Resampled copies

`data_resampled/<f>hz/` (f = 200, 100, 50, 30) has the same layout, with the streams downsampled and the events rebuilt by `downsample/resample_data.py`. `event_counts.csv` gives the number of fixations, saccades and blinks per recording at that rate.

## License

The data are released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license. You may share and adapt them for any purpose, provided you give appropriate credit. The code in this repository is under the MIT License.

## Privacy

Participants gave informed consent for the collection, storage and public release of these de-identified data, and the study was approved by the Research Ethics Committee of the University of Patras. Recordings contain no names or other direct identifiers, and no scene video. Eye movements are themselves person-specific, so the data are de-identified rather than fully anonymous. Do not attempt to re-identify participants.
