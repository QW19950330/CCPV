# CCPV R1 supporting information · 10 December 2026

These files match the manuscript’s numbered supporting items byte for byte. Download and unpack each ZIP in a separate directory. The SHA-256 list identifies this revision.

| File | Contents |
| --- | --- |
| S1 Appendix | Five plates of simulated movement, player coverage and endpoint variation. |
| S1 File | Seed-level benchmarks, figure source values, historical forecasting code and velocity-history controls. |
| S2 File | Earlier frozen reproduction bundle (identical to CCPV_revision_reproduction_v102.zip, previously published as release S7). |
| S3 File | Forecast and recorded-shot sensitivity analyses. |
| S4 File | Timing and matched-window reconstruction of score contrasts. |
| S5 File | Figure source tables, scripts and editable Figure 1. |
| S6 File | Recorded outcomes, intervention amplitude, readout validation and two-runner attribution. |
| S7 File | CV-residual forecasting, Metrica event eligibility and the stability of two-runner rankings. |

In an extracted S6 directory run `python -B verify_export.py`. In an extracted S7 directory run `python -B verify.py`. These checks use the bundled outputs. Training and analyses that read source tracking require the applicable provider data.

### Data access and attribution

* [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate) — broadcast clips and pitch coordinates. Obtain the source annotations from SoccerNet.
* [SkillCorner Open Data](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656) — Australian tracking, used for movement and intervention analyses. Credit SkillCorner and PySport. Retain the SkillCorner MIT notice (available inside S2 File).
* [German professional football data](https://doi.org/10.6084/m9.figshare.28196177.v1) — Bassek, Rein, Weber and Memmert; data owned by Deutsche Fußball Liga, collected by Sportec Solutions; CC BY 4.0.
* [Metrica Sports Sample Data](https://github.com/metrica-sports/sample-data) — external match-level validation. Obtain original tracking and events from Metrica Sports.
* [SoccerTrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2/tree/325bd4c57ee8e135ab652f3921d274526ada496b) — Japanese records require approved provider access.

Original author code is licensed under MIT; eligible author-owned documentation, weights and derived statistics are licensed under CC BY 4.0. Third-party material retains its applicable terms; see the repository’s release/THIRD_PARTY_NOTICES.md and the notices in the individual archives. This collection contains scripts, derived records and figures, not a mirror of the tracking datasets.

[CCPV repository](https://github.com/QW19950330/CCPV) · [December 2026 Zenodo archive](https://doi.org/10.5281/zenodo.25060133) · [Zenodo version collection](https://doi.org/10.5281/zenodo.24370616) · [November archive](https://doi.org/10.5281/zenodo.24380547)
