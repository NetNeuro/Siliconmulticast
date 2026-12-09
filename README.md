# Current manuscript analysis

The package for the current manuscript is [Silicon_Multicast_Supplementary_Revised.zip](Silicon_Multicast_Supplementary_Revised.zip). Extract it and follow its README to regenerate the numerical outputs and nine figures from the pinned public measurements. Its manuscript tables contain values reported from those outputs. The scripts and documentation below describe the separate independent reconstruction and its selected checks.

# Obtaining the measurement data

The raw measurement archives are publicly available in the earlier Zenodo record https://doi.org/10.5281/zenodo.24637504. Download `Silicon_Multicast_Reproducibility.zip` from that record. Extract the two ZIP files in `Silicon_Multicast/data/raw/` to `data/raw/` inside this package. Do not unpack the two measurement ZIPs. Then follow the reproduction instructions below; `reproduce.py` verifies their SHA-256 hashes. The compact standalone reconstruction archive also includes the raw data.

# Silicon-photonic multicast data and numerical checks

## Scope and status

This package reconstructs major numerical analyses for the accompanying revised manuscript. The original source for the revised study was not supplied, so the programs here are independent reconstructions, not the original implementation. They reproduce the main comparisons and selected uncertainty, spatial, repeat-scan and queueing analyses. Figures 5 and 8 have been regenerated and inserted into the accompanying manuscript; three additional verification plots are included. The generation code for the remaining original manuscript figure panels and verification of every table entry are not available. Accordingly, this is not a complete reproduction of every manuscript result or figure.

The manuscript has been updated to report the newly reconstructed bootstrap and permutation estimates, using explicitly recorded seeds. The differences from earlier reported intervals reflect a rerun with documented resampling choices, not a demonstration that the earlier estimates were wrong. The accompanying numerical checks are spot checks; readers should not treat them as independent validation of the entire study.

## Contents

- `data/raw/IME_A4_2015_02.zip`: a measurement-only ZIP containing all 2,321 original A4 `.mat` measurement files, preserving member paths and bytes. Non-MAT source contents are omitted. SHA-256: `0cbebe9e00f84902e23c74730823791c805a3d92b47ffefca374087cb0211b07`.
- `data/raw/A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3.zip`: the original A1 archive. SHA-256: `fea99e2229aeb8098e0c83c9f65bcdcc442732cb18fe3dcfb972cc73eea133da`.
- `data/SOURCE_LICENSE.txt`: upstream MIT license. Source: Lukas Chrostowski's SiP-variability repository, commit `b96e26205358fef3215b9ea7316120d2fc388595`, https://github.com/lukasc-ubc/SiP-variability. The SHA-256 of the complete original A4 archive was `6a62e12e804f13de28a0c2f504242f2376b91cb838bf1855d8ae2768f3c0de47`. All 2,321 MAT members of the measurement-only archive were compared byte-for-byte using SHA-256 against the original source ZIP and matched.
- `src/`: adapted source from the earlier release plus independently reconstructed spectral-frontier, policy and verification programs. The reconstructed programs are not represented as the original code for the revised manuscript.
- `legacy_release/Silicon_Multicast_Project_Transfer.zip`: the supplied earlier project-transfer archive, unchanged. Its SHA-256 is `924ed7d2c341f65208e9cf8828a0c467c098c133373248f809fd097eeadeec47`. It does not itself contain the raw measurement ZIPs.
- `independent_checks/` and `tests/`: a separate, synthetic exact-cover checker and its independent enumeration tests.
- `results/independent_verification.csv` and `results/extended_verification.csv`: verification outcomes from the present reconstruction. `reproduce.py` regenerates this file.

## Reproduce the numerical checks

Use Python 3.12 with the exact packages in `requirements.txt`, at least 2 GB free disk space and a machine that can unpack ZIP files. From the extracted directory:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

This is an offline workflow once dependencies are installed. It verifies input hashes, extracts a 1520–1570 nm common grid, computes spectral eligibility, reconstructs one- to three-slot frontiers and selected policies, evaluates selected width sensitivities, and compares **59 main and 15 additional checks** with selected earlier reported values; one spatial permutation check uses a tolerance because it uses a separately specified seed. It regenerates the new confidence intervals, spatial-permutation summaries, selected queueing calculations and the plots in `figures/`. The scripts document the random seeds and procedures; `results/` includes the generated numerical outputs. No precomputed claim is used as input to calculate the reconstructed frontiers.

To test the independent toy example and exact set-cover implementation:

```sh
PYTHONPATH=independent_checks python -m unittest discover -s tests -v
python independent_checks/carrier_selection.py independent_checks/example_synthetic.csv --budget 0.3 --max-slots 2
```

On Windows PowerShell, set `$env:PYTHONPATH = 'independent_checks'` before the test command. The example data are synthetic and have no connection to the reported experiments.

## Earlier release and version differences

The earlier supplied pipeline was tested separately with the full original A1 and A4 archives and the pinned dependency versions. All 33 of its own numerical output hashes matched its own `expected_results.json`. That release uses a **1535–1563 nm** grid and evaluates the earlier paper. The current independent checks use **1520–1570 nm** as specified in the revised manuscript. The match of 33 earlier-release files should not be interpreted as validation of the new manuscript.

The source-file inventory finds 2,077 A4 primary-run files for 2,074 unique die/site pairs, with three duplicate-pair files; the A4 archive also includes 244 second-run files across four dies, of which the manuscript discusses 183 paired records on dies 2, 5 and 6. The A1 archive contains 371 non-resource-fork MAT files. Confirming the exact exclusions and pairing used in the new manuscript requires the revised study's original code or equivalent record-level audit.

## Limitations and next steps

The code that created the remaining original figure panels and the original exact bootstrap seeds were not available. A full audit requires reconstructing those panels, checking every table and verifying the fixed and paired population definitions. The results from this rerun use documented seeds and have been incorporated into the accompanying manuscript. The source measurements are observational; the study does not include new device fabrication or active-link validation.

## Verification notes

The `results/independent_verification.csv` and `results/extended_verification.csv` files record the 59 and 15 numerical comparisons, respectively. The die bootstrap uses 2,000 resamples and the empirical higher quantile; fanout-specific seeds and the separate spatial seed are recorded in `src/extended_reconstruction.py`. In the updated manuscript, the clustered up-to-three-slot 90% threshold has a reconstructed 95% interval of approximately 0.635–0.912 nm. The earlier manuscript reported a different interval; its original random seed and exact resampling settings were not supplied. The independently recalculated queueing outputs are in `results/reconstructed_queue.csv`.

The supplied Python and root files for the previous release were byte-identical to the contents of the earlier transfer archive. The earlier release is included solely to preserve provenance and should not be mistaken for the source of the subsequently revised study.

## Licensing

See `LICENSING.md` for licences and upstream attribution.
