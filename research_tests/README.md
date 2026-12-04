# Research tests (desktop prototype)
Run from repository root in your existing virtual environment. Install requirements.txt. These are preliminary research tools, not a certification. Do not commit participant data, images, profiles or results. Timing features and pseudonyms remain sensitive; obtain consent and university ethics approval as applicable, keep local access restricted and define a deletion date.

## 1. Threshold calibration
Use the same enrolled owner model throughout. Collect new sessions not used for training. Label owner 0, other consenting participant 1. Use distinct sessions for calibration and test, ideally different impostor participants. Do not tune on test data.
```powershell
python -m research_tests.collect_participant_data --participant P01 --session C01 --label 0 --split calibration
python -m research_tests.collect_participant_data --participant P02 --session C02 --label 1 --split calibration
python -m research_tests.collect_participant_data --participant P01 --session T01 --label 0 --split test
python -m research_tests.collect_participant_data --participant P03 --session T02 --label 1 --split test
python -m research_tests.calibrate_threshold
```
Focused typing box captures timing only; no raw text saved. Offline fixed-threshold experiment does not measure deployed temporal smoothing or adaptation. Threshold chosen by approximate equal error criterion on calibration only; verify security requirements before deploying.

## 2. Face trials
Enrol owner using existing dashboard before testing. Never replace profile during trials.
```powershell
python -m research_tests.evaluate_biometrics --participant P01 --session F01 --label 0
python -m research_tests.evaluate_biometrics --participant P02 --session F02 --label 1
python -m research_tests.generate_report
python -m unittest research_tests.test_robustness
```
Report includes failed capture trials; no snapshot or embedding is saved by these scripts. Inspect errors separately. Repeat across conditions and participants. Unit tests are software checks, not real biometric accuracy.

## Remaining validation
Resource and adaptive policy experiments require separate matched workloads and verified replay traces; no results are claimed here. Keep raw datasets local, share aggregate outputs only. Use independent participant/session-level evaluation and uncertainty intervals in the paper. Existing application and legacy experiment scripts are not modified.
