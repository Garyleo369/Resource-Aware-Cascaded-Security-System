# Advanced research tests

Run from repository root. Keep existing model unchanged, and keep participant data and results local.

1. `python -m research_tests.evaluate_cascade` uses research_tests/results/scored_typing.csv. Fixed-threshold replay, session boundaries reset smoothing, ideal label-oracle face outcomes by default. Already-inspected test data is exploratory. No timestamps, cooldown, warm-up or persistent locking. Not a live biometric benchmark.
2. `python -m research_tests.evaluate_recalibration` compares bounded score-only adaptation with fixed threshold. Needs 30 verified anomaly samples before adjustment; do not duplicate samples to force updates. This is not the exact live recalibrator. Both replay scripts accept --measured only if the CSV has paired cv_match (0/1) outcomes for every potentially challenged window.
3. Install psutil: `python -m pip install psutil`. Close the dashboard and other camera apps. Run smoke tests:
```powershell
python -m research_tests.benchmark_resources --mode ksd --seconds 30 --trial smoke
python -m research_tests.benchmark_resources --mode always_cv --seconds 30 --trial smoke
python -m research_tests.benchmark_resources --mode cascade --seconds 30 --trial smoke
```
Camera use requires consent. Use the same lighting, laptop power profile and background workload. For longer measurements use --seconds 600, three or more repetitions per mode, alternating order, unique alphanumeric trial IDs. Every-window CV baseline is not an always-open camera. Check actual window counts and elapsed duration before comparison. Resource samples measure the process; CV call duration is not exact camera-active duration. Face extraction only, no authentication decisions or energy measurement. The measured loop excludes CV initialization. No images or embeddings are saved by this script.

Outputs are JSON under research_tests/results/. Send aggregate results only. These tools are preliminary and require local execution validation; independent sessions, real face trials and timestamped full-policy validation remain necessary.
