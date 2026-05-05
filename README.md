# TML 2026 — Task 1: Membership Inference Attack

This repo contains our submission for the Trustworthy Machine Learning 2026
Task 1. The attack predicts, for each sample in `priv.pt`, whether it was a
member of the target ResNet-18's training set.

## Reproducing the leaderboard submission

1. Install dependencies:
   pip install torch torchvision pandas numpy requests

2. Place the four assignment files alongside the scripts:
   pub.pt priv.pt model.pt task_template.py

3. Generate the submission CSV:
   python attack.py

4. python submit.py

## Files

- `attack.py` — main attack script. Combines logit-scaled confidence,
  loss gap under Gaussian noise, and loss gap under flip augmentations
  via rank averaging. Picks the best signal by validating TPR@5%FPR on
  the public set, then scores `priv.pt`.
- `lira_full.py` — full LiRA with 16 shadow ResNet-18 models trained on
  random halves of the public set; per-sample IN/OUT Gaussian calibration.
- `submit.py` — POSTs `submission.csv` to the leaderboard endpoint.
- `mia.sub`, `lira.sub`, `run_lira.sh` — Condor submit files for the SIC HPC
  cluster (Saarland University).
