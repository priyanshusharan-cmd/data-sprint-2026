<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Data Sprint 2.0, NLP track: Hindi and Hinglish intent classification. 2nd place. Public macro-F1 0.86786, 287.4M parameters, about 19 ms on a laptop CPU."/>
</p>

<p align="center">
  <a href="#the-certificate">Certificate</a> ·
  <a href="#the-problem">Problem</a> ·
  <a href="#the-model">Model</a> ·
  <a href="#every-submission">Every submission</a> ·
  <a href="#what-we-learned">Lessons</a> ·
  <a href="#reproduce-v007">Reproduce</a> ·
  <a href="#run-the-demo">Demo</a> ·
  <a href="#repository-layout">Layout</a>
</p>

<p align="center">
  <a href="https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v007"><img src="https://img.shields.io/badge/final_model-v007-C8401A?style=flat-square&labelColor=1A1A1A" alt="final model v007"/></a>
  <a href="https://www.kaggle.com/competitions/anveshan-data-sprint-2-nlp"><img src="https://img.shields.io/badge/kaggle-anveshan--data--sprint--2--nlp-6B6760?style=flat-square&labelColor=1A1A1A" alt="Kaggle competition"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6B6760?style=flat-square&labelColor=1A1A1A" alt="MIT license"/></a>
</p>

We are **Priyanshu Sharan** ([@priyanshusharan-cmd](https://github.com/priyanshusharan-cmd)) and **Abdul Khadar D Jamadar, "Arsh"** ([@arsh1255](https://github.com/arsh1255)). This repository holds everything we built for the NLP track of **DATA SPRINT 2.0**, run by Anveshan at NIE, Karnataka, from 23 to 25 November 2026. We finished **2nd**.

It contains the code, every submission we made, the notebook judges used to rebuild our final model, and the offline demo we presented.

## The certificate

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/certificate-2nd-place.png" width="100%" alt="Certificate of Achievement presented to Priyanshu Sharan for securing 2nd Place in DATA SPRINT 2.0, organised by Anveshan, 23 to 25 November 2026"/>
      <br/><sub><b>Priyanshu Sharan</b> · <a href="assets/certificate-2nd-place.pdf">PDF</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/certificate-2nd-place-arsh.png" width="100%" alt="Certificate of Achievement presented to Abdul Khadar D Jamadar for securing 2nd Place in DATA SPRINT 2.0, organised by Anveshan, 23 to 25 November 2026"/>
      <br/><sub><b>Abdul Khadar D Jamadar (Arsh)</b> · <a href="assets/certificate-2nd-place-arsh.pdf">PDF</a></sub>
    </td>
  </tr>
</table>

<p align="center"><sub>Certificates of Achievement, 2nd Place, DATA SPRINT 2.0 · verifiable through the QR code on each certificate</sub></p>

<table align="center">
  <tr>
    <td align="center" width="200">
      <a href="https://github.com/priyanshusharan-cmd"><img src="https://github.com/priyanshusharan-cmd.png?size=200" width="96" alt=""/><br/><b>Priyanshu Sharan</b></a><br/>
      <sub>@priyanshusharan-cmd</sub>
    </td>
    <td align="center" width="200">
      <a href="https://github.com/arsh1255"><img src="https://github.com/arsh1255.png?size=200" width="96" alt=""/><br/><b>Abdul Khadar D Jamadar</b></a><br/>
      <sub>Arsh · @arsh1255</sub>
    </td>
  </tr>
</table>

## The problem

Map each voice-assistant query to one of 55 intents, or to **class 55, out of scope**.

| | |
|---|---|
| Data | 16,936 labelled training queries, 4,912 test queries (974 public, 3,938 private) |
| Metric | unweighted macro-F1, so every one of the 56 classes counts equally |
| Hard limit | **300M parameters** at inference, summed across every model in an ensemble |
| Final score | 40% private leaderboard + 60% live demo (Hinglish robustness, class-55 fallback, < 50 ms per query, code check, reproducible training notebook) |

The catch was visible in the first hour of analysis: train and test are not written the same way.

<p align="center">
  <img src="assets/script-flip.svg" width="100%" alt="Train is 61% Devanagari, 33% Roman, 6% mixed. Test is 33% Devanagari, 64% Roman, 3% mixed. A model fit on Devanagari only scores 0.06 macro-F1 on Roman rows; with romanized copies it scores 0.89."/>
</p>

Test queries are also more casual than train. They contain fillers like *bhai*, *yaar* and *please*, more English words and digits, and they sit further from their nearest training neighbour (mean similarity 0.58, against 0.73 within train). Every design choice below follows from that shift.

## The model

<p align="center">
  <img src="assets/pipeline.svg" width="100%" alt="The v007 pipeline: query, normalize, then HingRoBERTa-mixed and a character TF-IDF with LinearSVC in parallel, averaged 50/50, then a decision rule that picks an intent or class 55. 287,378,288 of 300,000,000 parameters."/>
</p>

**Normalization and augmentation** (`src/normalize.py`, `src/augment.py`). A Devanagari-to-Latin transliterator writes in the dataset's own spelling style (aa/ee/oo, schwa deletion). A phonetic key folds spelling variants such as *chahoonga* and *chahunga* together. During training, rows are rewritten the way test rows look: romanized, with fillers added, number words turned into digits and ASR-style noise. All of this is hand-written rules. No generated sentences and no LLM were used for data or labels.

**Character TF-IDF + LinearSVC** (9,291,576 parameters). Char 2–5-grams on the cleaned text and on the phonetic key, plus word 1–2-grams on the key, trained on each row and two augmented views. A single temperature (4.5) fitted on out-of-fold log-loss turns SVM margins into probabilities. 5-fold macro-F1 0.886 on its own.

**HingRoBERTa-mixed, fine-tuned** (278,086,712 parameters). [`l3cube-pune/hing-roberta-mixed`](https://huggingface.co/l3cube-pune/hing-roberta-mixed) (CC-BY-4.0) was pretrained on code-mixed Hinglish in both scripts, which is much closer to the test than MuRIL's Indian-language web text. It beat MuRIL on all five folds (0.893 against 0.886). Training setup: mean pooling with a linear head, multi-sample dropout, square-root inverse class weights, label smoothing 0.05, layer-wise LR decay 0.95, cosine schedule, fp16, lr 5e-5 for 10 epochs, with 60% of rows swapped for an augmented view every epoch.

**Blend and decision rule.** The two probability vectors are averaged 50/50; every other weighting scored lower. Per-class log-probability biases, tuned on out-of-fold predictions and shrunk by half, are added before the argmax. Below a confidence threshold τ the query falls back to class 55. On out-of-fold data τ came out at 0, so in practice the 249 labelled out-of-scope examples carry the fallback.

**Size and speed.** One encoder and one SVM: 278,086,712 + 9,291,576 = **287,378,288** parameters, checked with the organisers' own assertion. Averaging five fold models would have been 1.19B, so it was never used for a submission. In the demo, ONNX Runtime on six performance cores answers in about **19 ms** median end to end, with identical answers to PyTorch.

## Every submission

<p align="center">
  <img src="assets/leaderboard.svg" width="100%" alt="Public leaderboard score of every upload in order. v007 at 0.86786 was never beaten; the public leader on 24 November had 0.87040."/>
</p>

Every file we produced is frozen in [`submissions/`](submissions), recorded in [`submissions/registry.csv`](submissions/registry.csv) with the commit that built it, and has its own git tag and [GitHub release](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases). **Validation** is 5-fold out-of-fold macro-F1 on all 16,936 training rows. The **practice exam** is the same score on the 4,234 training rows that look most like the test (`src/testlike.py`).

| version | model | params | validation | practice exam | public | outcome |
|---|---|--:|:-:|:-:|:-:|---|
| v000 | organiser baseline: char TF-IDF + LinearSVC | — | — | — | 0.52000 | reference |
| [v001](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v001) | char TF-IDF + LinearSVC, no augmentation | 9.3M | 0.8733 | — | — | not uploaded |
| [v002](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v002) | TF-IDF + Hinglish augmentation + phonetic key | 9.3M | 0.8859 | 0.8724\* | 0.81230 | kept |
| [v003](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v003) | MuRIL, fold 0, learning rate 6e-5 | 237.6M | 0.8846\* | 0.8831\* | 0.81917 | kept |
| [v004](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v004) | MuRIL fold 0 + TF-IDF, 0.4 / 0.6 | 246.9M | 0.9115\* | — | — | not uploaded |
| [v005](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v005) | full-data MuRIL + TF-IDF, 50/50 | 246.9M | 0.9150 | 0.9086 | 0.84464 | kept |
| [v006](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v006) | v005 + nearest-neighbour vote | 246.9M | 0.9171 | 0.9116 | — | not uploaded: changed 16 rows |
| **[v007](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v007)** | **full-data HingRoBERTa + TF-IDF, 50/50** | **287.4M** | **0.9169** | **0.9191** | **0.86786** | **best · final pick 1 · demo model** |
| v007-R | v007 + trimmed MuRIL, routed when unsure | 298.9M | 0.9197 | 0.9237 | 0.85605 | dropped (no file kept) |
| [v008](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v008) | trimmed HingRoBERTa + trimmed MuRIL + TF-IDF | 299.5M | 0.9210 | 0.9226 | 0.85792 | dropped |
| **[v009](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v009)** | **domain-adapted HingRoBERTa + TF-IDF** | **287.4M** | **0.9105\*** | **0.9060\*** | **0.86359** | **final pick 2** |
| [v010](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v010) | two trimmed HingRoBERTas + TF-IDF, 1/1/1 | 299.5M | 0.9083\* | 0.9122\* | 0.86215 | dropped |
| [v011](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v011) | two trimmed HingRoBERTas + TF-IDF, ¼/¼/½ | 299.5M | — | — | — | not uploaded: no slots left |
| [v012](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v012) | v007 with a geometric instead of arithmetic blend | 287.4M | — | — | 0.86267 | dropped |
| [v013](https://github.com/priyanshusharan-cmd/data-sprint-2026/releases/tag/sub-v013) | v007 + out-of-scope fallback below confidence 0.25 | 287.4M | 0.9154 | 0.9200 | 0.86578 | dropped |

<sub>\* fold 0 only. For comparison, v007 on fold 0 with the same decision rule scores 0.9089 validation / 0.9000 practice exam. v007-R was uploaded once on 24 Nov, but its file was not kept, so it has no tag. Ten uploads in total, five per day.</sub>

**Final picks: v007 and v009.** v013 scored higher on public than v009, but it differs from v007 on only 65 test rows. If v007 underperformed on the private 80%, v013 would too. v009 differs on 285 rows, so it is a genuinely different second chance at the same size.

<details>
<summary><b>What each step changed, and why</b></summary>
<br/>

| step | change | why | effect |
|---|---|---|---|
| v002 | rule-based Hinglish augmentation + phonetic key | the baseline never saw Roman Hinglish | public 0.520 → 0.812 |
| v003 | MuRIL with learning rate 3e-5 → 6e-5, layer decay 0.95, 10 epochs | default settings stalled at 0.738, under-trained | 0.819 |
| v005 | full-data MuRIL averaged with TF-IDF | the two models make different mistakes | 0.845 |
| v007 | HingRoBERTa-mixed replaces MuRIL | 1,178 of 1,390 validation errors had no close wording in train; HingRoBERTa already knows casual Hinglish | **0.868**, rank 1 when submitted |
| v007-R, v008 | add MuRIL back as a third model, vocabulary-trimmed to fit | +0.003–0.004 locally | lost ~0.01 on public both times |
| v009 | domain-adaptive pretraining: 6 more epochs of masked-word training on our own query text, then the v007 recipe | learned faster (fold 0, epoch 0: 0.751 vs 0.679) | 0.864 |
| v010, v011 | both HingRoBERTas, trimmed, with TF-IDF | best fold-0 practice exam of the project | 0.862 |
| v012 | geometric blend | stops one over-confident model outvoting the other | 0.863 |
| v013 | send low-confidence answers to class 55 | the test has 3.7× more low-confidence rows than OOF | 0.866 |

**Vocabulary trimming.** HingRoBERTa's 250,002-token vocabulary costs 192M parameters, but our data uses about 10,000 tokens. We kept Latin, Devanagari and digit tokens plus every token seen in train, test or augmented train, which shrank HingRoBERTa to 145–151M and MuRIL to 139.7M with bit-identical outputs (`tools/trim_vocab.py`). That is what made the 299.5M multi-encoder candidates possible.

**Also tried and dropped:** pseudo-labelling (its apparent gain was a leak and vanished once the teacher could not see validation rows); a third linear model in the 12.6M spare parameters (lower practice exam on every weight); 14-epoch training (worse on one of two folds); heavier weight on HingRoBERTa (every split below 50/50 scored lower); int8 quantisation (no speed-up, changed 15% of answers).

The full record, with every number, is in [`docs/JOURNEY.md`](docs/JOURNEY.md) and [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md).
</details>

## What we learned

- **Measure on rows that look like the test.** Plain cross-validation over-estimated the leaderboard by about 0.06. The practice exam ranked every upload up to v007 correctly and predicted v005 within 0.004.
- **Leak-check every free gain.** Pseudo-labelling looked like +0.004 until the teacher model could no longer see the validation rows.
- **Compare like with like.** Same rows, same decision rule, all folds. Comparing a ruled blend against an unruled one made v010 look better than it was, and let v009 pass a gate it should have failed.
- **Local proxies stop working near the top.** After v007, six candidates looked better locally and every one lost 0.002–0.012 on public. Gains that small are below the noise of 974 public rows.
- **Keep the simplest model that holds up.** One encoder plus one linear model stayed best through every experiment, rebuilds bit-for-bit, and runs in about 19 ms.

## Reproduce v007

[`kaggle/reproduce_v007.ipynb`](kaggle/reproduce_v007.ipynb) is one self-contained Kaggle notebook. Turn on GPU and Internet, attach the competition data and choose Run All; it takes about 20 minutes on a T4. It embeds the exact source files, retrains TF-IDF and HingRoBERTa from `train.csv`, applies the frozen 5-fold-tuned rule, writes `submission.csv`, asserts the 300M cap and reports agreement with our v007 file.

A verification run on 24 Nov produced a `submission.csv` **100.00% identical** to the submitted v007, with identical training losses epoch by epoch (seed 42). After changing code, regenerate the notebook with:

```bash
python tools/build_repro_notebook.py
```

## Run the demo

The demo runs the exact v007 pipeline offline on a laptop CPU, with a Gradio front end.

1. Clone this repo.
2. Get `dataspint_model_bundle_v007.zip` (1.2 GB, shared privately inside the team) and unzip it into the repo root. It creates `runs/hing_full/` (HingRoBERTa weights, tokenizer, offline config) and `runs/tfidf_aug/full/` (the TF-IDF model).
3. Install, with Python 3.10 or newer:

   <details>
   <summary>macOS / Linux</summary>

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt -r requirements-demo.txt
   ```
   </details>

   <details>
   <summary>Windows</summary>

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python.exe -m pip install -r requirements-demo.txt
   ```
   </details>

4. Check the model. It must print `reproduces v007_final-hingfull+tfidf.csv: 100.0000% identical` and 287,378,288 params:

   ```bash
   python src/infer.py --check
   ```

5. Start the demo, then open http://127.0.0.1:7860. Fonts load from the internet; the model itself runs offline.

   ```bash
   python app/demo.py
   ```

## Repository layout

| path | what |
|---|---|
| `data/` | competition CSVs, the practice-exam rows (`testlike.csv`) and pseudo-label experiments |
| `analysis/` | train vs test analysis, class keyword dump, augmentation experiment, model scan, spare-parameter study |
| `src/normalize.py` | Devanagari → Latin (from our Amazon ML Challenge 2026 pipeline) + Hinglish phonetic folding |
| `src/augment.py` | rule-based, test-style augmentation: dataset-style romanizer, fillers, number → digit, ASR noise |
| `src/baseline.py` | TF-IDF + LinearSVC (`--aug`, `--save_run` writes 5-fold + full-data outputs) |
| `src/postprocess.py`, `src/assemble.py` | blend runs, tune the class-55 threshold and per-class biases on OOF, assert the cap, write the submission |
| `src/testlike.py` | the practice exam: an adversarial classifier picks the training rows that look most like the test |
| `src/subtrack.py` | submission registry: validates, versions and tags every file (`submissions/registry.csv`) |
| `src/infer.py`, `app/demo.py` | the v007 pipeline on CPU with ONNX Runtime, and the Gradio demo |
| `src/eval_backbone.py` | fold-0 gate for trying a new encoder against v007 |
| `kaggle/train.py` | GPU fine-tuning, 5-fold or `--full`, resumable; `--init_from` starts from a local checkpoint |
| `kaggle/mlm_pretrain.py` | domain-adaptive masked-LM pretraining on the task text (v009) |
| `kaggle/*.ipynb`, `kaggle/cli_runner/` | Kaggle runners, the DAPT pilot and **`reproduce_v007.ipynb`** for judges |
| `tools/` | vocabulary trimming, fold-0 gate, notebook builders |
| `submissions/` | every submission file, its tuning metadata and the registry |
| `docs/` | [`JOURNEY`](docs/JOURNEY.md) (every experiment), [`WRITEUP`](docs/WRITEUP.md) (two pages), [`DEFENSE`](docs/DEFENSE.md) (demo script + Q&A), [`IMPROVEMENTS`](docs/IMPROVEMENTS.md), [`DAPT_PILOT`](docs/DAPT_PILOT.md), [`HANDOFF`](docs/HANDOFF.md), [`PLAN`](docs/PLAN.md) |
| `assets/` | the README graphics and both 2nd-place certificates |

## Rules we kept to

- Only the provided `train.csv` and `test.csv`. No external datasets, no Amazon MASSIVE or SLURP, no test-label lookup and no hand labelling.
- No commercial LLM APIs for inference, labels or synthetic data. Augmentation is deterministic code.
- Open-licensed weights only: HingRoBERTa-mixed (CC-BY-4.0) in the final model; MuRIL (Apache-2.0) in experiments.
- Every submitted ensemble stays at or under 300,000,000 parameters, asserted in code.

---

<p align="center"><sub>Priyanshu Sharan &amp; Arsh · DATA SPRINT 2.0, Anveshan · November 2026 · <a href="LICENSE">MIT</a></sub></p>
