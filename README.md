# DocuGuard

[![CI](https://github.com/iamrohitkumaryadav9/DocuGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/iamrohitkumaryadav9/DocuGuard/actions/workflows/ci.yml)

Finds edited ID cards from a photo. It checks two things: **do the pixels look edited**, and **does the printed card agree with its signed QR code**. Then it answers *accept*, *review by a person*, or *reject*, and says why.

Every card, name and face here is fictional.

![Three checked cards: genuine, one digit changed, photo swapped](reports/examples.jpg)

## Why there is a version 2

My first model scored **94% accuracy and 0.990 AUC**. Then I re-saved the genuine test cards as ordinary JPEGs:

<!-- v1 -->
| Change to the photo | Genuine cards wrongly flagged by v1 |
|---|---|
| Unchanged | 1.7% |
| JPEG quality 90 | 100.0% |
| JPEG quality 75 | 100.0% |
| 20% brighter | 100.0% |
| Rotated 2 degrees | 100.0% |
<!-- /v1 -->

The model had not learned forgery. My own data generator stamped a compression patch on every forged card and never on a genuine one, and the model learned the patch. The proof is the same photo swap with and without that patch:

<!-- patch -->
| The same 300 photo swaps | Caught by v1 |
|---|---|
| With the compression patch | 95.7% |
| Without it | 1.3% |
<!-- /patch -->

So I threw away the dataset, not just the model. The old version is kept in [`legacy_v1/`](legacy_v1/), and `python benchmarks/v1_failure.py` reproduces the failure.

![Genuine cards wrongly flagged, version 1 against version 2](reports/v1_vs_v2.png)

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Find the card<br/>and its fields]
    B --> C[Cut full-resolution tiles<br/>from the original photo]
    C --> D[TamperNet:<br/>score and edit mask]
    B --> E[Straighten, read text,<br/>decode the QR]
    E --> F[Signature, text, photo,<br/>check digit, dates]
    D --> G{Decision}
    F --> G
    G --> H[Accept / Review / Reject<br/>with reasons]
```

- **Pixels are never resized before inspection.** Shrinking an image wipes out the noise pattern that gives an edit away. Straightening is used only for reading text.
- **Edits happen after the photo is taken**, as a real forger would work. Whatever traces remain are the ones the edit leaves.
- **Genuine and forged photos go through the same steps** (camera, second save, harmless local changes, messaging-app compression) with the same probabilities.
- **Training tiles come in pairs.** Each field appears once edited and once untouched under identical conditions, so the edit is the only difference.
- **Some edits leave no trace in the pixels.** The QR code holds the holder's details and a small photo, signed with Ed25519. A forger can change the print but cannot sign a new code. Aadhaar's Secure QR uses the same idea. The format here is my own.

## Results

Error names follow ISO/IEC 30107-3. **APCER** is the share of forged cards missed. **BPCER** is the share of genuine cards wrongly flagged. **EER** is where the two are equal. Thresholds were chosen on validation cards and then frozen.

### Pixel network alone

<!-- pixels -->
| Test set | AUC (3 seeds) | EER | BPCER | APCER | Worst-attack APCER | v1 design retrained, AUC |
|---|---|---|---|---|---|---|
| Known designs | 0.894 ± 0.005 | 18.6% | 6.2% | 26.0% | 65.6% | 0.481 |
| New designs | 0.887 ± 0.003 | 18.6% | 6.0% | 25.3% | 82.4% | 0.514 |
| New attack type | 0.701 ± 0.007 | 36.1% | 5.7% | 75.0% | 75.0% | 0.494 |
<!-- /pixels -->

"New designs" are three card designs with layouts and fonts that were never used in training or development. "New attack type" is text repainted by a small neural network, also never trained on. The last column is the v1 network design trained on this harder data: it learns nothing, because the evidence is gone once the image is shrunk. When a card is forged, the highest-scoring field is the edited one 83% of the time on known designs.

### The full system

<!-- decisions -->
| Test set | Checks used | Genuine: accept | review | reject | Forged: accept | review | reject |
|---|---|---|---|---|---|---|---|
| Known designs | Pixels only | 93.8% | 5.5% | 0.8% | 26.0% | 16.5% | 57.5% |
| Known designs | Signed data only | 99.0% | 1.0% | 0.0% | 10.0% | 17.8% | 72.2% |
| Known designs | **Both** | 92.8% | 6.5% | 0.8% | 0.0% | 4.5% | 95.5% |
| New designs | Pixels only | 94.0% | 3.3% | 2.7% | 25.3% | 16.7% | 58.0% |
| New designs | Signed data only | 97.0% | 1.3% | 1.7% | 7.7% | 17.0% | 75.3% |
| New designs | **Both** | 91.0% | 4.7% | 4.3% | 0.0% | 5.0% | 95.0% |
| New attack type | Pixels only | 94.3% | 4.7% | 1.0% | 75.0% | 13.0% | 12.0% |
| New attack type | Signed data only | 99.0% | 0.7% | 0.3% | 0.0% | 11.0% | 89.0% |
| New attack type | **Both** | 93.3% | 5.3% | 1.3% | 0.0% | 8.0% | 92.0% |
<!-- /decisions -->

None of the 1,000 forged test cards was accepted. That is a result about these attacks, not a promise: with 1,000 cards, the true rate could still be about 0.3%, and most of the protection comes from the signed QR code.

### By type of edit

<!-- attacks -->
| Attack | Missed by pixels, known designs | Missed by pixels, new designs | Accepted by the full system, known designs |
|---|---|---|---|
| Field pasted from another card | 38.9% | 15.7% | 0.0% |
| Field erased and retyped | 25.0% | 25.5% | 0.0% |
| One digit redrawn | 23.4% | 19.6% | 0.0% |
| One digit copied from the same photo | 65.6% | 82.4% | 0.0% |
| Photo replaced | 1.6% | 4.2% | 0.0% |
| Face blended into the photo | 0.0% | 2.1% | 0.0% |
| Text repainted by a neural network (never trained on) | 75.0% | not tested | 0.0% |
<!-- /attacks -->

![Forged cards that get through, by type of edit](reports/missed_by_attack.png)

### After ordinary changes to the photo

First 200 identities of the known-design test set. The limits are not re-tuned for each change.

<!-- robust -->
| Change to the photo | AUC | BPCER | APCER | Genuine rejected by the full system | Forged accepted by the full system |
|---|---|---|---|---|---|
| Unchanged | 0.906 | 8.5% | 24.5% | 1.0% | 0.0% |
| JPEG quality 90 | 0.884 | 8.5% | 26.5% | 2.0% | 0.0% |
| JPEG quality 75 | 0.893 | 8.5% | 26.0% | 3.5% | 0.0% |
| JPEG quality 50 | 0.824 | 15.5% | 29.0% | 4.0% | 0.0% |
| Resized to 70%, quality 75 | 0.761 | 13.0% | 50.0% | 1.5% | 0.5% |
| 20% brighter | 0.877 | 7.0% | 29.5% | 1.5% | 0.0% |
| 20% darker | 0.907 | 10.0% | 24.5% | 1.5% | 0.0% |
| Blurred (sigma 1) | 0.635 | 3.0% | 80.5% | 0.0% | 1.5% |
| Rotated 3 degrees | 0.881 | 5.5% | 32.5% | 0.0% | 0.0% |
<!-- /robust -->

### Is it cheating again?

The question version 1 failed. Both numbers should be close to 0.5, which means "no better than guessing".

<!-- audit -->
| Test | AUC |
|---|---|
| Guess the label from file size, noise level, brightness and compression | 0.564 |
| TamperNet's score on untouched fields: forged cards against genuine cards | 0.502 |
<!-- /audit -->

## Limits

- **The data is synthetic.** The faces are drawings and the photos are simulated. These numbers do not predict results on real documents.
- **The signed-data results depend on my own QR code.** On a card without one, only the pixel network helps, and the system answers "review".
- **Blur beats the pixel network.** It then misses 80% of forged cards. Digits copied from the same photo and neural repainting also get past it most of the time. The signed data catches these, which is why the system has both.
- **Text reading causes some wrong rejections.** On the new designs, five genuine cards were rejected because the reader merged two columns or read "OCT" as "0CT". I found this in the final test, so I left it as it is instead of tuning on test data.
- **The final test was run twice.** The first run was stopped partway because the pixel score was much weaker than in training. The cause was a rounding difference between training and normal use. It was found and fixed using validation cards, and `tests/test_nets.py` now guards against it.
- **Not yet tested on public data.** [`notebooks/fantasyid_kaggle.ipynb`](notebooks/fantasyid_kaggle.ipynb) runs the network on [FantasyID](https://zenodo.org/records/17063366), a public set with real prints, real cameras and AI edits. Its results will be added here, whatever they are.
- Printed fakes, photos of screens and fully AI-generated cards are not covered.

More in the [model card](MODEL_CARD.md).

## Run it

Python 3.10 or newer, on Windows, macOS or Linux. The trained weights are included.

```bash
git clone https://github.com/iamrohitkumaryadav9/DocuGuard
cd DocuGuard
pip install -e ".[dev]"
uvicorn docuguard.api:app --port 8000     # then open http://localhost:8000
pytest
```

Or with Docker: `docker build -t docuguard . && docker run -p 8000:8000 docuguard`

```bash
curl -F file=@demo/samples/digit_edit.jpg "http://localhost:8000/verify"
```

### Rebuild everything

No GPU and no downloads are needed. Expect a few hours on a two-core machine.

```bash
python -m docuguard.dataset --out data            # 7,200 photos
python -m docuguard.train card --data data        # finds the card
python -m docuguard.train layout --data data      # finds its fields
python -m docuguard.train tamper --seed 0 --data data    # repeat with --seed 1 and 2
python benchmarks/v1_failure.py
python benchmarks/v1_design_retrained.py --data data
python -m docuguard.evaluate --data data
python benchmarks/make_samples.py
python benchmarks/make_report.py                  # fills the tables above
```

## Code map

| Path | What it does |
|---|---|
| `docuguard/issuer.py` | Records, check digits, signed QR code |
| `docuguard/templates.py`, `render.py` | 14 fictional card designs and how they are drawn |
| `docuguard/capture.py`, `attacks.py` | Camera simulation, and seven kinds of edit |
| `docuguard/dataset.py`, `train.py` | Data with twin-safe splits, and training |
| `docuguard/nets.py`, `pipeline.py`, `logic.py` | Networks, the full process, the signed-data checks |
| `docuguard/evaluate.py`, `metrics.py` | All tests and error rates |
| `docuguard/api.py`, `demo/` | Web service and demo page |
| `benchmarks/`, `notebooks/` | v1 failure, baselines, FantasyID |

## Licence

MIT for the code. The fonts in `docuguard/assets/fonts` keep their own free licences, included next to them.
