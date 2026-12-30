# Model card: DocuGuard 2.0

**What it is.** Three small networks trained from scratch on a CPU: a card finder, a layout finder, and `TamperNet` (about 0.23 million weights), which scores full-resolution tiles and draws an edit mask. A set of rule-based checks compares the printed card with its signed QR code.

**Intended use.** Learning, research and demonstration, on the fictional cards in this repository.

**Not for.** Real identity checks. It has never seen a real identity document. It must not be the only reason to refuse a person a service.

**Training data.** Synthetic only: 8 fictional card designs plus random layouts, invented names, and faces drawn from shapes. No real person or real document is included.

**How decisions are made**

| Decision | When |
|---|---|
| Reject | The QR signature is invalid, the printed text or photo contradicts the signed data, or the pixel score is above the level that 1% of genuine validation cards reach |
| Review by a person | Something could not be read, or the pixel score is above the level that 5% of genuine validation cards reach |
| Accept | Everything was read, everything matches, and the pixels look normal |

**Results.** See the README tables, which are generated from `reports/results.json`.

**Known weak points**

- A digit copied from the same photo carries matching noise and colour, so the pixel network often misses it. The signed data catches it.
- The signed-data checks work only on cards that carry this project's QR code. Without a readable code, the answer is "review".
- The signed photo is an 8x10 thumbnail. It catches a swapped face, not a subtle retouch.
- Drawn faces are simpler than real ones, so results on photo edits will not carry over directly.
- Printed-and-photographed fakes, screen photos and full AI-generated cards are outside the scope of the pixel network.
- The "neural network" text attack uses our own tiny painter. It is not a diffusion model. FantasyID, which contains real AI edits, is the right test for that: see `notebooks/fantasyid_kaggle.ipynb`.

**Privacy.** The API keeps uploads in memory only, writes nothing to disk and marks answers as not cacheable.
