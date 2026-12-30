# Version 1, kept on purpose

This is the first DocuGuard, unchanged. It reports 94% accuracy and that number reproduces, but it does not mean what it seems to mean. `python benchmarks/v1_failure.py` shows why, and the main README explains it.

Known problems, all fixed in version 2: every forged card carried a compression patch that genuine cards never had; genuine cards and their forged twins were split at random, so many pairs sit on both sides of the split; images were shrunk before analysis; the API looked for its weights in the wrong folder and wrote every heatmap to one shared file.
