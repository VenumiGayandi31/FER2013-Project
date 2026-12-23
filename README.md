# FER2013 Facial Expression Recognition

Project workspace for exploring the FER2013 dataset, training and evaluating
CNN models, and running facial-expression inference.

## Project layout

- `notebooks/`: Dataset exploration, model experiments, and comparisons.
- `src/`: Dataset, model, training, evaluation, and inference modules.
- `results/`: Graphs, confusion matrices, and model comparisons.
- `models/`: Saved model files.

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```
# Contributions of the group members(3)
member 1 - 
Gunawardana Gunawardana -10967304 (Github-username-VenumiGayandi31)- Dataset exploration and developing CNN baseline .


# Task 2 – Model Improvement and Ablation Study

The four improvement strategies are tested against the Task 1 baseline under controlled
conditions. Each experiment changes **one** thing only. Everything else stays the same:
`BaselineCNN`, the same 80/20 split (seed 42), the same preprocessing, Adam with lr 0.001,
batch size 64, 20 epochs, and keeping the epoch with the best validation accuracy.

| Notebook | Strategy | Variants |
|---|---|---|
| `03_dropout.ipynb` | Dropout | FC 0.5 · conv 0.25 + FC 0.5 · conv 0.4 + FC 0.6 |
| `04_batch_normalization.ipynb` | Batch normalisation | after conv layers · after conv + FC layers |
| `05_weight_decay.ipynb` | Weight decay (AdamW) | 0.01 · 0.05 · 0.1 |
| `06_data_augmentation.ipynb` | Data augmentation | flip · flip + affine · flip + affine + random erasing |
| `07_model_comparison.ipynb` | Comparison | comparison table and graphs, combined model, leave-one-out ablation, best-model selection, one-time test evaluation, export |

Shared code: `src/experiments.py`. With default settings, `FERCNN()` is identical to `BaselineCNN`.

**How to run:** set `DATASET_PATH` in the first cell of each notebook, then run 03 → 04 → 05 → 06 → 07.
- The first run decodes the images once into `cache/`. After that, loading takes seconds.
- The baseline is re-trained once inside this pipeline (by whichever notebook runs first) and reused by the others.
- Finished runs are saved and skipped on re-run, so an interrupted notebook can simply be run again.

**Outputs:**
- `results/task2/*.json`: metrics and history for every run
- `results/task2/figures/`: all tables (.csv) and graphs (.png) for the report
- `models/task2/`: weights of every run
- `models/final_model/`: the selected model and `model_config.json`

**For Task 3:**
```python
import src.experiments as E
model, cfg = E.load_model_for_inference("models/final_model")
x = E.preprocess_face(gray_face_crop, cfg)          # uint8 grayscale face crop from OpenCV
probs = torch.softmax(model(x), 1)[0]               # confidence for each class
```
Note: `*.pt` files are git-ignored, so share `models/final_model/best_model.pt` with Member 3
directly (e.g. via Google Drive), or force-add it with `git add -f`.
