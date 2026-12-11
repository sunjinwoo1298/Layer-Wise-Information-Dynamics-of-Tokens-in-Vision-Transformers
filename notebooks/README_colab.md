# Running BLGM Experiments on Google Colab (GPU)

This guide explains how to run [BLGM_Final_Colab.ipynb](BLGM_Final_Colab.ipynb) end-to-end on a Google Colab GPU runtime (T4, L4, or A100).

---

## 1. Repository Setup

Choose one of two options in the `CONFIG` cell:

* **Option A — GitHub (`REPO_SOURCE = "github"`):**
  1. Push the `blgm` branch to your GitHub repository.
  2. Set `REPO_URL = "https://github.com/<your-user>/<your-repo>.git"` and `REPO_BRANCH = "blgm"`.
  3. *(For private repos, embed a fine-grained PAT in the URL or clone manually before Stage 0.)*
* **Option B — Google Drive Zip (`REPO_SOURCE = "drive_zip"`):**
  1. Zip the repository folder (including `blgm/`, `scripts/`, `tests/`, and optionally `third_party/ToMe/`).
  2. Upload it to Google Drive at `/MyDrive/blgm/repo.zip` (or update `REPO_ZIP_PATH`).

---

## 2. ImageNet-1k Validation Data Setup

Do **not** download ImageNet from unofficial mirrors. Choose one of three official sources in `CONFIG["DATA_SOURCE"]`:

* **Option 1 — `DATA_SOURCE = "drive_tar"` (Recommended for speed):**
  1. Upload `ILSVRC2012_img_val.tar` (50,000 validation JPEGs) to `/MyDrive/imagenet/ILSVRC2012_img_val.tar`.
  2. Upload `val_labels.txt` to `/MyDrive/imagenet/val_labels.txt`.
     * **Format:** 50,000 non-empty lines corresponding to the sorted `*.JPEG` filenames (`ILSVRC2012_val_00000001.JPEG` … `ILSVRC2012_val_00050000.JPEG`).
     * Each line may be either a single integer class index `0..999` (e.g. `65`) **or** `<filename> <0..999_index>` (e.g. `ILSVRC2012_val_00000001.JPEG 65`).
  3. Stage 1 automatically extracts the tar to Colab's fast local `/content/imagenet_val` SSD (not Drive).
* **Option 2 — `DATA_SOURCE = "drive_folder"`:**
  * Point `IMAGENET_VAL_PATH` to an `ImageFolder`-structured directory (`val/<class_dir>/*.JPEG`) on Google Drive.
* **Option 3 — `DATA_SOURCE = "hf"`:**
  * Request access to `ILSVRC/imagenet-1k` on Hugging Face and set `HF_TOKEN = "hf_..."`.

---

## 3. Running End-to-End

1. Open `notebooks/BLGM_Final_Colab.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or better).
3. Edit **only** the `CONFIG` cell:
   * For a fast end-to-end sanity check (< 30 min on T4): set `QUICK_MODE = True`.
   * For the full experiment (`deit_tiny_patch16_224` then `deit_small_patch16_224`): keep `QUICK_MODE = False` (set `N_EVAL = 10000` for a faster run or `45000` for the full split).
4. Click **Runtime → Run all**.

---

## 4. Resuming After a Disconnect

Every stage saves its artifacts and a completion marker under `OUT_DIR/.done/` on Google Drive (`MyDrive/blgm_results/`).
* If Colab disconnects, reconnect to a GPU runtime and click **Runtime → Run all** again.
* All completed stages automatically skip themselves; at most the currently running stage is repeated.
* To force a specific stage to recompute, add its name (e.g. `"stage4_lut"`, `"stage5_search"`, `"stage8_bench"`) to `CONFIG["FORCE_RERUN"]`.

---

## 5. Final Outputs in `OUT_DIR`

* `FINAL_REPORT.md` — Summary report with accuracy differences, 95% CIs, McNemar $p$-values, latency ratios, realized schedules, and automated claims table.
* `final_summary.csv` — Machine-readable table of all metrics and hardware/software metadata.
* `plots/*.png` — Accuracy vs. GFLOPs, accuracy vs. img/s, schedule heatmaps, $N_l$ curves, LUT scatter, and search trajectories.
