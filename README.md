# From Words to Worlds — Text-to-Image Generation with Transformers + Diffusion

IE 7615 Deep Learning for AI · Generative Project

We build a text-to-image pipeline that conditions **Stable Diffusion 1.5** on **CLIP ViT-L/14** text embeddings,
then study how guidance scale, sampling steps and noise schedulers affect image quality (FID, IS) and
prompt alignment (CLIP score). Dataset: **MS-COCO 2017 val** (5,000 images, ~25,000 captions).

**Final report:** [`report/From_Words_to_Worlds_IEEE_Report.pdf`](report/From_Words_to_Worlds_IEEE_Report.pdf) ·
**Live demo:** [`notebooks/07_live_demo.ipynb`](notebooks/07_live_demo.ipynb) (Gradio UI on a free Colab T4)

```
caption ──► CLIP tokenizer ──► CLIP text encoder ──► (77 × 768) embedding
                                                          │ cross-attention
random noise ──► U-Net denoising (N steps, guidance w) ◄──┘
                         │
                         ▼
                    VAE decoder ──► 512 × 512 image
```

## Repository structure

```
Generative_Project_DeepLearning/
├── notebooks/
│   ├── 01_data_and_embeddings.ipynb     # download, clean, preprocess, CLIP embeddings
│   ├── 02_baseline_samples.ipynb        # 5 prompt→image test runs + guidance preview
│   ├── 03_milestone2_generation.ipynb   # M2: explicit denoising loop, guidance + noise-schedule sweeps
│   ├── 04_milestone3_evaluation.ipynb   # M3: FID, IS, CLIP; guidance, sampler and embedding sensitivity
│   ├── 05_m3_model_comparison.ipynb     # M3: SD 1.5 vs SD 2.1-base on the same prompts and seeds
│   ├── 06_m3_sample_size.ipynb          # M3: is 100 generated / 5,000 real enough? FID/KID vs N, paired intervals
│   ├── 07_live_demo.ipynb               # M4: Gradio live demo (best of 4 by CLIP, guidance 1 · 7.5 · 15)
│   └── extra/
│       └── COCO_2017_Milestone_1.ipynb  # Colab (T4) run with 5 handwritten prompts
├── report/              # M4: final IEEE report (PDF)
├── src/
│   ├── config.py        # all paths, model IDs and default settings
│   ├── data.py          # caption cleaning, pairing, image resize/crop
│   ├── embeddings.py    # CLIP text/image encoder, retrieval check
│   ├── generate.py      # Stable Diffusion pipeline, schedulers, run logging
│   ├── denoise.py       # explicit denoising loop: CLIP → U-Net → CFG → scheduler → VAE
│   ├── sweeps.py        # M2 sweeps, generation log, CLIP score, figures
│   └── sample_size.py   # M3: FID/KID/IS from cached Inception features, real-image floor, paired bootstrap
├── scripts/
│   └── download_coco.sh # COCO val2017 images + captions
├── outputs/milestone1/  # M1: exported 5k caption pairs (CSV/JSONL) + 5 sample CLIP embeddings
│   └── samples/         # baseline images + JSON logs, guidance preview
│       ├── handwritten/   # 5 handwritten prompts (seeds 2027–2031) + handwritten_log.json
│       └── teammate_run/  # handwritten-prompt images (seeds 2027–2031) + test_runs.csv
├── outputs/milestone2/  # M2: 150 images, generation_log.csv, summary.csv, run_info.json, figures/
├── outputs/milestone3/  # M3: metrics.csv, per_image.csv, sensitivity plots and galleries
│   ├── model_comparison/ # SD 1.5 vs SD 2.1-base: metrics, paired CLIP test, figures, 12 samples per model
│   └── sample_size/      # notebook 06: real-image floor, FID/KID vs N, disjoint caption sets, paired intervals
├── Data/                # downloaded + processed data (git-ignored)
└── requirements.txt
```

## Setup

**Google Colab (recommended, free T4 GPU)**
1. Open a notebook from `notebooks/` in Colab and set *Runtime → GPU*.
2. Edit `REPO_URL` in the first cell, then run all cells. The first cell clones the repo and installs requirements.

**Local (NVIDIA GPU, ~8 GB VRAM)**
```bash
git clone https://github.com/HiralR2931/Generative_Project_DeepLearning.git
cd Generative_Project_DeepLearning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_coco.sh
jupyter lab
```

## How to run (Milestone 1)

| Step | Notebook | Output |
|---|---|---|
| 1. Data + embeddings | `01_data_and_embeddings.ipynb` | `Data/processed/pairs_*.json`, `images_512/`, `clip_text_*.pt` |
| 2. Baseline samples | `02_baseline_samples.ipynb` | `outputs/milestone1/samples/baseline_*.png`, `baseline_log.json`, `guidance_preview.png` |
| Extra: handwritten prompts | `extra/COCO_2017_Milestone_1.ipynb` | `outputs/milestone1/samples/teammate_run/prompt_*.png`, `test_runs.csv` |

Run steps 1 and 2 in order; notebook 02 reads the embeddings cached by notebook 01. All randomness uses `SEED = 42` (see `src/config.py`). The extra notebook is self-contained and uses seeds 2027–2031.

## How to run (Milestone 2)

| Step | Notebook | Output |
|---|---|---|
| Integration check, baseline, guidance + noise-schedule sweeps, CLIP score | `03_milestone2_generation.ipynb` | `outputs/milestone2/images/`, `generation_log.csv`, `summary.csv`, `run_info.json`, `figures/` |

Open the notebook in Colab, set *Runtime → T4 GPU* and run all cells (about 30–40 minutes for ≈150 images). It is self-contained: no COCO download is needed, because the 10 prompts are the 5 COCO captions in `outputs/milestone1/samples/baseline_log.json` and the 5 handwritten prompts in `src/config.py` (seeds 42–46 and 2027–2031). All sweep values are in the `[settings]` cell; the last cell downloads `milestone2_outputs.zip` (unzip it into `outputs/`).

- **Integration:** `src/denoise.py` writes the denoising loop out by hand (CLIP → U-Net cross-attention → classifier-free guidance → scheduler → VAE) and reproduces the pipeline's image exactly (mean pixel difference 0.00 / 255).
- **Sweeps** (one setting changed at a time from DPM-Solver++, 30 steps, w = 7.5): guidance w = 1, 3, 5, 7.5, 10, 15, 20; sampler DDPM, DDIM, PNDM, DPM++; timestep spacing leading, linspace, trailing; steps 10, 25, 30, 50.
- **Results:** generation log, figures and observations are in notebook §6–§8. Images match only on the same device: CPU and CUDA generators draw different noise.

## How to run (Milestone 3)

| Step | Notebook | Output |
|---|---|---|
| FID, IS, CLIP; guidance, sampler and embedding sensitivity; qualitative review | `04_milestone3_evaluation.ipynb` | `outputs/milestone3/metrics.csv`, `per_image.csv`, `qualitative_review_formal_100.csv`, plots, galleries |
| Model comparison: SD 1.5 vs SD 2.1-base | `05_m3_model_comparison.ipynb` | `outputs/milestone3/model_comparison/` |
| Sample size: is 100 generated / 5,000 real enough? | `06_m3_sample_size.ipynb` | `outputs/milestone3/sample_size/` |

All three notebooks use the same 100 COCO captions (`outputs/milestone3/prompts.csv`, one seed per caption: 42–141) and the same 5,000 real COCO images as the FID reference; notebook 06 adds 400 more baseline captions (`sample_size/prompts_baseline.csv`, seeds 42–541). Open in Colab with *Runtime → T4 GPU* and run all; notebook 05 takes about 30–40 minutes and downloads `m3_model_comparison_results.zip` (unzip into `outputs/milestone3/model_comparison/`). Notebook 06 takes about 80 minutes, saves images and features to Google Drive so a disconnected run can resume, and downloads `m3_sample_size_results.zip` (unzip into `outputs/milestone3/sample_size/`).

**Model comparison** (DPM++, 30 steps, w = 7.5, 512 × 512, 100 images per model):

| Model | Text encoder | FID ↓ | IS ↑ | CLIP ↑ | s / image | Blank |
|---|---|---|---|---|---|---|
| SD 1.5 | CLIP ViT-L/14 | **179.08** | 6.54 | 25.94 | 5.33 | 1 |
| SD 2.1-base | OpenCLIP ViT-H/14 | 180.92 | **6.70** | **26.28** | **4.98** | 0 |

- **Reproducibility:** the SD 1.5 run reproduces notebook 04's baseline (`g_7.5`) exactly for FID (179.081) and CLIP (25.942); IS differs slightly (6.54 vs 6.47) because IS splits are randomly shuffled.
- **The two models are close.** SD 1.5 has a slightly lower FID; SD 2.1-base has a slightly higher IS and CLIP and is about 7% faster.
- **Paired CLIP:** SD 2.1-base wins on 51 of 100 captions; the mean difference is +0.33 with a 95% bootstrap interval of [−0.18, +0.88], which includes zero, so neither model is better at prompt alignment on this sample.
- **Caveats:** CLIP score uses ViT-L/14, which is SD 1.5's own text encoder and may favour it slightly. SD 2.1-base ships without a safety checker, so its 0 blank images reflect the pipeline, not image quality. 100 images per model gives a biased FID, so small FID gaps are not meaningful.
- SD 2.1-base is loaded from `sd2-community/stable-diffusion-2-1-base`, a mirror of `stabilityai/stable-diffusion-2-1-base`, which is no longer available on Hugging Face.

**Sample size** (notebook 06; same captions, seeds and settings as notebook 04, which it reproduces to three decimals):

| N images | FID of real COCO images (floor) | FID of SD 1.5 baseline | KID × 10³ real | KID × 10³ baseline |
|---|---|---|---|---|
| 100 | 180.0 ± 4.4 | 178.8 ± 2.9 | 0.0 ± 0.5 | 4.7 ± 0.9 |
| 500 | 72.9 ± 0.7 | 80.8 | 0.0 ± 0.1 | 5.1 |

- **At N = 100, FID is mostly small-sample bias.** 100 real images held out from the 5,000 get the same FID as the generated baseline, so absolute FID values here cannot be compared with published ones. KID, which is unbiased, separates generated from real images at every N.
- **Which differences are real.** FID moves 177.4–185.3 across five disjoint sets of 100 captions for the same model. Paired bootstrap intervals over captions confirm only w = 1 (+22.6 [+11.6, +33.6]) and mean-token (+256.8) as FID differences; all other notebook 04 FID gaps (0.6–4.8) are within noise (±7.6). Paired CLIP intervals resolve differences of about 0.5 (results in `sample_size/nb04_differences.csv`).
- **IS is capped by the split size:** 10 splits of 10 images cannot exceed 10; the same 100 images give 22.7 as one split.

## Milestone 4: final report and live demo

**Final report:** [`report/From_Words_to_Worlds_IEEE_Report.pdf`](report/From_Words_to_Worlds_IEEE_Report.pdf) (IEEE format, 7 pages).
Table I lists every evaluation score, Figs. 2–3 show the guidance sweep and the curated gallery (with failure cases),
and Section VI covers the ethical considerations. Main findings:

- **Baseline** (DPM-Solver++, 30 steps, w = 7.5): FID 179.1, KID × 10³ 5.07, IS 6.47 and CLIP 25.94 (real COCO pairs: 25.4). It is the only setting rated 8/8 by the rubric.
- **Guidance is necessary but saturates:** w = 1 costs 22.6 FID and 3.56 CLIP points; w ≥ 10 adds at most 0.6 CLIP points while images become oversaturated.
- **Per-token text embeddings are essential:** averaging the 77 token states (mean-token) gives FID 435.9 and CLIP 14.24.
- **The samplers and SD 2.1-base are statistically tied** with the baseline.
- **At 100 images FID is mostly small-sample bias,** so the report adds KID, paired bootstrap intervals and a real-image floor.

**Live demo:**

| Step | Notebook | Output |
|---|---|---|
| Live demo UI (Gradio) | `07_live_demo.ipynb` | a public `gradio.live` link; nothing is saved |

Open the notebook in Colab, set *Runtime → T4 GPU* and run all (about 5 minutes: install, model loading and a warm-up run).
Cell 3 prints a `https://….gradio.live` link; open it in a new tab and keep the Colab tab open, because the link stops working
when the runtime stops. The notebook is self-contained: it installs its own library versions (diffusers ≥ 0.39,
transformers 5, Gradio 6) instead of `requirements.txt` and needs no COCO data.

- **Generate best match:** the baseline settings (SD 1.5, DPM-Solver++, 30 steps, w = 7.5, 512 × 512) on four consecutive seeds (42–45 by default). Each image is scored with CLIP ViT-L/14, as in Milestone 3, and the highest-scoring one is shown. Four images take about 17 s on a T4.
- **Guidance 1 · 7.5 · 15:** the same prompt and seed with only w changed (plain Milestone 3 settings, no negative prompt), to show alignment rising and realism falling.
- **Settings:** number of candidates (1–4), w (1–20), seed, and a negative prompt with a detail phrase (on by default).
- **Example prompts:** prompts that work well, and known weak spots (counting, written text, left/right, unusual combinations).
- Demo scores are not directly comparable with Table I: the best of four is optimistic, and the negative prompt changes the images. For one plain baseline image, set Candidates to 1 and untick the negative prompt.

## Data processing

- **Captions:** whitespace cleaned, captions under 5 words dropped, duplicates removed. One random caption per image is the prompt; all captions are kept as references.
- **Images:** converted to RGB, short side resized to 512, center-cropped to 512×512, normalised to [-1, 1] for the VAE.
- **Embeddings:** CLIP ViT-L/14 per-token hidden states (77×768, fp16) for the 1k subset and pooled 768-d features for all 5k.

## Milestones

- [x] **M1 — Setup & data (weeks 1–2):** repo, preprocessing, text→embedding notebook, 5 sample runs, proposal
- [x] **M2 — Model integration (weeks 3–4):** guidance + scheduler + steps sweeps, early samples
- [x] **M3 — Evaluation (week 5):** FID, IS, CLIP score, sensitivity plots, SD 1.5 vs SD 2.1-base comparison
- [x] **M4 — Final (Dec 13):** IEEE report (`report/`), curated gallery (report Fig. 3), slides, Gradio live demo (`notebooks/07_live_demo.ipynb`)


## Data and model licenses

- COCO annotations: CC BY 4.0; images follow the Flickr terms of use. Data is not redistributed in this repo.
- Stable Diffusion 1.5: CreativeML OpenRAIL-M license. The built-in safety checker is left enabled.
- Stable Diffusion 2.1-base: CreativeML OpenRAIL++-M license. It has no built-in safety checker.
