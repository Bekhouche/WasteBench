# WasteBench

[![arXiv](https://img.shields.io/badge/arXiv-2611.39536-b31b1b.svg)](https://arxiv.org/abs/2611.39536)

Code of WasteBench, a cross-domain benchmark for waste detection: six public datasets under one two-level taxonomy (Level 0: waste; Level 1: plastic, paper/cardboard, metal, glass, other), fixed splits, and five evaluation settings:

| Setting | Question |
|---|---|
| S1 in-domain | train and test on the same dataset |
| S2 cross-domain | a S1 model tested on every other dataset |
| S3 leave-one-domain-out | train on five datasets, test on the sixth |
| S4 zero-shot | open-vocabulary detectors and VLMs, no training |
| S5 few-shot | fine-tune on k = 10, 50, 100 target images |

plus efficiency (latency, memory, power) and a failure analysis by object size and density.

The taxonomy tables and splits are published as a dataset at https://huggingface.co/datasets/Bekhouche/WasteBench. No image is redistributed: the scripts here download every source dataset from its original source.

## Datasets

| Domain | Dataset | Images (train / val / test) | License | Source |
|---|---|---|---|---|
| Industrial conveyor | SortWaste | 3,705 / 780 / 776 | CC BY 4.0 | https://sortwaste.di.ubi.pt/ |
| Industrial conveyor | ZeroWaste-f | 3,002 / 572 / 929 | CC BY-NC 4.0 | https://doi.org/10.5281/zenodo.6412647 |
| Industrial conveyor | WaRP-D | 2,215 / 237 / 522 | CC0 | https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset |
| Litter in the wild | TACO | 1,099 / 201 / 200 | CC BY 4.0 | https://doi.org/10.5281/zenodo.3587843 |
| Aerial | UAVVaste | 590 / 94 / 88 | Apache 2.0 | https://zenodo.org/record/8214061 |
| Inland water | IWHR_AI_Lable_Floater_V1 | 2,100 / 450 / 450 | Apache 2.0 | https://doi.org/10.6084/m9.figshare.27376851.v1 |

Please cite the original paper of every dataset you use. ZeroWaste-f is for non-commercial use only.

## Layout

```
wastebench/          Python package
  taxonomy/          Level 0 and Level 1 classes, mapping-table loader
  datasets/          one loader per dataset, all returning the same UnifiedImage / UnifiedBox records
  splits.py          fixed-seed, group-aware train/val/test assignment
  paths.py           location of the data folder
scripts/             data download, export, training, evaluation, analysis and figures
results/             the summary outputs behind every table of the paper, and the bootstrap
                     replicates (bootstrap/*.pkl) that the summary scripts read
data/                created by the scripts (not in the repository):
  mappings/, splits/ the taxonomy tables and splits, from Hugging Face
  <dataset>/raw/     the source datasets
```

The data folder is `data/` in the repository root; set `WASTEBENCH_DATA` to use another folder.

## Environments

The models need incompatible library versions, so four environments are used. The versions are those of the paper's runs.

| Environment | File | Used for |
|---|---|---|
| main | `requirements.txt` | YOLO26-s, Faster R-CNN, YOLOE, data tools, bootstrap, figures |
| `envs/rfdetr` | `requirements-rfdetr.txt` | RF-DETR |
| `envs/s4` | `requirements-s4.txt` | OWLv2, Grounding DINO, Qwen3-VL |
| `envs/florence2` | `requirements-florence2.txt` | Florence-2 (its remote code needs transformers 4.x) |

```bash
python -m venv envs/rfdetr && envs/rfdetr/bin/pip install -r requirements-rfdetr.txt
```

and the same for the others. Run every script from the repository root.

## 1. Data

```bash
KAGGLE_API_TOKEN=... bash scripts/prepare_data.sh
```

downloads the taxonomy tables and splits from Hugging Face (`get_tables.py`), downloads the six datasets from their original sources into `data/<dataset>/raw/` (about 28 GB; WaRP-D through the Kaggle API, which needs an account token), checks the mapping tables and the image and box counts of every split (`validate_mappings.py`, `check_loaders.py`), and exports both taxonomy levels in YOLO format to `yolo_exports/` (`export_yolo.py`, images symlinked). The steps can also be run one by one; the individual download scripts are `scripts/download_<dataset>.sh`.

`generate_splits.py` rebuilds `data/splits/*.csv`; the published files are the ones used in the paper, so it does not need to be run. `dedup_check.py` and `dedup_group_stats.py` give the cross-dataset duplicate check of Supplementary Note 1.

## 2. Experiments

Each script appends its rows to the CSV named in the last column. Training writes checkpoints to `runs/` (not included, about 77 GB).

| Step | Command (examples) | Output in `results/` |
|---|---|---|
| S1 YOLO26-s | `python scripts/train_s1_batch.py level0 sortwaste zerowaste warp taco uavvaste iwhr_floater` | `s1_in_domain.csv`, `s1_in_domain_per_class.csv` |
| S1 RF-DETR | `envs/rfdetr/bin/python scripts/train_rfdetr_batch.py level0 ...` | same |
| S1 Faster R-CNN | `python scripts/train_fasterrcnn_batch.py level0 ...` | same |
| S1 extra seeds | `python scripts/train_s1_seeds.py 1 2`, then `python scripts/seed_stats.py` | `seeds/s1_s2_seeds.csv` |
| S2 | `python scripts/train_s2_cross_domain.py level0`, `envs/rfdetr/bin/python scripts/eval_s2_rfdetr.py cross level0`, `python scripts/eval_s2_fasterrcnn.py cross level0` | `s2_cross_domain*.csv` |
| S2 within / across conveyor | `python scripts/s2_within_cross.py` | printed (Supplementary Table S12) |
| S3 pools | `python scripts/build_s3_pool.py level0 uavvaste` (level, held-out dataset) | `yolo_exports_s3/` |
| S3 | `train_s3_batch.py`, `train_s3_rfdetr.py`, `train_s3_fasterrcnn.py` | `s3_leave_one_out*.csv` |
| S4 full test sets | `eval_s4_yoloe_prompt2.py`, `eval_s4_owlv2.py`, `eval_s4_groundingdino.py` (`envs/s4`) | `s4_zeroshot.csv` |
| S4 matched 100-image sample | `eval_s4_matched.py <model> <level> <datasets>` | `s4_matched.csv` |
| S5 sets | `python scripts/build_s5_fewshot.py level0 uavvaste iwhr_floater` | `yolo_exports_s5/` |
| S5 | `python scripts/train_s5_init.py <init> <lr> <level> <datasets>` (init: s3, coco, yoloe; lr: auto, low) | `s5_init_compare.csv`, `s5_selected.csv` |
| Uncertainty, YOLO26-s | `python scripts/bootstrap_ci.py collect`, `bootstrap_ci.py boot`, then `bootstrap_summary.py` | `bootstrap/yolo26s_ci.csv`, `bootstrap/summary.txt` |
| Uncertainty, other detectors | `collect_preds.py rfdetr` / `fasterrcnn`, then `boot_models.py` | `bootstrap/models_point.csv`, `bootstrap/model_compare.txt` |
| IWHR leakage check | `check_iwhr_leakage.py`, then `envs/rfdetr/bin/python scripts/eval_iwhr_clean_rfdetr.py` | `iwhr_leakage_check.csv` |
| Efficiency | `python scripts/benchmark_efficiency.py <model> <checkpoint>` | `s8_efficiency.csv` |
| Failure analysis | `s9_predict.py`, `s9_analyze.py`, `s9_gallery.py` | `s9_failure_analysis.csv`, `s9_box_records.csv` |
| Figures | `python scripts/make_paper_figures.py`, `python scripts/make_s5_init_figure.py` | `figures/` |

The exact arguments of each script are in its docstring. Training used 100 epochs, image size 640 and early stopping with patience 30 for YOLO26-s and RF-DETR; the Faster R-CNN schedule is in `train_fasterrcnn_batch.py`.

Scripts kept for the record but not behind the paper's tables: `eval_s4_yoloe.py` (YOLOE with the literal taxonomy labels as prompts, which find almost nothing; `-prompt2` is the version reported), `eval_s4_florence2.py` and `eval_s4_qwen3vl.py` (VLMs on the full test sets; the paper uses the matched sample), `train_s5_batch.py` and `train_s5_v2.py` (earlier few-shot protocols, `s5_few_shot_protocol1.csv` and `s5_few_shot_v2.csv`), and `train_s5_lowlr_check.py` (a learning-rate diagnostic, `s5_lowlr_check.csv`).

## Citation

If you use WasteBench, please cite the WasteBench paper ([arXiv:2611.39536](https://arxiv.org/abs/2611.39536)) and the original paper of every dataset you use.

```bibtex
@article{bekhouche2026wastebench,
  title   = {{WasteBench}: A Cross-Domain Benchmark for Waste Detection Across Conveyor, Litter, Aerial and Water Domains},
  author  = {Bekhouche, Salah Eddine and Zidi, Fadi Abdeladhim and Djouamaa, Ahmed Marouane and Sellam, Abdellah Zakaria and Dornaika, Fadi and Distante, Cosimo and Hadid, Abdenour},
  journal = {arXiv preprint arXiv:2611.39536},
  year    = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The taxonomy tables and splits on Hugging Face are released under CC BY 4.0, and the source datasets keep their own licenses, listed above.
