# PCCR

Code for **Text-Based Person Retrieval via Part-Aware Counterfactual Learning and Confidence-Guided
Re-Ranking** (Jielong He, Feng Chen).

PCCR adds two modules to a BLIP dual-encoder retriever:

* **PCHC** (training). For an anchor pair `(T_a, I_a)`, the text-driven hard negative `I_b` is mined, the least
  similar body part is located with human parsing, an MLLM checks that the two captions really differ on that
  part, and only that region of `I_a` is edited, which gives a counterfactual pair `(I_c, T_c)`. The retriever is
  trained with

  ```
  L     = L_ITC + L_ITM + ω·L_CRS
  L_CRS = [γ + s(T_a, I_c) − s(T_a, I_a)]₊ + [γ + s(T_c, I_a) − s(T_c, I_c)]₊
  ```
* **CRRM** (inference, no trainable parameters). For queries whose top-1/top-2 margin is below `τ_c`, the MLLM
  writes one enhanced query per top-K candidate and verifies the attributes of the original query on each
  candidate. The scores of the enhanced queries are fused with weights from the preliminary score, the semantic
  confidence and the rank.

## Results

Results reported in the paper (R@1 / R@5 / R@10 / mAP, %), after CRRM re-ranking. PCCR* uses ReID-domain pre-training.

| | CUHK-PEDES | ICFG-PEDES | RSTPReid |
|---|---|---|---|
| PCCR | 79.34 / 90.94 / 94.82 / 73.06 | 69.12 / 81.84 / 86.33 / 46.26 | 70.05 / 86.60 / 91.35 / 54.54 |
| PCCR* | 80.15 / 91.78 / 95.07 / 74.02 | 70.48 / 82.61 / 87.12 / 48.25 | 73.30 / 87.40 / 92.35 / 57.31 |

The distributed checkpoints were trained with an earlier setting (see "Training settings"), so testing them does not
give exactly these numbers.

## Layout

```
configs/            one file per dataset, plus LUPerson pre-training
models/             pccr.py (retriever, losses); vit.py, med.py, blip.py (BLIP backbone)
data/               PyTorch datasets and loaders
pccr/
  pchc.py           body parts, Eq. (3)-(9)
  crrm.py           Eq. (12), (13), (17)-(22), Algorithm 1 (numpy)
  prompts.py        Prompts 1-5
  mllm.py           Qwen3-VL wrapper and answer parsing
  retrieval.py      S(T, I): ITC similarity + ITM re-scoring of the top k_test images
  metrics.py        R@K and mAP
  annotations.py    annotation readers, query erasure
train.py            training and evaluation of the retriever
tools/pchc_*.py     PCHC sample generation: mine -> verify -> edit; visualize
tools/crrm_*.py     CRRM: retrieve (candidates, rerank), mllm, import
tools/export_checkpoint.py
scripts/            test.sh, train.sh, pchc.sh
docs/paper_to_code.md   where every equation, prompt, algorithm line, table and figure is implemented
tests/              python -m unittest discover tests   (needs only numpy and PyYAML)
```

## Setup

```
pip install -r requirements.txt
```

The MLLM steps (`tools/pchc_verify.py`, `tools/crrm_mllm.py`) need a transformers release with Qwen3-VL, and
`tools/pchc_edit.py` needs diffusers; each step can run in its own environment.

**Data.** Request [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description),
[ICFG-PEDES](https://github.com/zifyloo/SSAN) and [RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset)
from their authors and arrange them as below. The location is set by `data_root` in the configs or `--data_root`.

```
../data/CUHK-PEDES/{imgs/, reid_raw.json}
../data/ICFG-PEDES/{imgs/, ICFG-PEDES.json}
../data/RSTPReid/{imgs/, data_captions.json}
```

**Weights.** Put BLIP's
[model_base.pth](https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base.pth) in
`checkpoint/`. BERT, Qwen3-VL-8B-Instruct and Qwen-Image-Edit are downloaded from the Hugging Face hub; local
copies can be given with `./bert-base-uncased` (or `$BERT_PATH`), `mllm.model_path` and `editor.model_path`.

Our checkpoints also belong in `checkpoint/`. They are distributed separately from the code because of their size
(853 MB each):

| file | content |
|---|---|
| `pccr_cuhk.pth`, `pccr_icfg.pth`, `pccr_rstp.pth` | retrievers for the three benchmarks |
| `pccr_cuhk_luperson.pth` | retriever for CUHK-PEDES, initialised with `pccr_luperson.pth` (PCCR*) |
| `pccr_luperson.pth` | LUPerson pre-training only, an initialisation for `train.py --pretrained` |

The folder `crrm/` next to them contains the MLLM outputs of our CRRM runs.

## PCHC samples

1. Run [SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) (LIP model) on the training images and
   store the label maps under `pchc.parsing_root` with the relative path of the image and a `.png` extension. Its
   `simple_extractor.py` reads one flat folder, so run it once per image folder:

   ```
   for d in $(cd ../data/CUHK-PEDES/imgs && find . -type d); do
     python simple_extractor.py --dataset lip --model-restore exp-schp-201908261155-lip.pth \
       --input-dir ../data/CUHK-PEDES/imgs/$d --output-dir ../data/CUHK-PEDES/parsing/$d
   done
   ```
2. `bash scripts/pchc.sh cuhk` writes `annotations/pchc/cuhk.json` and the edited images under
   `<image_root>/pchc_edit/`. The record format is described in `pccr/pchc.py`.
3. `python tools/pchc_visualize.py --config configs/cuhk.yaml --output samples.png` shows some samples (Fig. 5).

The records contain captions of the benchmarks and the edited images show people from them, so neither is part of
this repository.

## Testing

`scripts/test.sh` runs the complete method: preliminary retrieval, the MLLM steps and re-ranking with CRRM. **The test
result is the ranking after re-ranking**, printed last and written to `<output>/crrm_result.json`:

```
bash scripts/test.sh icfg checkpoint/pccr_icfg.pth
```

The MLLM outputs of our runs are distributed with the checkpoints (`crrm/`). With them, Qwen3-VL is not needed:

```
bash scripts/test.sh icfg checkpoint/pccr_icfg.pth crrm/icfg.json
```

`DATA_ROOT`, `OUT` and `MLLM_PYTHON` (the python of a separate MLLM environment) can be set as environment variables.
The view scores are cached, so `tools/crrm_retrieve.py rerank` can be repeated on a CPU with other parameters
(`--top_k`, `--tau_c`, `--lam`, ...). `train.py --evaluate --checkpoint <file>` reports only the ranking before
re-ranking.

## Training

```
bash scripts/train.sh cuhk       # train.py, then scripts/test.sh on the best checkpoint
```

The best epoch is selected by the ranking before re-ranking on the test split, as in our runs; `--split val`
selects on the validation split of CUHK-PEDES or RSTPReid instead.

**ReID-domain pre-training** (the "*" rows of Table 1) uses [LUPerson](https://github.com/DengpanFu/LUPerson)
images with the MLLM captions of [MLLM4Text-ReID](https://github.com/MPI-Lab/MLLM4Text-ReID):

```
python train.py --config configs/pretrain_luperson.yaml --output_dir output/luperson
bash scripts/train.sh cuhk --pretrained output/luperson/checkpoint_best.pth      # or checkpoint/pccr_luperson.pth
```

## Reproducing the tables and figures

[docs/paper_to_code.md](docs/paper_to_code.md) maps the equations, prompts and algorithm of the paper to functions, and
lists the commands for Tables 1-3 and Figures 4-5, including all ablations.

## Training settings

The configs contain the values used for the distributed checkpoints: 224 × 224 images, batch size 32, AdamW with
weight decay 0.05 and cosine decay, learning rate 1e-5 for 30 epochs (CUHK-PEDES, ICFG-PEDES) or 5e-6 for 10 epochs
(RSTPReid).

These checkpoints were **not** trained with the default loss of this repository. They used an earlier objective,
`L_ITC + L_ITM`, in which the counterfactual pairs `(I_c, T_c)` join the training set as new identities instead of
entering `L_CRS`. `train.py --legacy` applies that setting (`legacy_preset` in the configs):

| option | value with `--legacy` |
|---|---|
| `cf_as_new_ids` | counterfactual pairs are new identities; CUHK-PEDES uses the 5000 records with the highest part score, including the rewritten captions of non-distinct ones |
| `use_detailed_captions` | additional MLLM-enriched training captions (`detailed_captions` in the annotation file; CUHK-PEDES, ICFG-PEDES) |
| `mlm_mask_prob` | 20 % of the caption tokens are masked |
| `pos_swap_ratio` | 20 % of a batch is replaced by the least similar image / caption of the same identity |
| `itm_raw_sim` | ITM hard negatives are mined on un-normalised projections |

## Citation

```bibtex
@article{he2026pccr,
  title  = {Text-Based Person Retrieval via Part-Aware Counterfactual Learning and Confidence-Guided Re-Ranking},
  author = {He, Jielong and Chen, Feng},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgements

The code builds on [BLIP](https://github.com/salesforce/BLIP) and [CADA](https://github.com/LinDixuan/CADA); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). PCHC and CRRM use
[SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [Qwen-Image-Edit](https://github.com/QwenLM/Qwen-Image).
