# Paper to code

Every equation, prompt, algorithm line, table and figure of the method and experiment sections, with the code
that implements it. `tests/test_docs.py` checks that the functions named here exist.

## Method

| Paper | Content | Code |
|---|---|---|
| Sec. 3 | BLIP dual encoder `φ_T`, `φ_I` | `models/pccr.py:PCCR`, `models/vit.py:VisionTransformer`, `models/med.py:BertModel` |
| Eq. (1) | `s(T, I)` | `models/pccr.py:PCCR.embed_texts`, `models/pccr.py:PCCR.embed_images` |

### PCHC, Sec. 3.1

| Paper | Content | Code |
|---|---|---|
| Eq. (2) | text-driven hard negative `I_b` | `tools/pchc_mine.py:main` |
| Eq. (3) | `M = 4` body regions from SCHP | `pccr/pchc.py:part_masks` |
| Eq. (4) | part similarity; `f` is the mean of the ViT patch features inside the region | `tools/pchc_mine.py:part_similarities` |
| Eq. (5) | least similar part `p̃` | `pccr/pchc.py:select_discrepant_part` |
| Prompt 1 | semantic verification | `pccr/prompts.py:semantic_verification`, `tools/pchc_verify.py:main` |
| Eq. (6) | indicator `D(T_a, T_b, p̃)` | `pccr/pchc.py:semantic_discrepancy` |
| Eq. (7) | condition for constructing `(I_c, T_c)` | `pccr/pchc.py:should_construct`, `tools/pchc_verify.py:verify` |
| Prompt 2 | counterfactual image `I_c` | `pccr/prompts.py:edit_prompts`, `tools/pchc_edit.py:part_mask`, `tools/pchc_edit.py:composite` |
| Sec. 3.1.1 | counterfactual text `T_c` | `pccr/pchc.py:counterfactual_caption` |
| Eq. (8), (9) | constraints and loss `L_CRS` | `pccr/pchc.py:crs_loss`, `models/pccr.py:PCCR.counterfactual_loss` |
| Eq. (10) | `L_ITC + L_ITM + ω·L_CRS` | `models/pccr.py:PCCR.itc_loss`, `models/pccr.py:PCCR.itm_loss`, `train.py:train_one_epoch` |

Qwen-Image-Edit has no mask input, so `pchc_edit.py` restricts the edit to `p̃` by compositing the edited image into
`I_a` through the SCHP mask.

### CRRM, Sec. 3.2

| Paper | Alg. 1 | Content | Code |
|---|---|---|---|
| Eq. (11) | 1 | preliminary scores `S^(0)` | `pccr/retrieval.py:score_queries` |
| Eq. (12) | 2 | confidence margin `c` | `pccr/crrm.py:confidence_margin` |
| | 3-5 | gating by `τ_c` | `pccr/crrm.py:rerank_rows` |
| Eq. (13) | 6 | top-`K` candidates | `pccr/crrm.py:top_k_indices`, `tools/crrm_retrieve.py:stage_candidates` |
| Eq. (16), Prompt 4 | 7 | attribute set `A(T^q)` | `pccr/prompts.py:attribute_extraction`, `pccr/mllm.py:parse_attribute_list` |
| Eq. (14), Prompt 3 | 9 | enhanced query `T̂_k` | `pccr/prompts.py:query_refinement`, `tools/crrm_mllm.py:process_chunk` |
| Eq. (15) | 10 | view scores `S^(k)` | `pccr/retrieval.py:score_t2i`, `tools/crrm_retrieve.py:load_views` |
| Prompt 5 | 11 | attribute scores `v_{k,l}` | `pccr/prompts.py:attribute_verification`, `pccr/mllm.py:parse_score` |
| Eq. (17) | 11 | semantic confidence `v_k` | `pccr/crrm.py:semantic_confidence` |
| Eq. (18)-(20) | 12, 14 | view weights `w_k` | `pccr/crrm.py:view_weights`, `pccr/crrm.py:zscore` |
| Eq. (21), (22) | 15-17 | `S^re`, `S^final` | `pccr/crrm.py:fuse_query` |

`S^(0)` and `S^(k)` are the inner product of Eq. (1) plus the logit of the ITM head for the `k_test` most similar
images, the usual two-stage inference of BLIP. Both use the same function and are on the same scale.

## Hyper-parameters, Sec. 4.2

| Paper | Config key | Value |
|---|---|---|
| `γ`, `ω` | `pchc.crs_margin`, `pchc.crs_weight` | 0.1, 0.1 |
| `τ_p` | `pchc.tau_p` | 0.65 |
| `K` | `crrm.top_k` | 4 |
| `μ_s`, `μ_v` | `crrm.mu_s`, `crrm.mu_v` | 0.4, 0.6 |
| `η`, `δ` | `crrm.eta`, `crrm.delta` | 0.4, 0.6 |
| `λ`, `τ_c` | `crrm.lam`, `crrm.tau_c` | 0.9, 0.2 |
| input size | `image_size` | 224 (the released checkpoints) |
| learning rate | `init_lr` | 1e-5 for CUHK-PEDES and ICFG-PEDES, 5e-6 for RSTPReid |
| weight decay, batch size | `weight_decay`, `batch_size_train` | 0.05, 32 |

## Experiments

`CFG` is `configs/cuhk.yaml`, `icfg.yaml` or `rstp.yaml`.

| Paper | Commands |
|---|---|
| Table 1, PCCR | `scripts/pchc.sh`, `scripts/train.sh` (ends with `scripts/test.sh`, which re-ranks) |
| Table 1, PCCR* | `train.py --config configs/pretrain_luperson.yaml`, then the same with `--pretrained <checkpoint>` |
| Table 2(a), baseline | `train.py --config CFG --crs_mode off` |
| Table 2(a), PCHC | `train.py --config CFG`, evaluated before re-ranking (`--evaluate`) |
| Table 2(a), CRRM | `scripts/test.sh` on the baseline checkpoint |
| Table 2(b), w/o HN | `tools/pchc_mine.py --random_negative`, `pchc_verify.py`, `pchc_edit.py`, `train.py --pchc_file <records>` |
| Table 2(b), w/o SV | `tools/pchc_verify.py --no_verification`, `pchc_edit.py`, `train.py --pchc_file <records>` |
| Table 2(b), w/o CS | `train.py --config CFG --crs_mode no_cs` |
| Table 2(c), w/o CG | `tools/crrm_retrieve.py candidates --all`, `crrm_mllm.py`, `crrm_retrieve.py rerank --no_gating` |
| Table 2(c), w/o SCS & CG | the same views, `tools/crrm_retrieve.py rerank --no_gating --no_scs` |
| Table 3 | `tools/crrm_retrieve.py candidates --erase_ratio 0.2` (0.4, 0.6), `crrm_mllm.py`, `crrm_retrieve.py rerank`; one `--out_dir` per ratio. The words are deleted by `pccr/annotations.py:erase_words` |
| Fig. 4, `K` and `τ_c` | `tools/crrm_retrieve.py candidates --all --top_k 5`, `crrm_mllm.py`, `crrm_retrieve.py rerank --sensitivity` |
| Fig. 4, `τ_p` | `tools/pchc_verify.py --tau_p <value>`, `pchc_edit.py`, `train.py --pchc_file <records>` |
| Fig. 5 | `tools/pchc_visualize.py` |
| R@K, mAP | `pccr/metrics.py:per_query_metrics` |
