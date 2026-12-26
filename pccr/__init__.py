"""PCCR: Part-aware Counterfactual learning and Confidence-guided Re-ranking.

    annotations  annotation readers, text preprocessing, query erasure
    pchc         Part-Awareness-Based Counterfactual Hard Sample Constraint (Sec. 3.1)
    crrm         Confidence-based Re-Ranking Mechanism, Algorithm 1 (Sec. 3.2)
    prompts      fixed MLLM prompt templates (Prompts 1-5)
    mllm         Qwen3-VL wrapper shared by PCHC and CRRM
    retrieval    text-to-image scoring with the BLIP retriever
    metrics      R@K and mAP
    config       YAML config loading

Everything except `mllm` and `retrieval` runs without PyTorch.
"""
