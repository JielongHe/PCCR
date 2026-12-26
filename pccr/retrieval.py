"""Text-to-image scoring with the BLIP-based retriever.

The score of a query/gallery pair is the ITC cosine similarity, plus the ITM logit for the
`k_test` most similar gallery images (the standard BLIP two-stage inference; all other images
get -100 so that they rank behind). The same function produces S^(0) (Eq. 11) and the view
scores S^(k) of CRRM (Eq. 15), so that both live on the same scale before they are fused in
Eq. (22).
"""
import datetime
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import utils
from models.pccr import MAX_TEXT_LEN


@torch.no_grad()
def encode_texts(model, texts, device, batch_size=256):
    """Returns L2-normalised text embeddings and the ITM inputs ([ENC] ids, attention masks)."""
    embeds, ids, atts = [], [], []
    for i in range(0, len(texts), batch_size):
        tok = model.tokenizer(list(texts[i:i + batch_size]), padding='max_length', truncation=True,
                              max_length=MAX_TEXT_LEN, return_tensors='pt').to(device)
        out = model.text_encoder(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True, mode='text')
        embeds.append(F.normalize(model.text_proj(out.last_hidden_state[:, 0, :]), dim=-1))
        ids.append(tok.input_ids)
        atts.append(tok.attention_mask)
    ids = torch.cat(ids, dim=0)
    ids[:, 0] = model.tokenizer.enc_token_id
    return torch.cat(embeds, dim=0), ids, torch.cat(atts, dim=0)


@torch.no_grad()
def encode_images(model, data_loader, device):
    """Gallery features: token features (kept on CPU, used by ITM) and normalised embeddings."""
    feats, embeds = [], []
    for image, _ in data_loader:
        image = image.to(device, non_blocking=True)
        feat = model.visual_encoder(image)
        embeds.append(F.normalize(model.vision_proj(feat[:, 0, :]), dim=-1))
        feats.append(feat.cpu())
    return torch.cat(feats, dim=0), torch.cat(embeds, dim=0)


@torch.no_grad()
def score_t2i(model, text_embeds, text_ids, text_atts, image_feats, image_embeds, device,
              k_test=16, use_itm=True, log_header='Scoring:'):
    """(N_text, N_image) score matrix as a numpy array.

    ITM re-scoring is split over the processes when running distributed; every process
    returns the full matrix.
    """
    sims = text_embeds @ image_embeds.t()
    if not use_itm:
        return sims.float().cpu().numpy()

    num_tasks, rank = utils.get_world_size(), utils.get_rank()
    n_text = sims.size(0)
    k = min(k_test, sims.size(1))
    step = n_text // num_tasks + 1
    start, end = min(n_text, rank * step), min(n_text, rank * step + step)

    # Rows of other processes stay 0 so that the all_reduce(SUM) leaves every row exactly as
    # computed by its owner (no -100 offset accumulated from the other processes).
    itm = torch.zeros_like(sims)
    itm[start:end] = -100.0
    rows = sims[start:end]
    if len(rows) > 0:
        rows = utils.MetricLogger(delimiter='  ').log_every(rows, 500, log_header)
    for i, row in enumerate(rows):
        _, topk_idx = row.topk(k=k, dim=0)
        enc = image_feats[topk_idx.cpu()].to(device)
        enc_att = torch.ones(enc.size()[:-1], dtype=torch.long, device=device)
        out = model.text_encoder(text_ids[start + i].repeat(k, 1),
                                 attention_mask=text_atts[start + i].repeat(k, 1),
                                 encoder_hidden_states=enc,
                                 encoder_attention_mask=enc_att,
                                 return_dict=True)
        itm[start + i, topk_idx] = model.itm_head(out.last_hidden_state[:, 0, :])[:, 1]
    if utils.is_dist_avail_and_initialized():
        dist.barrier()
        dist.all_reduce(itm, op=dist.ReduceOp.SUM)
    return (itm + sims).float().cpu().numpy()


@torch.no_grad()
def score_queries(model, gallery_loader, device, k_test=16, use_itm=True):
    """S^(0): score every query of the gallery's RetrievalIndex against the gallery."""
    model.eval()
    start_time = time.time()
    print('Computing features for evaluation...')
    texts = encode_texts(model, gallery_loader.dataset.index.text, device)
    gallery = encode_images(model, gallery_loader, device)
    scores = score_t2i(model, *texts, *gallery, device, k_test=k_test, use_itm=use_itm)
    print('Evaluation time {}'.format(datetime.timedelta(seconds=int(time.time() - start_time))))
    return scores
