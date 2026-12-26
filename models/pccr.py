"""PCCR retriever: BLIP dual encoder (ViT-B/16 + BERT) with an ITM head.

Training objective, Eq. (10):

    L = L_ITC + L_ITM + omega * L_CRS

* L_ITC  identity-aware image-text contrastive loss over the batch
* L_ITM  image-text matching with in-batch hard negatives
* L_CRS  counterfactual ranking supervision of PCHC, Eq. (8)-(9), on (T_a, T_c, I_a, I_c),
         built offline by tools/pchc_*.py:

            [gamma + s(T_a, I_c) - s(T_a, I_a)]_+ + [gamma + s(T_c, I_a) - s(T_c, I_c)]_+

         i.e. the original description must match the original image better than the edited one
         and vice versa. The hard negative I_b provides the target attribute offline but does not
         enter the loss. Other variants: pccr/pchc.py, CRS_CONSTRAINTS.

The score used everywhere is s(T, I) = <phi_T(T), phi_I(I)> on L2-normalised embeddings
(Eq. 1). CRRM (pccr/crrm.py) works on the scores of this model and adds no parameters.

`legacy_mlm_prob`, `legacy_pos_swap_ratio` and `legacy_itm_raw_sim` are training options that are
not part of the paper; they are off by default (see "Training settings" in the README).
"""
import os
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from models.blip import create_vit, init_tokenizer
from models.med import BertConfig, BertModel
from models.vit import interpolate_pos_embed
from pccr.pchc import CRS_MODES, crs_loss

warnings.filterwarnings("ignore")

MAX_TEXT_LEN = 73


def random_masking(input_ids, attention_mask, tokenizer, mlm_prob=0.15):
    """BERT-style corruption: 80% [MASK] / 10% random token on `mlm_prob` of the non-special
    tokens. Not part of the paper; used only when legacy_mlm_prob > 0."""
    input_ids = input_ids.clone()
    device = input_ids.device
    prob = torch.full(input_ids.shape, mlm_prob, device=device)
    special = torch.tensor([tokenizer.get_special_tokens_mask(seq.tolist(), already_has_special_tokens=True)
                            for seq in input_ids], device=device, dtype=torch.bool)
    prob.masked_fill_(special, 0.0)
    prob.masked_fill_(attention_mask == 0, 0.0)
    masked = torch.bernoulli(prob).bool()
    rand = torch.rand(input_ids.shape, device=device)
    input_ids[masked & (rand < 0.8)] = tokenizer.mask_token_id
    random_pos = masked & (rand >= 0.8) & (rand < 0.9)
    random_words = torch.randint(0, tokenizer.vocab_size, input_ids.shape, device=device)
    input_ids[random_pos] = random_words[random_pos]
    return input_ids


class PCCR(nn.Module):
    def __init__(self,
                 med_config='configs/med_config.json',
                 image_size=224,
                 vit='base',
                 vit_grad_ckpt=False,
                 vit_ckpt_layer=0,
                 embed_dim=256,
                 crs_margin=0.1,
                 crs_mode='pair',
                 legacy_mlm_prob=0.0,
                 legacy_pos_swap_ratio=0.0,
                 legacy_itm_raw_sim=False):
        super().__init__()
        self.logit_scale = 1 / 0.02   # ITC temperature
        self.temp = 1 / 0.07          # temperature for ITM hard-negative sampling
        self.crs_margin = crs_margin  # gamma
        if crs_mode not in CRS_MODES:
            raise ValueError('unknown crs_mode {!r}, expected one of {}'.format(crs_mode, sorted(CRS_MODES)))
        self.crs_mode = crs_mode
        self.legacy_mlm_prob = legacy_mlm_prob
        self.legacy_pos_swap_ratio = legacy_pos_swap_ratio
        self.legacy_itm_raw_sim = legacy_itm_raw_sim

        self.visual_encoder, vision_width = create_vit(vit, image_size, vit_grad_ckpt, vit_ckpt_layer)
        self.tokenizer = init_tokenizer()
        med_config = BertConfig.from_json_file(med_config)
        med_config.encoder_width = vision_width
        self.text_encoder = BertModel(config=med_config, add_pooling_layer=False)
        text_width = self.text_encoder.config.hidden_size

        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)
        self.itm_head = nn.Linear(text_width, 2)

    # ------------------------------------------------------------------ encoders
    def tokenize(self, captions, device):
        return self.tokenizer(list(captions), padding='max_length', truncation=True,
                              max_length=MAX_TEXT_LEN, return_tensors='pt').to(device)

    def embed_images(self, images):
        """Returns (token features, L2-normalised global embedding phi_I)."""
        feats = self.visual_encoder(images)
        return feats, F.normalize(self.vision_proj(feats[:, 0, :]), dim=-1)

    def embed_texts(self, input_ids, attention_mask):
        """Returns (token features, L2-normalised global embedding phi_T)."""
        out = self.text_encoder(input_ids, attention_mask=attention_mask, return_dict=True, mode='text')
        feats = out.last_hidden_state
        return feats, F.normalize(self.text_proj(feats[:, 0, :]), dim=-1)

    # ------------------------------------------------------------------ forward
    def forward(self, image, caption, idx, cf=None, pos_images=None, pos_captions=None):
        """
        image:        (B, 3, H, W) anchor images
        caption:      list of B descriptions
        idx:          (B,) identity labels
        cf:           optional dict with counterfactual samples, fields per crs_mode as in
                      pccr.pchc.CRS_MODES: images (B_c, 3, H, W), texts lists of B_c str
        pos_images / pos_captions: same-identity samples, only for the legacy positive swap
        Returns a dict of the individual losses.
        """
        caption = list(caption)
        if self.legacy_pos_swap_ratio > 0 and pos_images is not None:
            image, caption = self._legacy_positive_swap(image, caption, pos_images, pos_captions)

        text = self.tokenize(caption, image.device)
        input_ids = text.input_ids
        if self.legacy_mlm_prob > 0:
            input_ids = random_masking(input_ids, text.attention_mask, self.tokenizer, self.legacy_mlm_prob)

        text_out = self.text_encoder(input_ids, attention_mask=text.attention_mask, return_dict=True, mode='text')
        text_proj = self.text_proj(text_out.last_hidden_state[:, 0, :])
        image_embeds = self.visual_encoder(image)
        image_proj = self.vision_proj(image_embeds[:, 0, :])
        text_feat = F.normalize(text_proj, dim=-1)
        image_feat = F.normalize(image_proj, dim=-1)

        # Hard negatives for ITM are mined on normalised embeddings, as in BLIP.
        if self.legacy_itm_raw_sim:
            neg_img, neg_txt = image_proj, text_proj
        else:
            neg_img, neg_txt = image_feat, text_feat

        losses = {
            'itc': self.itc_loss(image_feat, text_feat, idx),
            'itm': self.itm_loss(image_embeds, input_ids, text.attention_mask, neg_img, neg_txt, idx),
        }
        losses['crs'] = self.counterfactual_loss(cf) if cf is not None else image_feat.new_zeros(())
        return losses

    # ------------------------------------------------------------------ losses
    def itc_loss(self, image_feat, text_feat, labels, eps=1e-8):
        """Identity-aware image-text contrastive loss (L_ITC).

        All pairs of the same identity are positives; the soft target distribution is
        uniform over them.
        """
        labels = labels.view(1, -1)
        target = torch.eq(labels, labels.t()).float()
        target = target / target.sum(dim=1, keepdim=True)

        logits_i2t = self.logit_scale * image_feat @ text_feat.t()
        logits_t2i = logits_i2t.t()

        def one_side(logits):
            log_p = F.log_softmax(logits, dim=1)
            log_q = torch.log(target + eps)
            return F.softmax(logits, dim=1) * (log_p - log_q) + target * (log_q - log_p) + F.cross_entropy(logits, target)

        return (one_side(logits_i2t).mean() + one_side(logits_t2i).mean()) / 2

    def itm_loss(self, image_embeds, input_ids, attention_mask, image_feat, text_feat, idxs):
        """Image-text matching (L_ITM) with the hardest in-batch negative image per text and
        the hardest negative text per image (image_feat / text_feat only rank the negatives)."""
        bs = image_embeds.size(0)
        enc_ids = input_ids.clone()
        enc_ids[:, 0] = self.tokenizer.enc_token_id
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device)

        output_pos = self.text_encoder(enc_ids, attention_mask=attention_mask,
                                       encoder_hidden_states=image_embeds, encoder_attention_mask=image_atts,
                                       return_dict=True)
        with torch.no_grad():
            idxs = idxs.view(-1, 1)
            same_id = torch.eq(idxs, idxs.t())
            weights_t2i = F.softmax(text_feat @ image_feat.t() * self.temp, dim=1).masked_fill_(same_id, 0)
            weights_i2t = F.softmax(image_feat @ text_feat.t() * self.temp, dim=1).masked_fill_(same_id, 0)
            neg_img_idx = weights_t2i.argmax(dim=1)
            neg_txt_idx = weights_i2t.argmax(dim=1)

        text_ids_all = torch.cat([enc_ids, enc_ids[neg_txt_idx]], dim=0)
        text_atts_all = torch.cat([attention_mask, attention_mask[neg_txt_idx]], dim=0)
        image_embeds_all = torch.cat([image_embeds[neg_img_idx], image_embeds], dim=0)
        image_atts_all = torch.cat([image_atts, image_atts], dim=0)
        output_neg = self.text_encoder(text_ids_all, attention_mask=text_atts_all,
                                       encoder_hidden_states=image_embeds_all, encoder_attention_mask=image_atts_all,
                                       return_dict=True)

        vl = torch.cat([output_pos.last_hidden_state[:, 0, :], output_neg.last_hidden_state[:, 0, :]], dim=0)
        logits = self.itm_head(vl)
        labels = torch.cat([torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)]).to(logits.device)
        return F.cross_entropy(logits, labels)

    def counterfactual_loss(self, cf):
        """L_CRS on a batch of PCHC samples; the constraints are defined in pccr/pchc.py."""
        def encode(kind, embed):
            """{'a': (B_c, D), ...} for the images or texts present in the variant."""
            keys = [k for k in CRS_MODES[self.crs_mode] if k.startswith(kind)]
            feats = embed([cf[k] for k in keys])
            return {k[len(kind):]: f for k, f in zip(keys, feats.chunk(len(keys), dim=0))}

        def embed_images(batches):
            return self.embed_images(torch.cat(batches, dim=0))[1]

        def embed_texts(batches):
            tok = self.tokenize([caption for batch in batches for caption in batch], cf['img_a'].device)
            return self.embed_texts(tok.input_ids, tok.attention_mask)[1]

        img, txt = encode('img_', embed_images), encode('text_', embed_texts)
        return crs_loss(self.crs_mode, lambda t, i: (txt[t] * img[i]).sum(dim=-1), self.crs_margin, F.relu).mean()

    # ------------------------------------------------------------------ legacy
    @torch.no_grad()
    def _legacy_positive_swap(self, image, caption, pos_images, pos_captions):
        """For a random `legacy_pos_swap_ratio` of the batch, replace the anchor image by its least
        similar same-identity image and the caption by its least similar same-identity caption.
        Not part of the paper."""
        B, K = pos_images.shape[:2]
        device = image.device
        _, img_feat = self.embed_images(image)
        tok = self.tokenize(caption, device)
        _, txt_feat = self.embed_texts(tok.input_ids, tok.attention_mask)

        _, ps_img = self.embed_images(pos_images.flatten(0, 1))
        ps_img = ps_img.view(B, K, -1)
        flat_caps = [pos_captions[k][i] for i in range(B) for k in range(K)]
        ps_tok = self.tokenize(flat_caps, device)
        _, ps_txt = self.embed_texts(ps_tok.input_ids, ps_tok.attention_mask)
        ps_txt = ps_txt.view(B, K, -1)

        hardest_img = (txt_feat.unsqueeze(1) * ps_img).sum(-1).argmin(dim=1)
        hardest_txt = (img_feat.unsqueeze(1) * ps_txt).sum(-1).argmin(dim=1)

        rows = torch.randperm(B, device=device)[:int(self.legacy_pos_swap_ratio * B)]
        image = image.clone()
        image[rows] = pos_images[rows, hardest_img[rows]]
        caption = list(caption)
        for i in rows.tolist():
            caption[i] = pos_captions[hardest_txt[i].item()][i]
        return image, caption


def build_model(pretrained='', **kwargs):
    model = PCCR(**kwargs)
    if pretrained:
        model, msg = load_checkpoint(model, pretrained)
        print('missing keys:', msg.missing_keys)
    return model


def load_checkpoint(model, url_or_filename):
    """Load a BLIP or PCCR checkpoint. Keys that do not exist in PCCR (e.g. BLIP's text decoder)
    and keys with mismatching shapes are skipped."""
    if not os.path.isfile(url_or_filename):
        raise RuntimeError('checkpoint url or path is invalid: {}'.format(url_or_filename))
    checkpoint = torch.load(url_or_filename, map_location='cpu')
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint

    for key in ('ptr_queue', 'image_queue', 'text_queue', 'idx_queue'):
        state_dict.pop(key, None)
    state_dict['visual_encoder.pos_embed'] = interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],
                                                                   model.visual_encoder)
    model_state = model.state_dict()
    for key in list(state_dict.keys()):
        if key in model_state and state_dict[key].shape != model_state[key].shape:
            del state_dict[key]

    msg = model.load_state_dict(state_dict, strict=False)
    print('load checkpoint from %s' % url_or_filename)
    return model, msg
