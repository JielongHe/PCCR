'''
 * Copyright (c) 2022, salesforce.com, inc.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 * For full license text, see THIRD_PARTY_NOTICES.md or https://opensource.org/licenses/BSD-3-Clause
 * By Junnan Li
 *
 * Reduced to the helpers used by PCCR.
'''
import os

from transformers import BertTokenizer

from models.vit import VisionTransformer


def init_tokenizer():
    """BERT tokenizer with BLIP's [DEC] / [ENC] tokens. Uses ./bert-base-uncased when present
    (or the directory in $BERT_PATH) and the Hugging Face hub otherwise."""
    path = os.environ.get('BERT_PATH') or './bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(path if os.path.isdir(path) else 'bert-base-uncased')
    tokenizer.add_special_tokens({'bos_token': '[DEC]'})
    tokenizer.add_special_tokens({'additional_special_tokens': ['[ENC]']})
    tokenizer.enc_token_id = tokenizer.convert_tokens_to_ids('[ENC]')
    return tokenizer


def create_vit(vit, image_size, use_grad_checkpointing=False, ckpt_layer=0, drop_path_rate=0):
    assert vit in ['base', 'large'], "vit parameter must be base or large"
    if vit == 'base':
        vision_width = 768
        visual_encoder = VisionTransformer(img_size=image_size, patch_size=16, embed_dim=vision_width, depth=12,
                                           num_heads=12, use_grad_checkpointing=use_grad_checkpointing,
                                           ckpt_layer=ckpt_layer, drop_path_rate=0 or drop_path_rate)
    else:
        vision_width = 1024
        visual_encoder = VisionTransformer(img_size=image_size, patch_size=16, embed_dim=vision_width, depth=24,
                                           num_heads=16, use_grad_checkpointing=use_grad_checkpointing,
                                           ckpt_layer=ckpt_layer, drop_path_rate=0.1 or drop_path_rate)
    return visual_encoder, vision_width
