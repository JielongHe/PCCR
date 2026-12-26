"""PyTorch datasets on top of the annotation readers in pccr/annotations.py."""
import io
import os
import pickle
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

from pccr.annotations import load_json, pre_caption
from pccr.pchc import CRS_MODES


def _open_rgb(path):
    return Image.open(path).convert('RGB')


class PersonTrainDataset(Dataset):
    """Standard image-text pairs for L_ITC / L_ITM.

    num_pos > 0 additionally returns `num_pos` same-identity samples per item; this is only
    needed when legacy.pos_swap_ratio > 0.
    """

    def __init__(self, annotation, transform, image_root, max_words=72, num_pos=0):
        self.annotation = annotation
        self.transform = transform
        self.image_root = image_root
        self.max_words = max_words
        self.num_pos = num_pos

        self.img_ids = {}      # identity -> contiguous label
        self.pid_dict = {}     # identity -> sample indices
        for i, ann in enumerate(annotation):
            self.img_ids.setdefault(ann['id'], len(self.img_ids))
            self.pid_dict.setdefault(ann['id'], []).append(i)

    def __len__(self):
        return len(self.annotation)

    def _read_image(self, img_path):
        return _open_rgb(os.path.join(self.image_root, img_path))

    def _load(self, ann):
        return self.transform(self._read_image(ann['img_path'])), pre_caption(ann['caption'], self.max_words)

    def _same_identity(self, index):
        candidates = [i for i in self.pid_dict[self.annotation[index]['id']] if i != index]
        if not candidates:
            return [index] * self.num_pos
        if len(candidates) < self.num_pos:
            return random.choices(candidates, k=self.num_pos)
        return random.sample(candidates, self.num_pos)

    def __getitem__(self, index):
        ann = self.annotation[index]
        image, caption = self._load(ann)
        sample = {'image': image, 'caption': caption, 'pid': self.img_ids[ann['id']]}
        if self.num_pos > 0:
            pos = [self._load(self.annotation[i]) for i in self._same_identity(index)]
            sample['pos_images'] = torch.stack([p[0] for p in pos])
            sample['pos_captions'] = [p[1] for p in pos]
        return sample


def luperson_pid(key, level):
    """Pseudo identity of a LUPerson image key '<city>_<video>_<tracklet>_<frame>'."""
    return key.rsplit('_', 1)[0] if level == 'tracklet' else key


class LUPersonDataset(PersonTrainDataset):
    """LUPerson images with MLLM captions, for ReID-domain pre-training (the "*" rows of Table 1).

    json_path: {image path: caption}, the format of the LUPerson-MLLM caption files; an image is
               identified by its file name without directory and extension, which is its LMDB key
    lmdb_path: LUPerson LMDB (key -> encoded image)
    keys_path: optional pickle {'keys': [...]} listing the LMDB keys; captions of other images
               are dropped
    pid_level: 'tracklet' (images of one tracklet share an identity) or 'image'
    """

    def __init__(self, json_path, lmdb_path, transform, keys_path=None, pid_level='tracklet', max_words=72):
        if pid_level not in ('tracklet', 'image'):
            raise ValueError('pid_level must be "tracklet" or "image", got {!r}'.format(pid_level))
        keep = None
        if keys_path:
            with open(keys_path, 'rb') as f:
                keys = pickle.load(f)
            keep = set(keys['keys'] if isinstance(keys, dict) else keys)
        annotation = []
        for path, caption in load_json(json_path).items():
            key = os.path.splitext(path.replace('\\', '/').rsplit('/', 1)[-1])[0]
            if keep is None or key in keep:
                annotation.append({'id': luperson_pid(key, pid_level), 'img_path': key, 'caption': caption})
        if not annotation:
            raise RuntimeError('no caption of {} matches the LMDB keys'.format(json_path))
        super().__init__(annotation, transform, image_root='', max_words=max_words)
        self.lmdb_path = lmdb_path
        self._txn = None       # opened lazily: LMDB handles must not be shared across workers

    def _read_image(self, key):
        if self._txn is None:
            import lmdb
            env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
            self._txn = env.begin(write=False)
        value = self._txn.get(key.encode('ascii'))
        if value is None:
            raise KeyError('{} not found in {}'.format(key, self.lmdb_path))
        return Image.open(io.BytesIO(value)).convert('RGB')


class CounterfactualDataset(Dataset):
    """Samples for L_CRS, read from PCHC records. Only the fields needed by `crs_mode` are
    loaded (pccr.pchc.CRS_MODES): (T_a, T_c, I_a, I_c) for 'pair', plus I_b for 'chain', and
    (T_a, I_a, I_b) for the 'no_cs' ablation."""

    SOURCES = {'img_a': 'pos_image', 'img_b': 'neg_image', 'img_c': 'fuse_path',
               'text_a': 'caption', 'text_c': 'new_caption'}

    def __init__(self, records, transform, image_root, max_words=72, crs_mode='pair'):
        self.records = records
        self.transform = transform
        self.image_root = image_root
        self.max_words = max_words
        self.fields = CRS_MODES[crs_mode]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        sample = {}
        for field in self.fields:
            value = r[self.SOURCES[field]]
            if field.startswith('img'):
                sample[field] = self.transform(_open_rgb(os.path.join(self.image_root, value)))
            else:
                sample[field] = pre_caption(value, self.max_words)
        return sample


class GalleryDataset(Dataset):
    """Gallery images of a RetrievalIndex (pccr/annotations.py), available as `.index`."""

    def __init__(self, index, transform, image_root):
        self.index = index
        self.transform = transform
        self.image_root = image_root

    def __len__(self):
        return len(self.index.image)

    def __getitem__(self, i):
        return self.transform(_open_rgb(os.path.join(self.image_root, self.index.image[i]))), i
