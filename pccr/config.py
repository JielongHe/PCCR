"""YAML config loading shared by train.py and the tools."""
import copy
import os

import yaml

# PyYAML reads "1e-5" (no dot) as a string; coerce the numeric keys we rely on.
_FLOAT_KEYS = ('init_lr', 'min_lr', 'weight_decay')
# Paths given relative to data_root.
_DATA_KEYS = ('image_root', 'ann_file', 'json_path', 'lmdb_path', 'keys_path')


def load_config(path, legacy=False, data_root=None):
    """Load a dataset config.

    data_root overrides the `data_root` of the file; dataset paths are resolved against it.
    legacy=True copies the `legacy_preset` block over the paper setting (see the README).
    """
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for key in _FLOAT_KEYS:
        if isinstance(cfg.get(key), str):
            cfg[key] = float(cfg[key])
    for block in ('legacy', 'pchc', 'crrm'):
        cfg[block] = cfg.get(block) or {}

    root = data_root or cfg.get('data_root') or '.'
    cfg['data_root'] = root
    for key in _DATA_KEYS:
        if cfg.get(key):
            cfg[key] = os.path.join(root, cfg[key])
    if cfg['pchc'].get('parsing_root'):
        cfg['pchc']['parsing_root'] = os.path.join(root, cfg['pchc']['parsing_root'])

    preset = copy.deepcopy(cfg.pop('legacy_preset', None) or {})
    if legacy:
        cfg['pchc'].update(preset.pop('pchc', {}))
        cfg['legacy'].update(preset)
    return cfg
