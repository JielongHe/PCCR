"""Contact sheet of PCHC samples (Sec. 4.7 / Fig. 5): anchor I_a, hard negative I_b and
counterfactual image I_c with T_a and T_c, one sample per row. Needs only Pillow.

    python tools/pchc_visualize.py --config configs/cuhk.yaml --num 6 --output pchc_samples.png
"""
import argparse
import os
import random
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PIL import Image, ImageDraw, ImageFont

from pccr.annotations import load_pchc_records
from pccr.config import load_config
from pccr.pchc import canonical_part


def load_font(size, path=None):
    for name in filter(None, (path, 'times.ttf', 'DejaVuSerif.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def row(record, image_root, size, text_width, font):
    w, h = size
    pad, label_h, line_h = 12, font.size + 8, font.size + 4
    canvas = Image.new('RGB', (3 * (w + pad) + text_width + pad, h + label_h + pad), 'white')
    draw = ImageDraw.Draw(canvas)
    columns = (('pos_image', 'Anchor image'), ('neg_image', 'Hard negative'), ('fuse_path', 'Counterfactual'))
    for i, (key, label) in enumerate(columns):
        x = pad + i * (w + pad)
        canvas.paste(Image.open(os.path.join(image_root, record[key])).convert('RGB').resize(size, Image.LANCZOS), (x, label_h))
        draw.text((x + w / 2, label_h / 2), label, fill='black', font=font, anchor='mm')
    x, y = 3 * (w + pad) + pad, label_h
    blocks = [('Original text: ' + record['caption'].strip(), 'black'),
              ('Edited text: ' + record['new_caption'].strip(), 'black'),
              ('{}: {} -> {}'.format(canonical_part(record['selected_part']).replace('_', ' '),
                                     record['caption_attribute'], record['neg_caption_attribute']), '#b00020')]
    chars = max(20, int(text_width / (font.size * 0.5)))
    for text, color in blocks:
        for line in textwrap.wrap(text, chars):
            draw.text((x, y), line, fill=color, font=font)
            y += line_h
        y += line_h // 2
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root')
    parser.add_argument('--records', help='default: pchc_file of the config')
    parser.add_argument('--index', type=int, nargs='*', help='usable records to show (default: a random sample)')
    parser.add_argument('--num', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--font', help='.ttf file')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    cfg = load_config(args.config, data_root=args.data_root)
    records = load_pchc_records(args.records or cfg['pchc_file'])
    index = args.index or sorted(random.Random(args.seed).sample(range(len(records)), min(args.num, len(records))))
    font = load_font(16, args.font)
    rows = [row(records[i], cfg['image_root'], (112, 280), 460, font) for i in index]
    sheet = Image.new('RGB', (rows[0].width, sum(r.height for r in rows)), 'white')
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(args.output)
    print('records {} -> {}'.format(index, args.output))


if __name__ == '__main__':
    main()
