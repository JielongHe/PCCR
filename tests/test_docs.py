"""The functions, scripts and config keys named in the documentation exist."""
import ast
import os
import re
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*path):
    with open(os.path.join(ROOT, *path), encoding='utf-8') as f:
        return f.read()


def definitions(path):
    names = set()
    for node in ast.parse(read(path)).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        if isinstance(node, ast.ClassDef):
            names |= {'{}.{}'.format(node.name, m.name) for m in node.body if isinstance(m, ast.FunctionDef)}
    return names


class PaperToCode(unittest.TestCase):
    DOC = read('docs', 'paper_to_code.md')

    def test_functions(self):
        refs = re.findall(r'`([\w/]+\.py):([\w.]+)`', self.DOC)
        self.assertGreater(len(refs), 30)
        for path, name in refs:
            self.assertIn(name, definitions(path), path)

    def test_equations_complete(self):
        numbers = set()
        for start, end in re.findall(r'\((\d+)\)(?:(?:-|, )\((\d+)\))?', ' '.join(
                line.split('|')[1] for line in self.DOC.splitlines() if line.startswith('| Eq.'))):
            numbers |= set(range(int(start), int(end or start) + 1))
        self.assertEqual(numbers, set(range(1, 23)))

    def test_options(self):
        sources = ''.join(read(p) for p in ('train.py', 'tools/pchc_mine.py', 'tools/pchc_verify.py', 'tools/crrm_retrieve.py'))
        for option in set(re.findall(r'(--\w+)', self.DOC)):
            name = option[2:]
            self.assertTrue("'{}'".format(option) in sources or "('{}', ".format(name) in sources, option)

    def test_scripts(self):
        for text in (self.DOC, read('README.md')):
            for path in re.findall(r'(?:scripts|tools|configs)/\w+\.(?:sh|py|yaml)', text):
                self.assertTrue(os.path.isfile(os.path.join(ROOT, path)), path)

    def test_config_keys(self):
        cfg = yaml.safe_load(read('configs', 'cuhk.yaml'))
        for block, key in re.findall(r'`(pchc|crrm)\.(\w+)`', self.DOC):
            self.assertIn(key, cfg[block])


if __name__ == '__main__':
    unittest.main()
