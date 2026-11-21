#!/usr/bin/env python3
"""Inventory and archive the complete authored source and developer handoff."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.idea', '__pycache__', 'node_modules', '.gradle', 'build'}

def included(path):
    rel = path.relative_to(ROOT)
    return path.is_file() and not any(p in SKIP for p in rel.parts) and path.name != '.DS_Store'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='ZIP output outside the source directory')
    args = parser.parse_args()
    target = args.archive.expanduser().resolve()
    if target == ROOT or ROOT in target.parents:
        parser.error('Choose an output path outside the source directory.')
    if not (ROOT / 'docs/Photo_Measure_Developer_Handoff.docx').is_file():
        parser.error('Place the reviewed Word handoff in docs before packaging.')
    items = []
    for p in sorted(ROOT.rglob('*')):
        if included(p) and p.name != 'FILE_MANIFEST.json':
            data = p.read_bytes()
            items.append({'path': p.relative_to(ROOT).as_posix(), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    manifest = {'format': 'photo-measure-source-manifest/1', 'appVersion': '0.2.0',
                'scope': 'Authored source and handoff; platform SDK dependencies are not bundled.', 'files': items}
    (ROOT / 'FILE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for p in sorted(ROOT.rglob('*')):
            if included(p): archive.write(p, 'photo-measure-app/' + p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad: raise RuntimeError('Corrupt archive member: ' + bad)
        for item in items:
            data = archive.read('photo-measure-app/' + item['path'])
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise RuntimeError('Archive mismatch: ' + item['path'])
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(target.suffix + '.sha256').write_text(digest + '  ' + target.name + '\n')
    print(json.dumps({'archive': str(target), 'files': len(items) + 1, 'bytes': target.stat().st_size, 'sha256': digest}))

if __name__ == '__main__': main()
