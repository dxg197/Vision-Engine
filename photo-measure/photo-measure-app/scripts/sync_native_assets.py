#!/usr/bin/env python3
"""Copy the complete shared app into both native projects. No downloads required."""
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
web=root/'web'
targets=[root/'native/ios/PhotoMeasure/Resources/www',root/'native/android/app/src/main/assets/www']
if not (web/'index.html').is_file():
    raise SystemExit('The complete web directory is required.')
for target in targets:
    target.mkdir(parents=True,exist_ok=True)
    shutil.copytree(web,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.DS_Store','__pycache__'))
    files=sum(p.is_file() for p in target.rglob('*'))
    print(f'{target.relative_to(root)}: {files} files synchronized')
