# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Build the local ToolRet archive from the revisions used in Exp4."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from huggingface_hub import snapshot_download

from exp4 import INPUT, QUERIES, SOURCES, TOOLS


# Hash the unpacked files in name order so ZIP timestamps do not matter.
DIGEST = 'ca893d3762b45804bb54803e1a0376c5c407469c7a4adb03a9653234ab4a1623'


def verify(files):
    digest = sha256()
    for name in sorted(files):
        digest.update(files[name])
    if digest.hexdigest() != DIGEST:
        raise ValueError('ToolRet data differs from the Exp4 snapshot')


def prepare(path):
    if path.exists():
        with ZipFile(path) as archive:
            verify({name: archive.read(name) for name in archive.namelist()})
        return

    files = {}
    for split, revision, folders in [('queries', QUERIES, SOURCES), ('tools', TOOLS, ['code'])]:
        root = snapshot_download(
            'mangopy/ToolRet-' + split.title(), repo_type='dataset', revision=revision,
            allow_patterns=[f'{folder}/{split}-*.parquet' for folder in folders], token=False)
        for folder in folders:
            source, = (Path(root) / folder).glob(f'{split}-*.parquet')
            name = 'tools.parquet' if split == 'tools' else f'queries-{folder}.parquet'
            files[name] = source.read_bytes()

    verify(files)
    with ZipFile(path, 'x', ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


if __name__ == '__main__':
    prepare(INPUT)
    print('Verified:', INPUT)
