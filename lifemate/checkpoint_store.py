"""Versioned checkpoints: publish a completed generation using an atomic symlink.

Previous generations remain available; this never deletes the current checkpoint.
Linux/macOS local filesystems only (the project's CUDA training environment).
"""
import json
import os
from pathlib import Path
import uuid


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_checkpoint(pointer, writer):
    pointer = Path(pointer)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    # Existing legacy directories remain untouched. Migrate explicitly, not by deletion.
    if pointer.exists() and not pointer.is_symlink():
        raise ValueError('legacy resume directory: use a fresh output directory or migrate explicitly')
    generation = pointer.parent / ('.resume-' + uuid.uuid4().hex)
    generation.mkdir()
    writer(generation)
    if not (generation / 'state.pt').is_file():
        raise ValueError('checkpoint writer did not produce state.pt')
    files = sorted(p for p in generation.rglob('*') if p.is_file())
    for p in files:
        with p.open('rb') as f:
            os.fsync(f.fileno())
    (generation / 'READY.json').write_text(json.dumps({'files': [str(p.relative_to(generation)) for p in files]})+'\n')
    with (generation / 'READY.json').open('rb') as f:
        os.fsync(f.fileno())
    sync_directory(generation)
    temporary = pointer.with_name('.resume-link-' + uuid.uuid4().hex)
    temporary.symlink_to(generation.name, target_is_directory=True)
    os.replace(temporary, pointer)
    sync_directory(pointer.parent)
    return generation
