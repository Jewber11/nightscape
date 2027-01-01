"""Project-local immutable decode cache and resumable integration arrays."""
from copy import copy
import fcntl
from hashlib import sha256
import json
import mmap
from pathlib import Path
import os
import shutil
import tempfile

import numpy as np

from .core import Image, ProcessingError
from .io import load_image
from .project import atomic_json

CACHE_REVISION = 5
# Only derived scratch products with engine-controlled names are managed here.
FIELDS = {'rgb': ('f4', 3), 'variance': ('f4', 3), 'coverage': ('u2', 0), 'rejected': ('u2', 0),
          'weight': ('f4', 0), 'effective': ('f4', 0)}

def drop_mapped_pages(*arrays):
    """Release resident mappings once a processing stage finishes using their data."""
    for array in arrays:
        if isinstance(array, np.memmap):
            try:
                array._mmap.madvise(mmap.MADV_DONTNEED)
            except (AttributeError, OSError, ValueError):
                continue



def safe_cache_root(project):
    root = project.root / 'cache' if project.root else None
    return root if root and root.is_dir() and not root.is_symlink() else None


def source_key(frame):
    return sha256(f'{CACHE_REVISION}:{frame.identity.get("sha256")}:{frame.transfer}'.encode()).hexdigest()


def read_json(path):
    if path.stat().st_size > 4_000_000 or path.is_symlink():
        raise ValueError('Unusable cache state')
    return json.loads(path.read_text())


def open_array(directory, name, size, dtype, mode='r'):
    path = directory / (name + '.npy')
    if path.is_symlink() or (mode == 'r+' and path.stat().st_nlink != 1):
        raise ValueError('Unexpected cache path')
    array = np.load(path, mmap_mode=mode, allow_pickle=False, max_header_size=8192)
    if array.shape != size or array.dtype != np.dtype(dtype) or not array.flags.c_contiguous:
        raise ValueError('Unexpected cache array layout')
    return array


def cached_decoder_arrays(directory, key, encoded_shape):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Unexpected cache directory')
    state = read_json(directory / 'stamp.json')
    shape = tuple(state['shape'])
    compatible = (len(shape) == 2 and 0 < min(shape) and
                  all(a <= b for a, b in zip(sorted(shape), sorted(encoded_shape))))
    if state['revision'] != CACHE_REVISION or state['key'] != key or not compatible:
        raise ValueError('Unexpected cache source identity')
    return state, open_array(directory, 'rgb', (*shape, 3), 'f4'), open_array(directory, 'valid', shape, 'bool')


def decoding_space(cache_root, frames, shapes):
    unique = {source_key(frame): shapes[frame.id] for frame in frames}
    create_bytes, active = 0, set()
    for key, shape in unique.items():
        directory = f'decoded-{key}'
        if cache_root is not None:
            try:
                cached_decoder_arrays(cache_root / directory, key, shape)
                active.add(directory)
                continue
            except (OSError, ValueError, TypeError, KeyError):
                pass
        create_bytes += shape[0]*shape[1]*13
    return create_bytes, active


def checkpoint_space(cache_root, signature, shape):
    """Estimate the space for a fresh set of integration arrays or reuse a checked layout."""
    directory = cache_root / f'integration-{signature}'
    try:
        if directory.is_symlink():
            raise ValueError('Unexpected integration cache directory')
        stamp = read_json(directory / 'resume.json')
        if stamp['revision'] != CACHE_REVISION or stamp['shape'] != list(shape):
            raise ValueError('Unexpected integration cache state')
        for name, (dtype, channels) in FIELDS.items():
            open_array(directory, name, shape + ((channels,) if channels else ()), dtype)
        return 0
    except (OSError, ValueError, TypeError, KeyError):
        plane_bytes = sum(np.dtype(dtype).itemsize * (channels or 1) for dtype, channels in FIELDS.values())
        return shape[0]*shape[1]*plane_bytes


def trim_decoded(cache_root, target_bytes, keep):
    entries = []
    for path in cache_root.glob('decoded-*'):
        if path.is_symlink() or not path.is_dir() or len(path.name) != 72:
            continue
        try:
            sizes = [(path / (name + '.npy')).stat().st_size for name in ('rgb', 'valid')]
            entries.append((path.stat().st_mtime_ns, sum(sizes), path))
        except OSError:
            continue
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= target_bytes:
            break
        if path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)
            total -= size


class SourceCache:
    def __init__(self, root, working, expected_bytes, memory_mib, *, pending_bytes=None, active=()):
        self.root = root
        self.working = working
        self.entries = {}
        self.new_bytes = 0
        if root:
            cap = max(2*1024**3, min(90*1024**3, max(expected_bytes*2, memory_mib*1024**2*5)))
            trim_decoded(root, max(0, cap-(expected_bytes if pending_bytes is None else pending_bytes)), active)

    def load(self, frame, path, shape, job):
        key = source_key(frame)
        if key in self.entries:
            return self.fork(key)
        directory = None if self.root is None else self.root / f'decoded-{key}'
        if directory and not directory.is_symlink() and directory.is_dir():
            try:
                state, rgb, valid = cached_decoder_arrays(directory, key, shape)
                image = Image(rgb, valid, metadata=state.get('metadata', {}), domain=state['domain'],
                              white_balance=state['white_balance'], color_space=state['color_space'])
                image.rgb = rgb
                if np.shares_memory(image.valid, valid):
                    image.valid = valid
                drop_mapped_pages(rgb, valid)
                directory.touch()
                self.entries[key] = image
                return self.fork(key)
            except (OSError, ValueError, TypeError, KeyError):
                directory = None
        image = load_image(path, job, frame.transfer)
        if self.working:
            folder = self.root if directory else self.working
            job.check()
            if shutil.disk_usage(folder).free < image.rgb.nbytes + image.valid.nbytes + 64*1024**2:
                raise ProcessingError('Insufficient scratch space to cache the decoded image.')
            staging = Path(tempfile.mkdtemp(prefix='decode-active-', dir=folder))
            try:
                np.save(staging / 'rgb.npy', image.rgb, allow_pickle=False)
                np.save(staging / 'valid.npy', image.valid, allow_pickle=False)
                stamp = {'revision': CACHE_REVISION, 'key': key, 'shape': image.shape, 'metadata': image.metadata,
                         'domain': image.domain, 'white_balance': image.white_balance, 'color_space': image.color_space}
                atomic_json(staging / 'stamp.json', stamp)
                if directory:
                    if directory.is_symlink():
                        raise ProcessingError('The decode cache path must not be a symlink.')
                    try:
                        staging.rename(directory)
                    except OSError:
                        if not directory.is_dir() or directory.is_symlink():
                            raise
                        directory = staging
                else:
                    directory = staging
                image.rgb = open_array(directory, 'rgb', (*image.shape, 3), 'f4')
                image.valid = open_array(directory, 'valid', image.shape, 'bool')
                self.new_bytes += image.rgb.nbytes + image.valid.nbytes
            finally:
                if staging.exists() and directory != staging:
                    shutil.rmtree(staging, ignore_errors=True)
        self.entries[key] = image
        return self.fork(key)

    def fork(self, key):
        result = copy(self.entries[key])
        result.metadata = result.metadata.copy()
        return result


class Checkpoint:
    def __init__(self, root, signature, dimensions, source_ids):
        self.shape, self.ids = dimensions, source_ids
        self.path = root / f'integration-{signature}'
        if self.path.is_symlink():
            raise ProcessingError('Integration checkpoint path is a symlink.')
        self.path.mkdir(exist_ok=True)
        lock_path = self.path / '.lock'
        if lock_path.is_symlink():
            raise ProcessingError('Integration checkpoint lock path is a symlink.')
        self.lock = lock_path.open('ab')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            raise ProcessingError('This project branch is already integrating in another process.') from exc

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lock.close()

    def arrays(self):
        header = {'revision': CACHE_REVISION, 'shape': list(self.shape), 'sources': list(self.ids)}
        filename = self.path / 'resume.json'
        try:
            data = read_json(filename)
            if any(data.get(key) != value for key, value in header.items()):
                raise ValueError('Stale integration layout')
            arrays = {name: open_array(self.path, name, self.shape + ((channels,) if channels else ()), dtype, 'r+')
                      for name, (dtype, channels) in FIELDS.items()}
            start, rejected = data['row'], np.asarray(data['rejected'], 'i8')
            if type(start) is not int or not 0 <= start <= self.shape[0] or rejected.shape != (len(self.ids),):
                raise ValueError('Invalid integration position')
            return arrays, start, rejected
        except (ValueError, TypeError, OSError, KeyError):
            filename.unlink(missing_ok=True)
        arrays = {}
        for name, (dtype, channels) in FIELDS.items():
            path = self.path / (name + '.npy')
            shape = self.shape + ((channels,) if channels else ())
            with tempfile.NamedTemporaryFile(dir=self.path, suffix='.npy', delete=False) as stream:
                temporary = Path(stream.name)
            try:
                initialized = np.lib.format.open_memmap(temporary, 'w+', dtype=dtype, shape=shape)
                del initialized
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            arrays[name] = open_array(self.path, name, shape, dtype, 'r+')
        return arrays, 0, np.zeros(len(self.ids), 'i8')

    def save(self, arrays, row, rejection):
        for array in arrays.values():
            array.flush()
        atomic_json(self.path / 'resume.json', {'revision': CACHE_REVISION, 'shape': list(self.shape),
                                               'sources': list(self.ids), 'row': row, 'rejected': rejection.tolist()})
