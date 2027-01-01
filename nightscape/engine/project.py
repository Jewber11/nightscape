"""Versioned recipes, anchored edits, source identity, and recovery."""
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

from .core import ProcessingError, publish_file
from .io import SUPPORTED

SCHEMA = 2


class Role(StrEnum):
    BOTH = 'Sky and foreground'
    SKY = 'Sky light'
    GROUND = 'Foreground'
    FOCUS = 'Foreground focus'
    HDR = 'Foreground bracket'
    DARK = 'Dark'
    BIAS = 'Bias'
    FLAT = 'Flat'
    DARK_FLAT = 'Dark flat'
    HA = 'Narrowband Ha'
    FINISHED = 'Finished stack'
    PANEL = 'Mosaic panel'


class Mode(StrEnum):
    FOREGROUND = 'Freeze foreground'
    SKY = 'Freeze sky'
    SKY_ONLY = 'Sky only'
    GROUND_ONLY = 'Foreground only'


SCOPES = ('Global', 'Sky', 'Foreground', 'Stars')
SETTINGS = {
    'exposure': (-8., 8., 0.), 'temperature': (-1., 1., 0.), 'tint': (-1., 1., 0.),
    'black': (-1., 1., 0.), 'white': (.01, 16., 1.), 'midpoint': (.1, 4., 1.),
    'contrast': (-1., 1., 0.), 'shadows': (-1., 1., 0.), 'highlights': (-1., 1., 0.),
    'saturation': (-1., 2., 0.), 'vibrance': (-1., 2., 0.), 'curve': (-1., 1., 0.),
    'dehaze': (-1., 1., 0.), 'hue': (-180., 180., 0.), 'chroma_denoise': (0., 1., 0.),
    'shadow_grade': (-1., 1., 0.), 'highlight_grade': (-1., 1., 0.),
    'ca_red': (-.015, .015, 0.), 'ca_blue': (-.015, .015, 0.),
    'stretch': (0., 100., 0.), 'mtf': (.02, .98, .5), 'texture': (-1., 1., 0.),
    'protect_shadows': (0., 1., 0.), 'protect_highlights': (0., 1., 0.), 'clarity': (-1., 1., 0.), 'denoise': (0., 1., 0.),
    'sharpen': (0., 1., 0.), 'vignette': (-2., 2., 0.),
    'red_emission': (0., 2., 0.), 'red_threshold': (0., 1., .01), 'red_scale': (1., 32., 3.),
    'red_noise': (0., 6., 1.5), 'ha_headroom': (0., 4., 1.), 'glow_redistribution': (0., 1., 0.),
    'ha_amount': (0., 2., 0.), 'ha_continuum': (.5, 1.5, 1.), 'ha_luminance': (0., 1., 0.),
    'glow': (0., 2., 0.), 'glow_radius': (1., 48., 7.), 'glow_threshold': (0., 2., .12),
    'glow_softness': (0., 1., .5), 'star_protection': (0., 1., 1.),
    'star_reduction': (0., 1., 0.), 'reduction_threshold': (0., 2., .12),
}


def fingerprint(path):
    path = Path(path)
    try:
        with path.open('rb') as stream:
            before = os.fstat(stream.fileno())
            digest = sha256()
            for chunk in iter(lambda: stream.read(1024**2), b''):
                digest.update(chunk)
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ProcessingError(f'{path.name} changed while it was being read.')
        return {'size': after.st_size, 'mtime_ns': after.st_mtime_ns, 'sha256': digest.hexdigest()}
    except OSError as exc:
        raise ProcessingError(f'Cannot read source {path}: {exc}') from exc


@dataclass
class Frame:
    id: str
    path: str
    identity: dict
    role: Role = Role.BOTH
    included: bool = True
    metadata: dict = field(default_factory=dict)
    group: str = ''
    focus: str = ''
    tracked: bool = False
    weight: float = 1.
    meteor: bool = False
    transfer: str = 'auto'
    session: str = ''

    def source(self, root=None):
        path = Path(self.path)
        if path.is_absolute():
            return path
        if root is None or not path.parts or path.parts[0] != 'assets' or '..' in path.parts:
            raise ProcessingError('A portable source path must stay inside the project assets folder.')
        result = (Path(root) / path).resolve()
        if not result.is_relative_to((Path(root) / 'assets').resolve()):
            raise ProcessingError('A portable source resolves outside the project assets folder.')
        return result

    def inspect(self, root=None, verify=False):
        source = self.source(root)
        try:
            stat = source.stat()
        except OSError as exc:
            raise ProcessingError(f'Source missing: {source.name}. Relink it in the frame list.') from exc
        old = self.identity
        if verify or (stat.st_size, stat.st_mtime_ns) != (old.get('size'), old.get('mtime_ns')):
            if fingerprint(source)['sha256'] != old.get('sha256'):
                raise ProcessingError(f'Source changed: {source.name}. Reimport the changed original or relink the saved copy.')
        return source

    def relink(self, path, replace=False):
        path = Path(path).resolve()
        identity = fingerprint(path)
        if not replace and identity['sha256'] != self.identity.get('sha256'):
            raise ProcessingError('The selected file does not match the saved source fingerprint.')
        self.path, self.identity = str(path), identity


@dataclass
class Stroke:
    anchor: str
    points: list[list[float]]
    radius: float
    label: str
    shape: str = 'brush'
    space: str = 'decoded'
    source: str = ''


@dataclass
class Recipe:
    mode: Mode = Mode.FOREGROUND
    method: str = 'Robust mean'
    sky_reference: str = ''
    ground_reference: str = ''
    sky_alignment: str = 'Stars'
    ground_alignment: str = 'Tripod'
    terrain_points: dict = field(default_factory=dict)
    foreground: str = 'Average'
    automatic_mask: bool = True
    imported_masks: dict = field(default_factory=dict)
    invert_mask: bool = False
    feather: float = 2.
    edge_shift: float = 0.
    matte_edges: bool = False
    normalize_sky: bool = False
    allow_mixed_sky_response: bool = False
    ground_session_only: bool = True
    lens_k1: float = 0.
    lens_k2: float = 0.
    lens_projection: str = 'Rectilinear'
    focal_pixels: float = 0.
    lens_profile: dict = field(default_factory=dict)
    sky_minutes: float = 0.
    sky_reference_only: bool = False
    memory_mib: int = 2048
    locked: list[str] = field(default_factory=list)
    pinned: dict = field(default_factory=dict)
    horizon_match: float = 0.
    adjustments: dict = field(default_factory=dict)
    edit_order: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    channel_levels: dict = field(default_factory=dict)
    mixers: dict = field(default_factory=dict)
    color_bands: dict = field(default_factory=dict)
    local_masks: dict = field(default_factory=dict)
    star_overrides: dict = field(default_factory=dict)
    red_samples: dict = field(default_factory=dict)
    gradient_samples: list[list[float]] = field(default_factory=list)
    gradient_anchor: str = ''
    color_gains: list[float] = field(default_factory=lambda: [1., 1., 1.])
    photometry_report: dict = field(default_factory=dict)
    sky_solution: dict = field(default_factory=dict)
    external_sky: dict = field(default_factory=dict)
    crop: list[float] = field(default_factory=list)
    rotation: float = 0.
    resize_width: int = 0
    capture_notes: str = ''

    def values(self, scope):
        return {key: self.adjustments.get(scope, {}).get(key, default) for key, (_, _, default) in SETTINGS.items()}


@dataclass
class Project:
    frames: list[Frame] = field(default_factory=list)
    recipe: Recipe = field(default_factory=Recipe)
    strokes: list[Stroke] = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)
    root: Path | None = None
    recovered: bool = False

    def add(self, paths):
        known = {frame.source(self.root).resolve() for frame in self.frames}
        additions = []
        for path in paths:
            path = Path(path).resolve()
            if path in known or path.suffix.lower() not in SUPPORTED:
                continue
            additions.append(Frame(uuid4().hex, str(path), fingerprint(path), metadata={"source_name": path.name}))
            known.add(path)
        self.frames.extend(additions)
        return additions

    def import_sky_mask(self, frame_id, path, expected_shape):
        from .masks import read_mask

        if not self.root or not self.lookup(frame_id):
            raise ProcessingError('Save the project and select an imported source before adding a PNG mask.')
        path = Path(path)
        read_mask(path, expected_shape)
        identity = fingerprint(path)
        root = self.root / 'assets'
        if root.is_symlink():
            raise ProcessingError('Mask assets must be inside the actual project assets directory.')
        asset = f"sky-mask-{identity['sha256']}.png"
        destination = root / asset
        copy_asset(path, destination, identity['sha256'])
        self.recipe.imported_masks[frame_id] = {'file': asset, 'sha256': identity['sha256']}

    def state(self):
        return {'schema': SCHEMA, 'frames': [asdict(frame) for frame in self.frames],
                'recipe': asdict(self.recipe), 'strokes': [asdict(stroke) for stroke in self.strokes],
                'snapshots': self.snapshots}

    def lookup(self, id_):
        return next((frame for frame in self.frames if frame.id == id_), None)

    def save(self, directory=None, *, portable=False):
        directory = Path(directory or self.root or '').resolve()
        if directory.suffix != '.nightscape':
            raise ProcessingError('Use a project directory ending in .nightscape.')
        primary = directory / 'project.json'
        if primary.exists():
            if primary.stat().st_size > 64 * 1024**2:
                raise ProcessingError('The existing project recipe exceeds the input limit.')
            try:
                state_on_disk = json.loads(primary.read_text(encoding='utf-8'))
            except (OSError, ValueError, UnicodeError) as exc:
                if not self.recovered or directory != self.root:
                    raise ProcessingError('The existing project recipe could not be read before saving.') from exc
            else:
                version = state_on_disk.get('schema') if isinstance(state_on_disk, dict) else None
                if type(version) is not int or version < 1 or version > SCHEMA:
                    raise ProcessingError(f'Unsupported project schema {version!r}. Existing files were preserved.')
        for name in ('masks', 'assets', 'cache', 'reports'):
            child = directory / name
            if child.is_symlink():
                raise ProcessingError(f'Project folder {name} must be a real directory.')
            child.mkdir(parents=True, exist_ok=True)
        state = self.state()
        if portable or directory != self.root:
            for frame, record in zip(self.frames, state['frames']):
                source = frame.source(self.root).resolve()
                record['path'] = str(source)
                if not portable:
                    continue
                source = frame.inspect(self.root, verify=True)
                relative = Path('assets') / (frame.id + source.suffix.lower())
                asset = directory / relative
                if asset.is_symlink():
                    raise ProcessingError('Project asset paths must point to regular files.')
                if not asset.exists() or fingerprint(asset)['sha256'] != frame.identity['sha256']:
                    with tempfile.NamedTemporaryFile(dir=asset.parent, delete=False) as stream:
                        temp = Path(stream.name)
                    try:
                        shutil.copy2(source, temp)
                        if fingerprint(temp)['sha256'] != frame.identity['sha256']:
                            raise ProcessingError('Source changed while copying the portable project.')
                        with temp.open('rb') as stream:
                            os.fsync(stream.fileno())
                        os.replace(temp, asset)
                    finally:
                        temp.unlink(missing_ok=True)
                record['path'] = relative.as_posix()
                record['identity'] = fingerprint(asset)
        if directory != self.root:
            for branch, pin in state['recipe']['pinned'].items():
                signature = pin.get('signature', '')
                if not self.root or branch not in ('sky', 'ground') or not re.fullmatch(r'[a-f0-9]{64}', signature):
                    raise ProcessingError('A kept branch has an invalid cache reference.')
                name = f'pin-{branch}-{signature}.npz'
                cache_source = self.root / 'cache' / name
                if not cache_source.is_file():
                    raise ProcessingError(f'Release the missing kept {branch} result before saving a copy.')
                copy_asset(cache_source, directory / 'cache' / name, fingerprint(cache_source)['sha256'])
            assets = [(entry['file'], entry['sha256']) for entry in state['recipe']['imported_masks'].values()]
            external = state['recipe']['external_sky']
            if external.get('asset'):
                assets.append((external['asset'], external.get('sha256')))
                if external.get('background_asset'):
                    assets.append((external['background_asset'], external.get('background_sha256')))
            for name, digest in assets:
                validate_asset_name(name)
                if not self.root:
                    raise ProcessingError('The saved mask or measured result has no source project.')
                copy_asset(self.root / 'assets' / name, directory / 'assets' / name, digest)
        atomic_json(directory / 'project.json', state)
        descriptor = directory / 'Open.nightscape-project'
        if not descriptor.exists():
            atomic_json(descriptor, {'nightscape_project': 1})
        for frame, record in zip(self.frames, state['frames']):
            frame.path, frame.identity = record['path'], record['identity']
        self.recipe.pinned = state['recipe']['pinned']
        self.root = directory
        self.recovered = False
        (directory / 'autosave.json').unlink(missing_ok=True)
        return directory

    def autosave(self):
        if self.root:
            atomic_json(self.root / 'autosave.json', self.state())


def validate_asset_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'sky-(?:tool-[a-f0-9]{64}\.fits|background-[a-f0-9]{64}\.fits|mask-[a-f0-9]{64}\.png)', name):
        raise ProcessingError('The recipe contains an invalid asset path.')


def copy_asset(source, target, digest):
    if source.is_symlink() or target.is_symlink() or fingerprint(source)['sha256'] != digest:
        raise ProcessingError('A project asset has changed, moved or points outside its asset path.')
    if target.exists() and fingerprint(target)['sha256'] == digest:
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copy2(source, temp)
        if fingerprint(temp)['sha256'] != digest:
            raise ProcessingError('The asset changed while it was being copied.')
        with temp.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, state, *, overwrite=True):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(state, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        publish_file(temporary, path, overwrite=overwrite)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def from_state(state, directory=None):
    if not isinstance(state, dict):
        raise ProcessingError('Expected a Nightscape project object.')
    version = state.get('schema')
    if type(version) is not int or version < 1 or version > SCHEMA:
        raise ProcessingError(f'Unsupported project schema {version!r}. This build supports schemas 1–{SCHEMA}.')
    try:
        recipe_data = dict(state.get('recipe', {}))
        if version == 1:
            recipe_data.setdefault('adjustments', {'Global': state.get('adjustments', {})})
        recipe = Recipe(**recipe_data)
        recipe.mode = Mode(recipe.mode)
        frames = []
        ids = set()
        for record in state.get('frames', []):
            frame = Frame(**record)
            frame.role = Role(frame.role)
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', frame.id) or frame.id in ids:
                raise ValueError('Invalid or duplicate source ID')
            if not math.isfinite(frame.weight) or not 0 < frame.weight <= 1.e6:
                raise ValueError('Frame weights must be finite and positive')
            if frame.transfer not in {'auto', 'linear', 'srgb'}:
                raise ValueError('Invalid input transfer function')
            if not isinstance(frame.session, str) or len(frame.session) > 100 or any(ord(char) < 32 for char in frame.session):
                raise ValueError('A capture session name must fit on one line of up to 100 characters.')
            frame.source(directory)
            frames.append(frame)
            ids.add(frame.id)
        for scope, values in recipe.adjustments.items():
            if scope not in SCOPES:
                raise ValueError('Invalid adjustment scope')
            for key, value in values.items():
                if key not in SETTINGS or type(value) not in (float, int) or not SETTINGS[key][0] <= value <= SETTINGS[key][1]:
                    raise ValueError(f'Invalid adjustment value for {key}')
        for scope, channels in recipe.curves.items():
            if scope not in SCOPES:
                raise ValueError('Invalid curve scope')
            for channel, points in channels.items():
                if channel not in {'Luminance', 'Red', 'Green', 'Blue'} or len(points) < 2 or any(
                        len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
                    raise ValueError('Invalid curve points')
                if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
                    raise ValueError('Curve inputs must strictly increase')
        for source, asset in recipe.imported_masks.items():
            if source not in ids or not re.fullmatch(r'sky-mask-[a-f0-9]{64}\.png', asset.get('file', '')) or not re.fullmatch(r'[a-f0-9]{64}', asset.get('sha256', '')):
                raise ValueError('Invalid anchored PNG mask asset')
        for source, pair in recipe.terrain_points.items():
            points = pair.get('points', [])
            if (source not in ids or pair.get('target') not in ids or not 3 <= len(points) <= 150 or
                    any(len(point) != 4 or not all(math.isfinite(value) for value in point) for point in points)):
                raise ValueError('Invalid source-anchored terrain control points')
        for source, records in recipe.star_overrides.items():
            if source not in ids or not isinstance(records, list) or len(records) > 1000:
                raise ValueError('Invalid sky-reference star overrides')
            for record in records:
                point = record.get('point', [])
                if (len(point) != 2 or not all(math.isfinite(value) and 0 <= value < 100_000 for value in point) or
                        not isinstance(record.get('include'), bool)):
                    raise ValueError('Invalid sky-reference star override or pixel coordinate')
        for source, points in recipe.red_samples.items():
            if (source not in ids or not isinstance(points, list) or not 0 < len(points) <= 64 or
                    any(len(point) != 2 or not all(math.isfinite(value) and 0 <= value < 160_000 for value in point)
                        for point in points)):
                raise ValueError('Invalid sky-reference red continuum samples.')
        from .edit import validated_edit_order
        for scope, order in recipe.edit_order.items():
            if scope not in SCOPES or not isinstance(order, list):
                raise ValueError('Invalid edit order scope or operation list.')
            validated_edit_order(order)
        if not 0 <= recipe.horizon_match <= 1:
            raise ValueError('Horizon match strength must be between zero and one.')
        for scope, channels in recipe.channel_levels.items():
            if scope not in SCOPES or len(channels) != 3:
                raise ValueError('Invalid scoped channel levels')
            for values in channels:
                if len(values) != 3 or not all(math.isfinite(value) for value in values):
                    raise ValueError('Each channel level requires finite black, midpoint and white values')
                black, midpoint, white = values
                if not -1 <= black <= 1 or not .1 <= midpoint <= 4 or not .01 <= white <= 16 or white <= black:
                    raise ValueError('Channel level parameters are out of range')
        for scope, matrix in recipe.mixers.items():
            if scope not in SCOPES or len(matrix) != 3 or any(len(row) != 3 or any(not -4 <= value <= 4 for value in row) for row in matrix):
                raise ValueError('Invalid scoped RGB channel mixer')
        for scope, bands in recipe.color_bands.items():
            if scope not in SCOPES or len(bands) != 6 or any(len(row) != 3 or any(not -1 <= value <= 1 for value in row) for row in bands):
                raise ValueError('Invalid scoped HSL mixer')
        mask_keys = {'Linear': 4, 'Radial': 4, 'Luminance': 3, 'Color': 3, 'Brush': 1}
        for scope, masks in recipe.local_masks.items():
            if scope not in SCOPES or len(masks) > 1024:
                raise ValueError('Invalid local edit mask scope or count')
            for mask in masks:
                params = mask.get('values', [])
                if (mask.get('kind') not in mask_keys or len(params) != mask_keys[mask['kind']] or
                        any(not math.isfinite(value) for value in params) or mask.get('anchor') not in ids or
                        mask.get('combine') not in {'Replace', 'Add', 'Intersect', 'Subtract'}):
                    raise ValueError('Invalid local edit mask')
                if mask['kind'] == 'Brush':
                    points = mask.get('points', [])
                    if (not 0 < params[0] <= 32_768 or not 0 < len(points) <= 200_000 or
                            any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points)):
                        raise ValueError('Invalid local edit brush geometry')
        if not 32 <= recipe.memory_mib <= 65_536:
            raise ValueError('Memory budget must be 32–65,536 MiB')
        if recipe.method not in {'Mean', 'Median', 'Robust mean'} or recipe.foreground not in {'Average', 'Focus', 'HDR', 'Exposure fusion', 'Focus + HDR'}:
            raise ValueError('Unknown integration or foreground operation')
        if recipe.sky_alignment not in {'Stars', 'Camera rotation', 'Fixed'} or recipe.ground_alignment not in {'Tripod', 'Features'}:
            raise ValueError('Unknown registration mode')
        if recipe.lens_projection not in {'Rectilinear', 'Equidistant'}:
            raise ValueError('Unknown lens projection')
        if not isinstance(recipe.lens_profile, dict):
            raise ValueError('A saved lens profile must be an object.')
        if recipe.lens_profile:
            from .lens_profiles import lens_profile
            lens_profile(recipe.lens_profile)
        if not 0 <= recipe.feather <= 64 or not -64 <= recipe.edge_shift <= 64:
            raise ValueError('Mask feather or shift is outside its supported range')
        if not isinstance(recipe.matte_edges, bool):
            raise ValueError('Edge matting expects a Boolean value')
        if not isinstance(recipe.allow_mixed_sky_response, bool) or not isinstance(recipe.ground_session_only, bool):
            raise ValueError('Capture session options expect Boolean values.')
        if any(not math.isfinite(x) for x in (recipe.lens_k1, recipe.lens_k2, recipe.focal_pixels, recipe.rotation, recipe.sky_minutes)):
            raise ValueError('Invalid geometry or time setting')
        strokes = [Stroke(**stroke) for stroke in state.get('strokes', [])]
        for stroke in strokes:
            if stroke.anchor not in ids or stroke.space != 'decoded' or stroke.shape not in {'brush', 'polygon'}:
                raise ValueError('Invalid stroke anchor, space, or shape')
            if stroke.label not in {'sky', 'ground', 'erase', 'focus', 'motion',
                                    'trail-keep', 'trail-reject', 'trail-erase'} or not 0 < stroke.radius <= 32768:
                raise ValueError('Invalid stroke operation or radius')
            if not stroke.points or len(stroke.points) > 200_000 or any(
                    len(point) != 2 or not all(math.isfinite(value) for value in point) for point in stroke.points):
                raise ValueError('Invalid stroke coordinates')
        return Project(frames, recipe, strokes, state.get('snapshots', {}), directory)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ProcessingError(f'Invalid project data: {exc}') from exc


def load_project(directory, recover=True):
    directory = Path(directory).resolve()
    if directory.is_file() and directory.suffix == '.nightscape-project':
        try:
            if directory.stat().st_size > 1024 or json.loads(directory.read_text()) != {'nightscape_project': 1}:
                raise ValueError('Invalid descriptor')
        except (ValueError, OSError) as exc:
            raise ProcessingError('This project descriptor is invalid.') from exc
        directory = directory.parent
    if directory.is_file() and directory.name == 'project.json':
        directory = directory.parent
    primary, journal = directory / 'project.json', directory / 'autosave.json'

    def read(path):
        try:
            if path.stat().st_size > 64 * 1024**2:
                raise ProcessingError('Project recipe exceeds the 64 MiB input limit.')
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ProcessingError(f'Could not read {path.name}: {exc}') from exc

    project = None
    if primary.exists():
        try:
            state = read(primary)
        except ProcessingError:
            if not recover or not journal.exists():
                raise
        else:
            project = from_state(state, directory)
            if not recover or not journal.exists() or journal.stat().st_mtime_ns < primary.stat().st_mtime_ns:
                return project
    elif not recover or not journal.exists():
        raise ProcessingError(f'No project.json found in {directory}.')
    try:
        recovered = from_state(read(journal), directory)
    except ProcessingError:
        if project is None:
            raise
        return project
    recovered.recovered = True
    return recovered
