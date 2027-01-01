"""Portable scoped finishing settings shared by the desktop and batch runner."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .core import ProcessingError
from .project import SCOPES, Project, atomic_json, from_state


PRESET_FIELDS = ('adjustments', 'curves', 'mixers', 'color_bands', 'channel_levels', 'edit_order')


@dataclass(frozen=True)
class ScopedPreset:
    scope: str
    settings: dict
    name: str
    digest: str


def save_scoped_preset(path, recipe, scope):
    if scope not in SCOPES:
        raise ProcessingError('Choose a photographic edit scope for the preset.')
    settings = {key: getattr(recipe, key)[scope] for key in PRESET_FIELDS if getattr(recipe, key).get(scope)}
    atomic_json(path, {'version': 1, 'scope': scope, 'settings': settings})


def read_scoped_preset(path):
    path = Path(path)
    with path.open('rb') as stream:
        data = stream.read(128_001)
    if len(data) > 128_000:
        raise ProcessingError(f'{path.name} exceeds the 128 KB scoped preset limit.')
    try:
        payload = json.loads(data.decode('utf-8'))
        scope, settings = payload['scope'], payload['settings']
        if payload['version'] != 1 or scope not in SCOPES or not isinstance(settings, dict):
            raise ValueError('Expected a version 1 scoped preset.')
        if any(key not in PRESET_FIELDS for key in settings):
            raise ValueError('Scoped presets contain only portable finishing controls.')
        preset = ScopedPreset(scope, settings, path.name, sha256(data).hexdigest())
        apply_scoped_presets(Project(), (preset,))
    except (KeyError, TypeError, ValueError, ProcessingError) as exc:
        raise ProcessingError(f'Could not use preset {path.name}: {exc}') from exc
    return preset


def apply_scoped_presets(project, presets):
    if not presets:
        return project
    state = project.state()
    recipe = state['recipe']
    for preset in presets:
        for key, value in preset.settings.items():
            if preset.scope in recipe['locked'] and value != recipe[key].get(preset.scope):
                raise ProcessingError(f'{preset.name} would change the locked {preset.scope} edit scope.')
            recipe[key][preset.scope] = deepcopy(value)
    applied = from_state(state, project.root)
    applied.recovered = project.recovered
    return applied
