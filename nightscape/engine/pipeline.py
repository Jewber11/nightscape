"""Shared processing stages for desktop and headless execution."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .apertures import projected_fluxes
from .calibration import calibrate
from .cache import CACHE_REVISION, SourceCache, checkpoint_space, decoding_space, drop_mapped_pages, safe_cache_root
from .core import Cancelled, Coordinates, Image, Job, ProcessingError, Space, luminance
from .edit import astronomical, ha_signal_view, local_mask, output_geometry, red_nebula_view, star_signal, tonal
from .foreground import align_sources, focus_fuse, hdr_merge
from .geometry import Lens, Mapping, Stars, detect_stars, ground_fit, manual_ground_fit, sky_fit, stellar_optics
from .ha import HaMeasurement, filter_identity, measure_ha, narrowband_gain
from .horizon import HorizonMatch, apply_horizon_match, fit_horizon_match
from .integration import Contribution, Integration, integrate
from .io import RAW, load_image, peek_shape
from .lens_profiles import lens_profile
from .masks import TRAIL_STROKES, Selection, automatic_sky, make_selection, propagate, project_mask, trail_marks
from .numerics import grid, sample
from .panorama_time import capture_local_time, capture_timestamp
from .project import Mode, Role, atomic_json
from .sky_sessions import capture_session, check_sky_response, separate_sessions, stellar_throughput
from .transients import TrailReview

SKY_ROLES = {Role.BOTH, Role.SKY, Role.FINISHED, Role.PANEL}
GROUND_ROLES = {Role.BOTH, Role.GROUND, Role.FOCUS, Role.HDR, Role.FINISHED, Role.PANEL}
CALIBRATION_ROLES = {Role.DARK, Role.BIAS, Role.FLAT, Role.DARK_FLAT}


@dataclass
class Masters:
    sky: Integration | None
    ground: Integration | None
    selection: Selection | None
    sky_to_ground: Mapping | None = None
    ha: Image | None = None
    focus_sources: np.ndarray | None = None
    motion: np.ndarray | None = None
    report: dict = field(default_factory=dict)
    project_root: Path | None = None
    horizon: HorizonMatch | None = None
    trail_reviews: dict[str, TrailReview] = field(default_factory=dict)
    ha_measurement: HaMeasurement | None = None


def quality(stars, image, ground_mask):
    good = ~stars.saturated
    ground = ground_mask & image.valid
    gray = image.rgb[::3, ::3, 1].astype('f4', copy=False)
    sharpness = 0.
    if min(gray.shape) >= 2 and ground[::3, ::3].any():
        dy, dx = np.gradient(gray)
        sharpness = float(np.sqrt(np.mean((dx*dx + dy*dy)[ground[::3, ::3]])))
    status = []
    if len(stars.points) < 5:
        status.append('few identifiable stars')
    if good.any() and np.median(stars.elongation[good]) > 1.65:
        status.append('elongated stars')
    if stars.saturated.sum() > max(2, good.sum()*.25):
        status.append('many saturated stars')
    return {'stars': len(stars.points), 'stellar_size': float(np.median(stars.size[good])) if good.any() else None,
            'elongation': float(np.median(stars.elongation[good])) if good.any() else None,
            'median_stellar_flux': float(np.median(stars.flux[good])) if good.any() else None,
            'saturated': int(stars.saturated.sum()), 'noise': stars.noise, 'background': stars.background,
            'ground_sharpness': sharpness, 'review': status, 'stellar_field': stellar_optics(image, stars, ~ground_mask)}


def frame_lens(image, recipe):
    if recipe.lens_profile:
        return lens_profile(recipe.lens_profile).for_frame(image.shape, image.metadata)[0]
    focal = float(image.metadata.get('focal_pixels', recipe.focal_pixels))
    return Lens(image.shape, focal, recipe.lens_k1, recipe.lens_k2, recipe.lens_projection)


def chosen_reference(frames, requested, branch):
    if not frames:
        return None
    if requested:
        for frame in frames:
            if frame.id == requested:
                return frame
        raise ProcessingError(f'The {branch} reference is excluded or has the wrong role. Select another reference.')
    return frames[0]


def time_filter(lights, reference, images, minutes, warnings):
    if not minutes:
        return lights
    def timestamp(frame):
        metadata = images[frame.id].metadata | frame.metadata
        candidate = metadata.get('capture_time')
        offset = metadata.get('timezone')
        return capture_timestamp(candidate, offset) or capture_local_time(candidate, offset)
    anchor = timestamp(reference)
    keep = [reference]
    for frame in lights:
        if frame == reference:
            continue
        time = timestamp(frame)
        if time is None or anchor is None or (time.tzinfo is None) != (anchor.tzinfo is None):
            warnings.append(f'{Path(frame.path).name}: excluded by the short sky time window because a compatible time is unavailable.')
        elif abs((time - anchor).total_seconds()) <= minutes * 60:
            keep.append(frame)
    if anchor is not None and anchor.tzinfo is None:
        warnings.append('The short sky time window treats timezone-free captures as readings from the same local clock.')
    return keep


def disk_array(path, array):
    np.save(path, array, allow_pickle=False)
    return np.load(path, mmap_mode='r', allow_pickle=False)


def pinned_signature(project, branch, reference, *, include_trails=True):
    roles = (SKY_ROLES if branch == 'sky' else GROUND_ROLES) | CALIBRATION_ROLES
    if branch == 'sky':
        roles |= GROUND_ROLES  # the sky masks may depend on a ground anchor
    state = project.state()
    frames = []
    for frame in state['frames']:
        if not frame['included'] or frame['role'] not in roles:
            continue
        del frame['path']
        frame['identity'] = frame['identity'].get('sha256')
        frame['metadata'].pop('source_name', None)
        if not frame['session']:
            del frame['session']
        frames.append(frame)
    recipe = state['recipe']
    options = ['method', 'automatic_mask', 'invert_mask', 'feather', 'edge_shift', 'matte_edges', 'ground_reference',
               'ground_alignment', 'terrain_points', 'imported_masks', 'ground_session_only']
    options += (['sky_reference', 'sky_alignment', 'normalize_sky', 'lens_k1', 'lens_k2', 'lens_projection',
                 'focal_pixels', 'sky_minutes', 'sky_reference_only', 'allow_mixed_sky_response']
                if branch == 'sky' else ['foreground'])
    if branch == 'sky' and recipe['lens_profile']:
        options.append('lens_profile')
    labels = {'sky', 'ground', 'erase'}
    if branch == 'sky' and include_trails:
        labels.update(TRAIL_STROKES)
    elif branch == 'ground':
        labels.update(('focus', 'motion'))
    strokes = [stroke for stroke in state['strokes'] if stroke['label'] in labels]
    payload = {'algorithm': CACHE_REVISION, 'mask_algorithm': 3, 'branch': branch, 'reference': reference,
               'frames': frames, 'strokes': strokes,
               'recipe': {key: recipe[key] for key in options}}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def pin_branch(project, masters, branch):
    product = getattr(masters, branch)
    if not project.root or product is None:
        raise ProcessingError('Save the project and compute this branch before keeping its result.')
    anchor = product.image.coordinates.anchor
    signature = masters.report['signatures'][branch]
    root = project.root / 'cache'
    if root.is_symlink():
        raise ProcessingError('Project cache must be a real directory.')
    root.mkdir(exist_ok=True)
    path = root / f'pin-{branch}-{signature}.npz'
    with tempfile.NamedTemporaryFile(dir=root, suffix='.npz', delete=False) as stream:
        temp = Path(stream.name)
    try:
        np.savez(temp, rgb=product.image.rgb, coverage=product.coverage, weight=product.weight,
                 effective=product.effective, rejected=product.rejected,
                 variance=np.empty(0) if product.image.variance is None else product.image.variance,
                 source_map=np.empty(0) if branch != 'ground' or masters.focus_sources is None else masters.focus_sources,
                 motion=np.empty(0) if branch != 'ground' or masters.motion is None else masters.motion)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    project.recipe.pinned[branch] = {'anchor': anchor, 'signature': signature, 'sources': list(product.image.sources),
                                      'domain': product.image.domain, 'metadata': product.image.metadata,
                                      'rejection': product.rejection_by_frame}


def read_pin(project, branch, coordinates, shape, report):
    record = project.recipe.pinned.get(branch)
    if not record:
        return None
    import re
    signature = record.get('signature', '')
    if not project.root or not re.fullmatch(r'[a-f0-9]{64}', signature):
        raise ProcessingError(f'The kept {branch} result has an invalid cache reference. Release it and stack again.')
    current = pinned_signature(project, branch, coordinates.anchor)
    if record.get('anchor') != coordinates.anchor:
        raise ProcessingError(f'The kept {branch} result uses a different reference. Release it or restore that reference before stacking.')
    path = project.root / 'cache' / f'pin-{branch}-{signature}.npz'
    if path.is_symlink():
        raise ProcessingError('Kept cache paths must be regular files.')
    try:
        with np.load(path, allow_pickle=False) as values:
            coverage = values['coverage']
            if coverage.shape != shape:
                raise ValueError('Reference dimensions changed')
            variance = values['variance']
            product = Image(values['rgb'], coverage > 0, coordinates, tuple(record.get('sources', ())),
                            record.get('metadata', {}), record.get('domain', 'linear'), variance if variance.size else None)
            integration = Integration(product, coverage, values['effective'], values['weight'], values['rejected'],
                                      record.get('rejection', {}))
            if branch == 'ground':
                focus, motion = values['source_map'], values['motion']
                report['pin_focus'] = (focus if focus.size else None, motion if motion.size else None)
    except (OSError, ValueError, KeyError) as exc:
        raise ProcessingError(f'The kept {branch} cache is missing or incompatible. Release it and stack again.') from exc
    state = 'kept, stale' if current != signature else 'kept, current'
    report['pins'][branch] = state
    if current != signature:
        report['warnings'].append(f'The kept {branch} result is stale and was retained. Release it to recompute.')
    return integration


def large_stack_space(project, cache_root, relevant, shapes, lights, ground, sky_ref, ground_ref):
    """Budget new decoder files and stage arrays on the actual scratch volume."""
    recipe = project.recipe
    pending, active = decoding_space(cache_root, relevant, shapes)
    light_pixels = sum(np.prod(shapes[frame.id], dtype='i8') for frame in relevant if frame.role not in CALIBRATION_ROLES)
    terrain_pixels = sum(np.prod(shapes[frame.id], dtype='i8') for frame in ground) if ground_ref else 0
    calibration_groups = {frame.group for frame in relevant if frame.role in CALIBRATION_ROLES}
    calibrated = sum(np.prod(shapes[frame.id], dtype='i8')*13 for frame in relevant
                     if frame.role not in CALIBRATION_ROLES and ('' in calibration_groups or frame.group in calibration_groups))
    trail_anchors = {stroke.anchor for stroke in project.strokes if stroke.label in TRAIL_STROKES}
    painted = sum(np.prod(shapes[frame.id], dtype='i8')*2 for frame in lights
                  if sky_ref and frame.id in trail_anchors)
    checkpoints = 0
    if cache_root:
        sky_count = 1 if recipe.sky_reference_only else len(lights)
        for branch, anchor, count in (('sky', sky_ref, sky_count), ('ground', ground_ref, len(ground))):
            if anchor and branch not in recipe.pinned:
                shape = shapes[anchor.id]
                if shape[0]*shape[1]*count >= 40_000_000:
                    checkpoints += checkpoint_space(cache_root, pinned_signature(project, branch, anchor.id), shape)
    return {'decoded_inputs_bytes': pending, 'reusable_decodes': len(active),
            'selection_bytes': int(light_pixels + terrain_pixels + painted), 'calibrated_bytes': int(calibrated),
            'checkpoint_bytes': checkpoints}, active


def process(project, job=None):
    job = job or Job()
    recipe = project.recipe
    frames = [frame for frame in project.frames if frame.included]
    if not frames:
        raise ProcessingError('Import and enable at least one source frame.')
    if len(frames) > 65535:
        raise ProcessingError('This job exceeds the supported number of frames.')
    ground = [frame for frame in frames if frame.role in GROUND_ROLES]
    lights = [frame for frame in frames if frame.role in SKY_ROLES]
    dedicated = [frame for frame in ground if frame.role in {Role.GROUND, Role.FOCUS, Role.HDR}]
    if dedicated:
        ground = dedicated
    sky_ref = chosen_reference(lights, recipe.sky_reference, 'sky') if recipe.mode != Mode.GROUND_ONLY else None
    ground_ref = chosen_reference(ground, recipe.ground_reference, 'foreground') if recipe.mode != Mode.SKY_ONLY else None
    if not sky_ref and not ground_ref:
        raise ProcessingError('No included sources match this alignment mode.')
    if recipe.mode == Mode.SKY_ONLY and not sky_ref or recipe.mode == Mode.GROUND_ONLY and not ground_ref:
        raise ProcessingError('Add an included frame for the selected branch.')
    report = {'warnings': [], 'registration': {}, 'quality': {}, 'pins': {}, 'signatures': {},
              'references': {'sky': sky_ref.id if sky_ref else None, 'ground': ground_ref.id if ground_ref else None},
              'mode': recipe.mode.value}
    images, selections, stars, ground_mappings = {}, {}, {}, {}
    with ExitStack() as stack:
        scratch = None
        cached_bytes = 0
        needs = set(frame.id for frame in (lights if sky_ref else []) + (ground if ground_ref else []))
        ha_frames = [frame for frame in frames if frame.role == Role.HA] if sky_ref else []
        mix_ha = recipe.values('Sky')['ha_amount']
        ha_unavailable = False
        relevant = [frame for frame in frames if frame.id in needs or frame.role in CALIBRATION_ROLES or
                    frame.role == Role.HA and sky_ref]
        shapes = {}
        for frame in relevant:
            job.check()
            try:
                path = frame.inspect(project.root)
                shape = peek_shape(path)
                if shape[0]*shape[1] * 59 > recipe.memory_mib * 1024**2:
                    raise ProcessingError(f'{path.name} exceeds the configured full-frame analysis budget before decoding. Increase the memory ceiling or reduce the image size.')
                shapes[frame.id] = shape
            except (OSError, ProcessingError) as exc:
                if frame.role != Role.HA or mix_ha:
                    raise
                ha_unavailable = True
                report['warnings'].append(f'Ha signal unavailable. {exc}')
        if ha_unavailable:
            relevant = [frame for frame in relevant if frame.role != Role.HA]
            for frame in ha_frames:
                shapes.pop(frame.id, None)
            ha_frames = []
        required_decoded = sum(h*w*15 for h, w in shapes.values())
        report['decoded_working_estimate_bytes'] = required_decoded
        cache_root = safe_cache_root(project)
        spill = required_decoded > recipe.memory_mib * 1024**2 // 6
        disk_estimate, active_decodes = {}, set()
        if spill:
            disk_estimate, active_decodes = large_stack_space(project, cache_root, relevant, shapes, lights, ground, sky_ref, ground_ref)
            required_space = sum(amount for key, amount in disk_estimate.items() if key.endswith('_bytes')) + 128*1024**2
            available_space = shutil.disk_usage(cache_root or tempfile.gettempdir()).free
            report['scratch_plan'] = disk_estimate | {'required_free_bytes': required_space, 'available_bytes': available_space}
            if available_space < required_space:
                raise ProcessingError(f'Scratch space needs about {required_space/1024**3:.2f} GiB free for decoding, '
                                      f'masks and integrations. The project volume has {available_space/1024**3:.2f} GiB.')
        from .sensor import UnsupportedSensor, calibrate_sensor, develop_sensor, read_sensor
        sensor_masters = {}
        calibration_frames = [frame for frame in relevant if frame.role in CALIBRATION_ROLES]
        for frame in calibration_frames:
            source = frame.inspect(project.root)
            if source.suffix.lower() not in RAW:
                continue
            job.check()
            try:
                candidate = read_sensor(source, job)
            except UnsupportedSensor as exc:
                raise ProcessingError(f'Cannot read pre-demosaic {source.name}: {exc}') from exc
            candidate.metadata.update(frame.metadata)
            sensor_masters[frame.id] = candidate
        if spill:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='nightscape-', dir=cache_root)))
        source_cache = SourceCache(cache_root, scratch, required_decoded, recipe.memory_mib,
                                   pending_bytes=disk_estimate.get('decoded_inputs_bytes'), active=active_decodes)
        for index, frame in enumerate(relevant):
            job.report(f'Decoding {Path(frame.path).name}', index / max(len(relevant), 1))
            if frame.id in sensor_masters:
                continue
            path = frame.inspect(project.root)
            matching = [master for master in calibration_frames if not master.group or master.group == frame.group]
            if frame.role not in CALIBRATION_ROLES and matching and path.suffix.lower() in RAW:
                if any(master.id not in sensor_masters for master in matching):
                    raise ProcessingError(f'{path.name} needs sensor-linear Bayer DNG masters, not developed calibration images.')
                try:
                    input_sensor = read_sensor(path, job)
                except UnsupportedSensor as exc:
                    raise ProcessingError(f'Cannot calibrate camera source {path.name} before demosaicing: {exc}') from exc
                raw_inputs = [(sensor_masters[master.id], master) for master in matching]
                image = develop_sensor(calibrate_sensor(input_sensor, frame, raw_inputs), job)
            else:
                if frame.role not in CALIBRATION_ROLES and any(master.id in sensor_masters for master in matching):
                    raise ProcessingError(f'{path.name} is developed RGB and cannot use sensor-CFA masters. Assign separate calibration groups.')
                image = source_cache.load(frame, path, shapes[frame.id], job)
            image.sources = (frame.id,)
            image.coordinates = Coordinates(Space.DECODED, frame.id, ('orientation applied',))
            image.metadata.update(frame.metadata)
            predicted = image.rgb.nbytes + image.valid.nbytes
            if predicted * 2 > recipe.memory_mib * 1024**2:
                raise ProcessingError(f'{path.name} exceeds the per-image memory budget. Increase the budget or use a smaller input.')
            if scratch and not isinstance(image.rgb, np.memmap):
                if shutil.disk_usage(scratch).free < predicted + 64 * 1024**2:
                    raise ProcessingError('Insufficient scratch space for decoded frame tiles.')
                image.rgb = disk_array(scratch / f'{frame.id}-rgb.npy', image.rgb)
                image.valid = disk_array(scratch / f'{frame.id}-valid.npy', image.valid)
                cached_bytes += predicted
            images[frame.id] = image
        report['scratch_bytes'] = cached_bytes + source_cache.new_bytes
        report['decoded_unique_inputs'] = len(source_cache.entries)
        report['decoder_cache_enabled'] = scratch is not None
        calibration = [(images[frame.id], frame) for frame in calibration_frames if frame.id in images]
        if calibration:
            for frame in relevant:
                job.check()
                if frame.role not in CALIBRATION_ROLES and not images[frame.id].metadata.get('raw_sensor'):
                    original = images[frame.id]
                    calibrated = calibrate(original, frame, calibration, {})
                    if scratch and calibrated is not original:
                        calibrated.rgb = disk_array(scratch / f'{frame.id}-cal-rgb.npy', calibrated.rgb)
                        calibrated.valid = disk_array(scratch / f'{frame.id}-cal-valid.npy', calibrated.valid)
                    images[frame.id] = calibrated
                    drop_mapped_pages(original.rgb, original.valid)
            for image, _ in calibration:
                drop_mapped_pages(image.rgb, image.valid)
        sessions = {frame.id: capture_session(frame, images[frame.id].metadata) for frame in relevant if frame.id in needs}
        report['capture_sessions'] = {'sources': {id_: asdict(session) for id_, session in sessions.items()}}
        if ground_ref:
            ground_session = sessions[ground_ref.id]
            excluded_ground = [frame.id for frame in ground if recipe.ground_session_only and
                               separate_sessions(sessions[frame.id], ground_session)]
            if excluded_ground:
                excluded_ids = set(excluded_ground)
                ground = [frame for frame in ground if frame.id not in excluded_ids]
                report['warnings'].append(f'Foreground uses reference session {ground_session.name}. '
                                          f'{len(excluded_ground)} other-session sources were left out of the terrain stack.')
            report['capture_sessions']['foreground'] = {'reference_session': asdict(ground_session),
                                                         'restrict_to_reference_session': recipe.ground_session_only,
                                                         'excluded_sources': excluded_ground}
        ground_ids = {frame.id for frame in ground} if ground_ref else set()
        if sky_ref:
            all_lights = lights
            lights = ([sky_ref] if recipe.sky_reference_only else
                      time_filter(lights, sky_ref, images, recipe.sky_minutes, report['warnings']))
            used = {frame.id for frame in lights}
            excluded = [frame.id for frame in all_lights if frame.id not in used]
            report['sky_timing'] = {'strategy': 'reference only' if recipe.sky_reference_only else
                                    'time window' if recipe.sky_minutes else 'all selected sky frames',
                                    'reference': sky_ref.id, 'window_minutes': recipe.sky_minutes,
                                    'excluded_sources': excluded}
            if any(stroke.anchor in excluded and stroke.label in ('trail-keep', 'trail-reject')
                   for stroke in project.strokes):
                report['warnings'].append('Sky timing excluded a source with trail marks. Its marks are saved for a stack that includes it.')
            if not recipe.pinned.get('sky'):
                response = check_sky_response(lights, images, recipe.allow_mixed_sky_response)
                report['sky_response'] = response
                if response['reviewed_mixing']:
                    report['warnings'].append('Enabled sky captures have camera, filter or input-domain differences. '
                                              'Scalar normalization adjusts brightness only.')
                elif response['unknown_metadata'] and len({sessions[frame.id].name.casefold() for frame in lights}) > 1:
                    report['warnings'].append('Some multi-session sky captures lack camera or filter identity. Review their response before comparison.')
        light_ids = {frame.id for frame in lights}
        profile_lenses = {}
        if sky_ref and recipe.lens_profile:
            profile = lens_profile(recipe.lens_profile)
            checks = {}
            for frame in lights:
                image = images[frame.id]
                try:
                    lens, unknown = profile.for_frame(image.shape, image.metadata)
                except ProcessingError as exc:
                    raise ProcessingError(f'{Path(frame.path).name}. {exc}') from exc
                profile_lenses[frame.id] = lens
                checks[frame.id] = {'focal_pixels': lens.scale, 'unverified_metadata': unknown}
            report['lens_profile'] = {'profile': profile.state(), 'sky_frames': checks,
                                      'sky_alignment': recipe.sky_alignment}
            if any(item['unverified_metadata'] for item in checks.values()):
                report['warnings'].append('Optical metadata are incomplete for the selected lens profile. Review the listed captures.')
        active = list(dict.fromkeys(frame.id for frame in (lights if sky_ref else []) + (ground if ground_ref else [])))
        if ground_ref:
            active.remove(ground_ref.id)
            active.insert(0, ground_ref.id)
        report['sky_selections'] = {}
        for index, id_ in enumerate(active):
            job.report('Estimating source sky and foreground', index / len(active))
            frame = project.lookup(id_)
            image = images[id_]
            has_selection_strokes = any(stroke.anchor == id_ and stroke.label in ('sky', 'ground', 'erase')
                                        for stroke in project.strokes)
            if frame.role == Role.SKY and frame.tracked and not has_selection_strokes:
                precomputed = (image.valid.copy(), 'Tracked sky-only source · entire valid field')
            else:
                precomputed = automatic_sky(image, job) if recipe.automatic_mask else (np.ones(image.shape, bool), 'Manual selection')
            initial = None
            reference = ground_ref and images[ground_ref.id]
            different_session = bool(ground_ref and separate_sessions(sessions[id_], sessions[ground_ref.id]))
            stable = bool(reference and reference.shape == image.shape and not frame.tracked and not different_session)
            if ground_ref and id_ == ground_ref.id:
                ground_mappings[id_] = Mapping(id_, id_, Space.GROUND)
            if ground_ref and id_ != ground_ref.id:
                mapping = None
                manual = recipe.terrain_points.get(id_)
                if manual:
                    fit = manual_ground_fit(manual, image, reference, id_, ground_ref.id)
                    mapping = fit.mapping
                    report['registration'][f'ground:{id_}'] = fit_record(fit) | {'manual': True}
                elif recipe.ground_alignment == 'Tripod' and stable:
                    mapping = Mapping(id_, ground_ref.id, Space.GROUND)
                elif not frame.tracked and (not different_session or id_ in ground_ids or
                                            frame == sky_ref or recipe.ground_alignment == 'Features'):
                    try:
                        fit = ground_fit(image, reference, ~precomputed[0], ~selections[ground_ref.id].sky,
                                         id_, ground_ref.id)
                        mapping = fit.mapping
                        report['registration'][f'ground:{id_}'] = fit_record(fit)
                    except ProcessingError as exc:
                        report['warnings'].append(f'{Path(frame.path).name}: {exc}')
                if mapping is not None:
                    ground_mappings[id_] = mapping
                    base, known = propagate(selections[ground_ref.id].sky, image.shape, mapping, job)
                    comparison = precomputed[0] if not recipe.invert_mask else ~precomputed[0]
                    agrees = np.mean((base == comparison)[known]) if known.any() else 0
                    if agrees < .82 and not (recipe.ground_alignment == 'Tripod' and stable):
                        initial = (comparison, 'Review · source skyline diverges from the propagated ground reference')
                        report['warnings'].append(f'{Path(frame.path).name}: sky mask differs from the mapped ground reference.')
                    else:
                        initial = (np.where(known, base, comparison), 'Ground-reference mask propagated in terrestrial coordinates')
                    if frame.role == Role.SKY and not base.any() and precomputed[0].any():
                        initial = None
            imported = project_mask(project.root, recipe.imported_masks.get(id_), image.shape)
            config = replace(recipe, invert_mask=False) if initial is not None and imported is None else recipe
            selection = make_selection(image, id_, project.strokes, config,
                                       initial=initial, precomputed=precomputed, imported=imported,
                                       with_alpha=id_ in {report['references']['sky'], report['references']['ground']}, job=job)
            if frame.role in GROUND_ROLES and not (~selection.sky & image.valid).any():
                if recipe.mode == Mode.GROUND_ONLY and not has_selection_strokes:
                    selection = replace(selection, sky=np.zeros(image.shape, bool), alpha=np.zeros(image.shape, 'f4'),
                                        confidence='Foreground-only source · entire valid frame')
            report['sky_selections'][id_] = {'method': selection.confidence, 'matte_pixels': selection.matte_pixels}
            if sky_ref and id_ in light_ids:
                stars[id_] = detect_stars(image, selection.sky)
                report['quality'][id_] = quality(stars[id_], image, ~selection.sky)
            else:
                empty = Stars(np.empty((0, 2)), np.empty(0), np.empty(0), np.empty(0), np.empty(0, bool), 0., 0.)
                report['quality'][id_] = quality(empty, image, ~selection.sky)
                report['quality'][id_]['review'] = []
            if scratch:
                selection.sky = disk_array(scratch / f'{id_}-sky.npy', selection.sky)
                if id_ not in {report['references']['sky'], report['references']['ground']}:
                    selection.alpha = np.empty((0, 0), dtype='f4')
                    selection.uncertain = np.empty((0, 0), dtype=bool)
            selections[id_] = selection
            drop_mapped_pages(image.rgb, image.valid, selection.sky)
        sky_result, ground_result, ha, source_map, motion = None, None, None, None, None
        trail_reviews, ha_measurement = {}, None
        if sky_ref:
            reference = images[sky_ref.id]
            sky_coords = Coordinates(Space.SKY, sky_ref.id, ('source masks', 'sky registration', 'integration'))
            report['signatures']['sky'] = pinned_signature(project, 'sky', sky_ref.id)
            report['trail_review_signature'] = pinned_signature(project, 'sky', sky_ref.id, include_trails=False)
            report['trail_marks'] = {}
            sky_result = read_pin(project, 'sky', sky_coords, reference.shape, report)
            if sky_result is None:
                contributions = []
                ref_stars = stars[sky_ref.id]
                reference_map = Mapping(sky_ref.id, sky_ref.id, Space.SKY)
                reference_region = selections[sky_ref.id].sky
                reference_marks = trail_marks(reference.shape, project.strokes, sky_ref.id)
                if reference_marks is not None:
                    reference_region = reference_region & (reference_marks >= 0)
                reference_fluxes = projected_fluxes(reference, reference_region, ref_stars, reference_map, job, broadband=True)
                report['stellar_normalization'] = {'reference': sky_ref.id, 'enabled': recipe.normalize_sky,
                                                   'method': 'matched sky apertures with local background subtraction'}
                for frame in lights:
                    id_ = frame.id
                    image = images[id_]
                    job.check()
                    try:
                        gain = 1.
                        if id_ == sky_ref.id or recipe.sky_alignment == 'Fixed':
                            if image.shape != reference.shape:
                                raise ProcessingError('Fixed sky alignment requires equal dimensions.')
                            mapping = Mapping(id_, sky_ref.id, Space.SKY)
                        else:
                            fit = sky_fit(stars[id_], ref_stars, id_, sky_ref.id,
                                          profile_lenses.get(id_) or frame_lens(image, recipe),
                                          profile_lenses.get(sky_ref.id) or frame_lens(reference, recipe),
                                          recipe.sky_alignment == 'Camera rotation')
                            if fit.rms > max(.9, max(reference.shape) * .0006):
                                raise ProcessingError(f'Stellar residual {fit.rms:.2f} px exceeds the alignment limit.')
                            mapping = fit.mapping
                            report['registration'][f'sky:{id_}'] = fit_record(fit)
                        region = selections[id_].sky
                        marks = reference_marks if id_ == sky_ref.id else trail_marks(image.shape, project.strokes, id_)
                        retain = None
                        if marks is not None:
                            kept, excluded = (marks > 0) & region, (marks < 0) & region
                            report['trail_marks'][id_] = {'marked_keep': int(kept.sum()), 'marked_reject': int(excluded.sum())}
                            if excluded.any():
                                region = region & ~excluded
                                if scratch:
                                    region = disk_array(scratch / f'{id_}-sky-reviewed.npy', region)
                            if kept.any():
                                retain = disk_array(scratch / f'{id_}-sky-keep.npy', kept) if scratch else kept
                        if id_ != sky_ref.id:
                            source_fluxes = projected_fluxes(image, region, stars[id_], mapping, job, broadband=True)
                            measurement = stellar_throughput(source_fluxes, reference_fluxes, image, reference, frame, sky_ref)
                            compensation = measurement['normalization_gain']
                            if recipe.normalize_sky and compensation is not None:
                                gain = compensation
                            quality_record = report['quality'][id_]
                            quality_record['stellar_throughput'] = measurement | {'applied_gain': gain}
                            if measurement['relative_stellar_flux'] is not None:
                                quality_record['relative_stellar_flux'] = measurement['relative_stellar_flux']
                            if measurement.get('relative_throughput') is not None and measurement['relative_throughput'] < .70:
                                quality_record['review'].append('lower exposure-adjusted stellar throughput')
                            if recipe.normalize_sky and compensation is None:
                                quality_record['review'].append('stellar normalization needs review')
                        contributions.append(Contribution(image, mapping, region, gain, frame.weight, frame.meteor, retain))
                        trail_reviews[id_] = TrailReview(mapping, gain, stars[id_].noise)
                    except Cancelled:
                        raise
                    except ProcessingError as exc:
                        report['warnings'].append(f'{Path(frame.path).name}: {exc}')
                if len(lights) > 1 and len(contributions) < 2:
                    raise ProcessingError('No additional sky frame registered to the reference. ' + ' '.join(report['warnings'][:3]))
                sky_result = integrate(contributions, reference.shape, sky_coords, recipe.method, recipe.memory_mib,
                                       job, 'sky', cache_root, report['signatures']['sky'])
                if any(source.image.domain != 'linear' for source in contributions):
                    sky_result.image.domain = 'linear-rendered'
                if reference.metadata.get('wcs'):
                    sky_result.image.metadata['wcs'] = reference.metadata['wcs']
                for key in ('capture_time', 'timezone'):
                    if key in reference.metadata:
                        sky_result.image.metadata[key] = reference.metadata[key]
            if ha_frames or mix_ha:
                try:
                    ha, ha_report = process_ha(ha_frames, images, stars[sky_ref.id], reference, sky_ref, project, job)
                    job.report('Measuring narrowband continuum', .94)
                    ha_measurement = measure_ha(sky_result.image, ha, job)
                    report['ha'] = ha_report | {'measurement': ha_measurement.report}
                    if ha_measurement.report['psf_confidence'] == 'review':
                        report['warnings'].append('Narrowband stellar widths vary or are weakly measured. Inspect the signed Ha signal.')
                except Cancelled:
                    raise
                except ProcessingError as exc:
                    if mix_ha:
                        raise
                    ha = None
                    report['warnings'].append(f'Ha signal unavailable. {exc}')
        if ground_ref:
            reference = images[ground_ref.id]
            ground_coords = Coordinates(Space.GROUND, ground_ref.id, ('source masks', 'terrestrial registration', 'integration'))
            report['signatures']['ground'] = pinned_signature(project, 'ground', ground_ref.id)
            ground_result = read_pin(project, 'ground', ground_coords, reference.shape, report)
            if 'pin_focus' in report:
                source_map, motion = report.pop('pin_focus')
            if ground_result is None:
                inputs = []
                for frame in ground:
                    if frame.id not in ground_mappings:
                        continue
                    region = ~selections[frame.id].sky & images[frame.id].valid
                    if region.any():
                        if scratch:
                            region = disk_array(scratch / f'{frame.id}-ground.npy', region)
                        inputs.append((frame, Contribution(images[frame.id], ground_mappings[frame.id], region, weight=frame.weight)))
                if inputs:
                    inputs.sort(key=lambda pair: pair[0].id != ground_ref.id)
                    ground_result, source_map, motion = foreground_result(inputs, reference, ground_coords, project, job)
                elif not sky_result or recipe.mode == Mode.GROUND_ONLY:
                    raise ProcessingError('No foreground coverage. Paint the foreground region or review source roles.')
                else:
                    report['warnings'].append('No foreground coverage. The result contains only the sky branch.')
        mapping = None
        if ground_result is not None and sky_result is not None:
            mapping = ground_mappings.get(sky_ref.id)
            if mapping is None:
                if images[sky_ref.id].shape == images[ground_ref.id].shape:
                    mapping = Mapping(sky_ref.id, ground_ref.id, Space.GROUND)
                    report['warnings'].append('No measured sky-to-ground anchor. The composition uses equal-size image framing. Inspect the horizon.')
                else:
                    raise ProcessingError('Sky and foreground reference framing differ. Select overlapping references or align the foreground first.')
        selection = selections.get(ground_ref.id if ground_result is not None else sky_ref.id)
        horizon = None
        if (dedicated and sky_result is not None and ground_result is not None and
                sky_ref.id in ground_mappings and not sky_ref.tracked):
            horizon = fit_horizon_match(ground_result.image, images[sky_ref.id], selection,
                                        selections[sky_ref.id].sky, mapping)
        report['horizon_match'] = asdict(horizon) if horizon is not None else None
        report['segmentation'] = selection.confidence
        for name, result in (('sky', sky_result), ('ground', ground_result)):
            if result is not None:
                report[name] = {'sources': list(result.image.sources), 'rejection': result.rejection_by_frame,
                                'uncovered_pixels': int((~result.image.valid).sum()),
                                'mean_effective_samples': float(result.effective[result.image.valid].mean()),
                                'total_exposure_seconds': sum(float(images[source].metadata.get('exposure', 0) or 0)
                                                              for source in result.image.sources if source in images)}
        return Masters(sky_result, ground_result, selection, mapping, ha, source_map, motion, report, project.root, horizon,
                       trail_reviews, ha_measurement)


def fit_record(fit):
    return {'matches': fit.matched, 'rms_px': fit.rms, 'corner_rms_px': fit.corner_rms,
            'corner_matches': fit.corner_count, 'transform': fit.mapping.matrix.tolist(),
            'field_diagnostics': fit.field_diagnostics}


def foreground_result(inputs, reference, coordinates, project, job):
    frames, contributors = zip(*inputs)
    recipe = project.recipe
    if recipe.foreground == 'Focus':
        groups = {}
        for frame, source in inputs:
            groups.setdefault(frame.focus or 'unassigned', []).append(source)
        if len(groups) > 1 and 'unassigned' in groups:
            raise ProcessingError('Assign actual focus position IDs to every focus bracket frame before fusion.')
        if len(groups) > 1:
            ensure_fusion_budget(reference.shape, len(groups), recipe.memory_mib)
            averaged = [integrate(sources, reference.shape, coordinates, recipe.method, recipe.memory_mib, job,
                                  f'focus group {label}').image for label, sources in groups.items()]
            fusion = focus_fuse(averaged, coordinates, project.strokes, groups, 0, job)
            return fusion_integration(fusion), fusion.source_map, fusion.motion
    elif recipe.foreground == 'Focus + HDR':
        ensure_fusion_budget(reference.shape, len(contributors), recipe.memory_mib)
        return focus_hdr(inputs, reference, coordinates, project, job)
    elif recipe.foreground in ('HDR', 'Exposure fusion'):
        ensure_fusion_budget(reference.shape, len(contributors), recipe.memory_mib)
        if recipe.foreground == 'HDR' and any(source.image.domain != 'linear' for source in contributors):
            raise ProcessingError('Radiometric HDR requires linear TIFF, FITS or camera RAW exposures.')
        for key in ('iso', 'aperture', 'filter'):
            known = {source.image.metadata.get(key) for source in contributors} - {None}
            if len(known) > 1:
                raise ProcessingError(f'Exposure bracket sources have incompatible {key}.')
        rgb, validity = align_sources(contributors, reference.shape, job)
        exposure = [source.image.metadata.get('exposure', 0) or 0 for source in contributors]
        result = hdr_merge(rgb, validity, exposure, coordinates, tuple(frame.id for frame in frames), project.strokes, 0,
                           recipe.foreground == 'Exposure fusion')
        if not result.image.valid.any():
            raise ProcessingError('The exposure bracket has no valid unsaturated foreground samples.')
        return fusion_integration(result), result.source_map, result.motion
    result = integrate(contributors, reference.shape, coordinates, recipe.method, recipe.memory_mib, job, 'foreground',
                       safe_cache_root(project), pinned_signature(project, 'ground', coordinates.anchor))
    if any(source.image.domain != 'linear' for source in contributors):
        result.image.domain = 'linear-rendered'
    return result, None, None



def focus_hdr(inputs, reference, coordinates, project, job):
    recipe = project.recipe
    bracket = {}
    for frame, contribution in inputs:
        exposure = contribution.image.metadata.get('exposure')
        if not frame.focus or type(exposure) not in (float, int) or not np.isfinite(exposure) or exposure <= 0:
            raise ProcessingError('Focus + HDR requires an explicit focus position and positive exposure on every source.')
        if contribution.image.domain != 'linear':
            raise ProcessingError('Focus + HDR requires unstretched scene-linear exposures.')
        bracket.setdefault(exposure, {}).setdefault(frame.focus, []).append(contribution)
    positions = list(dict.fromkeys(frame.focus for frame, _ in inputs))
    if len(bracket) < 2 or len(positions) < 2 or any(set(groups) != set(positions) for groups in bracket.values()):
        raise ProcessingError('Provide at least two exposure times with a complete matching bracket of focus positions for each.')
    for name in ('iso', 'aperture', 'filter'):
        values = {contribution.image.metadata.get(name) for _, contribution in inputs} - {None}
        if len(values) > 1:
            raise ProcessingError(f'Focus + HDR sources have incompatible {name}.')
    fused = []
    for exposure, groups in bracket.items():
        averaged = [integrate(groups[position], reference.shape, coordinates, recipe.method, recipe.memory_mib,
                              job, f'{position} at {exposure:g} s').image for position in positions]
        result = focus_fuse(averaged, coordinates, project.strokes, positions, 0, job)
        fused.append(result)
    pixels = np.array([result.image.rgb for result in fused], dtype='f4')
    valid = np.array([result.image.valid for result in fused], dtype=bool)
    representatives = tuple(result.image.sources[0] for result in fused)
    merged = hdr_merge(pixels, valid, list(bracket), coordinates, representatives, project.strokes, 0)
    if not merged.image.valid.any():
        raise ProcessingError('The combined bracket has no valid unsaturated foreground samples.')
    selected_exposure = np.maximum(merged.source_map, 0)
    final_choices = np.full(reference.shape, -1, 'i2')
    motion = merged.motion.copy()
    for index, result in enumerate(fused):
        relevant = (selected_exposure == index) & merged.image.valid
        final_choices[relevant] = result.source_map[relevant]
        motion |= result.motion
    merged.image.sources = tuple(dict.fromkeys(source for result in fused for source in result.image.sources))
    merged.image.metadata.update(focus_groups=positions, combined_motion_pixels=int(motion.sum()))
    return fusion_integration(merged), final_choices, motion

def ensure_fusion_budget(shape, frames, budget):
    if shape[0] * shape[1] * (52 * frames + 100) > budget * 1024**2:
        raise ProcessingError('Focus/HDR working set exceeds the configured budget. Increase it or use a smaller bracket.')


def fusion_integration(fusion):
    coverage = fusion.coverage
    # Counts are available. Effective weights for nonlinear fusion are undefined.
    return Integration(fusion.image, coverage, np.where(coverage > 0, 1., 0.).astype('f4'),
                       coverage.astype('f4'), np.zeros(coverage.shape, 'u2'), {})


def process_ha(frames, images, reference_stars, reference, sky_ref, project, job):
    recipe = project.recipe
    inputs, measurements = [], []
    filters, widths = set(), []
    anchor_fluxes = None
    for frame in frames:
        job.check()
        image = images[frame.id]
        identity = str(image.metadata.get('filter', '')).strip()
        if not filter_identity(identity) or image.domain != 'linear':
            raise ProcessingError('Set an explicit single-band Ha filter identity on uncropped, unstretched narrowband sources.')
        filters.add(' '.join(identity.casefold().split()))
        try:
            bandwidth = float(image.metadata.get('filter_bandwidth_nm') or 0)
        except (TypeError, ValueError) as exc:
            raise ProcessingError('Set the Ha filter bandwidth as a number in nanometers.') from exc
        if not np.isfinite(bandwidth) or not 0 <= bandwidth <= 50:
            raise ProcessingError('Set a finite Ha filter bandwidth in nanometers, up to 50 nm.')
        if bandwidth:
            widths.append(bandwidth)
        if len(filters) > 1 or widths and max(widths) - min(widths) > .15:
            raise ProcessingError('The included narrowband sources identify different Ha filters or bandwidths. Enable one compatible set.')
        imported = project_mask(project.root, recipe.imported_masks.get(frame.id), image.shape)
        initial = (image.valid, 'Sky-only narrowband source') if frame.tracked else None
        selection = make_selection(image, frame.id, project.strokes, recipe, initial=initial, imported=imported,
                                   with_alpha=False, job=job)
        detected = detect_stars(image, selection.sky)
        fit = sky_fit(detected, reference_stars, frame.id, sky_ref.id, frame_lens(image, recipe),
                      frame_lens(reference, recipe), recipe.sky_alignment == 'Camera rotation')
        if fit.rms > max(.9, max(reference.shape)*.0006):
            raise ProcessingError(f'Narrowband stellar registration residual {fit.rms:.2f} px exceeds the alignment limit.')
        gain, matched = 1., None
        if len(frames) > 1:
            fluxes = projected_fluxes(image, selection.sky, detected, fit.mapping, job)
            if anchor_fluxes is None:
                anchor_fluxes = fluxes
            else:
                gain, matched = narrowband_gain(fluxes, anchor_fluxes)
        inputs.append(Contribution(image, fit.mapping, selection.sky, gain=gain, weight=frame.weight))
        measurements.append({'source': frame.id, 'filter': identity, 'bandwidth_nm': bandwidth or None,
                             'exposure_seconds': image.metadata.get('exposure'), 'camera': image.metadata.get('camera_model'),
                             'relative_gain': gain, 'normalization_stars': matched,
                             'sky_selection': selection.confidence, 'registration': fit_record(fit)})
    if not inputs:
        raise ProcessingError('Import and assign at least one genuine narrowband Ha exposure.')
    integrated = integrate(inputs, reference.shape, Coordinates(Space.SKY, sky_ref.id), recipe.method,
                           recipe.memory_mib, job, 'narrowband Ha')
    report = {'sources': measurements, 'normalization_reference': frames[0].id,
              'uncovered_pixels': int((~integrated.image.valid).sum())}
    return integrated.image, report


def combine(sky, ground, selection, mapping, mode, job):
    if sky is None or ground is None:
        return sky if ground is None else ground
    freeze_sky = mode == Mode.SKY
    anchor = sky if freeze_sky else ground
    height, width = anchor.shape
    output, validity = np.zeros_like(anchor.rgb), np.zeros(anchor.shape, bool)
    for top in range(0, height, 64):
        job.check()
        rows = slice(top, top + 64)
        points = grid(0, top, width, min(64, height - top))
        if freeze_sky:
            projected = mapping.map(points)
            terrain, fg = sample(ground.rgb, projected, ground.valid)
            alpha, on_mapping = sample(selection.alpha, projected)
            alpha = np.where(on_mapping, alpha, 1)
            stars, sk = sky.rgb[rows], sky.valid[rows]
        else:
            projected = mapping.map(points, inverse=True)
            stars, sk = sample(sky.rgb, projected, sky.valid)
            terrain, fg = ground.rgb[rows], ground.valid[rows]
            alpha = selection.alpha[rows]
        sw, fw = np.where(sk, alpha, 0), np.where(fg, 1-alpha, 0)
        total = sw + fw
        output[rows] = (np.where(sk[..., None], stars, 0)*sw[..., None] +
                        np.where(fg[..., None], terrain, 0)*fw[..., None]) / np.maximum(total[..., None], 1.e-9)
        validity[rows] = total > 1.e-6
    domain = 'stretched' if 'stretched' in (sky.domain, ground.domain) else (
        'linear-rendered' if 'linear-rendered' in (sky.domain, ground.domain) else 'linear')
    metadata = {'preview_scale': anchor.metadata.get('preview_scale', 1)}
    for field in ('star_reduction', 'ha_measurement', 'red_nebula'):
        if field in sky.metadata:
            metadata[field] = sky.metadata[field]
    return Image(output, validity, Coordinates(Space.COMPOSITE, anchor.coordinates.anchor, ('horizon composition',)),
                 tuple(dict.fromkeys(sky.sources + ground.sources)),
                 metadata=metadata, domain=domain)


def scope_edit(image, recipe, scope, selection=None, job=None):
    mask = local_mask(image, recipe.local_masks.get(scope, []))
    if selection is not None:
        mask = selection if mask is None else selection * mask
    return tonal(image, recipe.values(scope), recipe.curves.get(scope), selection=mask,
                 mixer=recipe.mixers.get(scope), bands=recipe.color_bands.get(scope),
                 channel_levels=recipe.channel_levels.get(scope), order=recipe.edit_order.get(scope), job=job)


def sky_edit_input(masters, recipe, job):
    raw_sky = masters.sky.image
    signature = masters.report.get('signatures', {}).get('sky')
    if recipe.sky_solution:
        if recipe.sky_solution.get('signature') == signature:
            raw_sky = replace(raw_sky, metadata=raw_sky.metadata | {'wcs': recipe.sky_solution['cards']})
        elif recipe.photometry_report:
            raise ProcessingError('Saved photometry is tied to a previous sky stack. Recalibrate the current sky or clear the saved calibration.')
    if recipe.external_sky:
        from .external import apply_saved_external
        region = local_mask(raw_sky, recipe.local_masks.get('Sky', []))
        raw_sky = apply_saved_external(raw_sky, recipe.external_sky, masters.project_root, signature, job, region)
    if recipe.gradient_samples and recipe.gradient_anchor != raw_sky.coordinates.anchor:
        raise ProcessingError('Gradient samples are tied to the previous sky reference. Restore it or replace the samples.')
    return raw_sky


def render(masters, recipe, product='composite', job=None):
    job = job or Job()
    sky, ground = None, None
    if product in ('sky', 'stars', 'composite') and masters.sky is not None:
        raw_sky = sky_edit_input(masters, recipe, job)
        sky, mask, signal = astronomical(raw_sky, recipe.values('Sky'), recipe, recipe.values('Stars'), masters.ha, job,
                                         measurement=masters.ha_measurement)
        stellar_effects = {'star_reduction', 'reduction_threshold', 'star_protection', 'glow', 'glow_radius',
                           'glow_softness', 'glow_threshold', 'glow_redistribution'}
        star_edits = set(recipe.adjustments.get('Stars', {})) - stellar_effects or any(
            mapping.get('Stars') for mapping in (recipe.curves, recipe.mixers, recipe.color_bands, recipe.channel_levels))
        if star_edits or product == 'stars':
            if mask is None:
                mask, signal = star_signal(sky)
            if product == 'stars':
                metadata = {'star_reduction': sky.metadata['star_reduction']} if 'star_reduction' in sky.metadata else {}
                isolated = replace(sky, rgb=signal, metadata=metadata)
                return output_geometry(scope_edit(isolated, recipe, 'Stars', job=job), recipe, job)
            sky = scope_edit(sky, recipe, 'Stars', selection=mask, job=job)
        sky = scope_edit(sky, recipe, 'Sky', job=job)
    if product in ('foreground', 'composite') and masters.ground is not None:
        raw_ground = masters.ground.image
        if product == 'composite' and masters.selection is not None:
            raw_ground = apply_horizon_match(raw_ground, masters.selection, masters.horizon, recipe.horizon_match)
        ground = scope_edit(raw_ground, recipe, 'Foreground', job=job)
    if product == 'composite':
        image = combine(sky, ground, masters.selection, masters.sky_to_ground, recipe.mode, job)
        if image is not None:
            image = scope_edit(image, recipe, 'Global', job=job)
            if recipe.mode not in (Mode.SKY_ONLY, Mode.GROUND_ONLY) and image.metadata.get('wcs'):
                image = replace(image, metadata={key: value for key, value in image.metadata.items() if key != 'wcs'})
    elif product in ('sky', 'stars'):
        image = sky
    elif product == 'foreground':
        image = ground
    elif product in ('external-residual', 'external-background'):
        if not recipe.external_sky:
            raise ProcessingError('Add a checked external sky result before inspecting its diagnostics.')
        from .external import read_saved_product
        measured = read_saved_product(recipe.external_sky, masters.project_root, masters.report['signatures']['sky'],
                                       job, background=product == 'external-background')
        if product == 'external-residual':
            change = luminance(measured.rgb)
            rgb = np.stack((np.maximum(change*5, 0), np.abs(change)*1.4, np.maximum(-change*5, 0)), axis=2)
            return replace(measured, rgb=rgb, domain='stretched')
        return measured
    elif product in ('ha-signal', 'red-emission'):
        if not masters.sky:
            raise ProcessingError('An emission diagnostic requires a registered sky master.')
        if product == 'red-emission':
            return red_nebula_view(sky_edit_input(masters, recipe, job), recipe, job)
        return ha_signal_view(masters.sky.image, masters.ha, recipe.values('Sky'), job,
                              measurement=masters.ha_measurement)
    elif product in ('horizon-gaps', 'edge-difference'):
        return horizon_view(masters, product, job)
    elif product in ('mask', 'coverage', 'rejection', 'effective', 'foreground-coverage', 'focus-sources', 'motion'):
        return diagnostic(masters, product)
    else:
        raise ProcessingError(f'Unknown output product {product}.')
    if image is None:
        raise ProcessingError(f'The {product} product is unavailable for this project.')
    return output_geometry(image, recipe, job)



def horizon_view(masters, product, job):
    if not masters.sky or not masters.ground or not masters.selection:
        raise ProcessingError('Horizon views require both registered sky and terrain branches.')
    from .numerics import box
    sky, ground = masters.sky.image, masters.ground.image
    output = np.zeros_like(ground.rgb)
    selected = masters.selection
    edge = selected.uncertain | ((selected.alpha > 0.) & (selected.alpha < 1.))
    near = box(edge.astype('f4'), 10) > 0
    for y in range(0, ground.height, 64):
        job.check()
        region = np.s_[y:y+64]
        points = grid(0, y, ground.width, min(64, ground.height-y))
        celestial, valid = sample(sky.rgb, masters.sky_to_ground.map(points, inverse=True), sky.valid)
        terrestrial = ground.rgb[region]
        terrain_valid = ground.valid[region]
        alpha = selected.alpha[region]
        gaps = np.where((alpha > .25) & ~valid, 1., 0.)
        if product == 'horizon-gaps':
            output[region] = np.stack((gaps, (.35 * terrain_valid) * (1-alpha), .36 * valid), axis=-1)
        else:
            a, b = luminance(celestial), luminance(terrestrial)
            difference = 7 * (a-b)/(np.maximum(np.abs(a)+np.abs(b), .06))
            both = valid & terrain_valid
            warm, cool = np.clip(difference, 0., 1.)*both, np.clip(-difference, 0., 1.)*both
            output[region] = np.stack((np.maximum(warm, gaps*.7), (.38*(valid ^ terrain_valid)), cool), axis=-1)
    if not near.any():
        raise ProcessingError('The selected references have no horizon edge to inspect.')
    return Image(output, near, ground.coordinates, domain='stretched')

def diagnostic(masters, product):
    if product == 'mask' and masters.selection is not None:
        values = masters.selection.alpha
    elif product == 'focus-sources' and masters.focus_sources is not None:
        values = (masters.focus_sources + 1) / max(1, masters.focus_sources.max() + 1)
    elif product == 'motion' and masters.motion is not None:
        values = masters.motion.astype('f4')
    elif product in ('coverage', 'effective', 'rejection', 'foreground-coverage'):
        branch = masters.ground if product == 'foreground-coverage' else masters.sky
        if branch is None:
            raise ProcessingError('This integration map requires the corresponding branch.')
        values = getattr(branch, 'coverage' if product == 'foreground-coverage' else 'rejected' if product == 'rejection' else product)
        values = values / max(1, values.max())
    else:
        raise ProcessingError(f'The {product} map is unavailable for this project.')
    return Image(np.repeat(np.asarray(values, 'f4')[..., None], 3, axis=2),
                 metadata={'scalar': product}, domain='stretched')


def processing_receipt(project, masters, export, *, write_project=True):
    report = {'schema': 1, 'export': export}
    private = export.get('private', False)
    if not private:
        report.update(processing=masters.report, capture_notes=project.recipe.capture_notes,
                      recipe=project.state()['recipe'])
    if write_project and project.root:
        directory = project.root / 'reports'
        try:
            if directory.is_symlink():
                raise OSError('Project reports folder is a symlink.')
            directory.mkdir(exist_ok=True)
            name = 'last-private-export.json' if private else 'last-export.json'
            atomic_json(directory / name, report)
        except (OSError, ValueError) as exc:
            report['receipt_warning'] = ('The image was written. Could not save its project receipt.' if private
                                         else f'The image was written. Could not save its project receipt: {exc}')
    return report
