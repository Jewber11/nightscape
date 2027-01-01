"""Local external-tool discovery, capability gates, and cancellable execution."""
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
from time import monotonic

import numpy as np

from .core import Coordinates, Image, Job, ProcessingError
from .io import export_image, load_image

HUGIN = ('pto_gen', 'cpfind', 'cpclean', 'autooptimiser', 'pano_modify', 'nona', 'hugin_executor', 'enblend', 'hugin')


@dataclass(frozen=True)
class Invocation:
    status: int
    output: str


def stop_process(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def invoke(arguments, job=None, *, cwd=None, timeout=300, checked=True, include_error=True, environment=None):
    job = job or Job()
    job.check()
    args = [os.fspath(value) for value in arguments]
    env = os.environ | {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'LC_ALL': 'C'}
    if environment:
        env.update(environment)
    try:
        process = subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True, env=env)
    except OSError as exc:
        raise ProcessingError(f'Could not launch {Path(args[0]).name}: {exc}') from exc
    captured = bytearray()
    start = monotonic()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map() or process.poll() is None:
                job.check()
                if monotonic() - start > timeout:
                    raise ProcessingError(f'{Path(args[0]).name} exceeded the {timeout:g} second timeout.')
                for key, _ in selector.select(.10):
                    data = os.read(key.fd, 65536)
                    if data:
                        captured.extend(data)
                        if len(captured) > 262144:
                            del captured[:-262144]
                    else:
                        selector.unregister(key.fd)
        job.check()
    except BaseException:
        stop_process(process, signal.SIGTERM)
        try:
            process.wait(timeout=.7)
        except subprocess.TimeoutExpired:
            pass
        stop_process(process, signal.SIGKILL)
        process.wait()
        raise
    finally:
        process.stdout.close()
    output = captured.decode(errors='replace')
    if checked and process.returncode:
        tail = ' '.join(output.splitlines()[-5:]) if include_error else ''
        raise ProcessingError(f'{Path(args[0]).name} exited with status {process.returncode}.' + (f' {tail}' if tail else ''))
    return Invocation(process.returncode, output)


def find_tool(*names):
    for name in names:
        path = shutil.which(name)
        if path:
            return str(Path(path).resolve())
    return None


def version_line(text):
    for line in text.splitlines()[:20]:
        if re.search(r'\d+\.\d+', line):
            return line.strip()[:160]
    return ''


@dataclass(frozen=True)
class Capability:
    tool: str
    path: str | None
    version: str = ''
    operations: tuple[str, ...] = ()
    detail: str = ''
    models: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolRequest:
    operation: str
    model: str = ''
    strength: float = .5
    opacity: float = 1.
    region: tuple[int, int, int, int] | None = None
    feather: float = 18.


@dataclass
class ToolResult:
    image: Image
    residual: Image
    background: Image | None
    receipt: dict


class Adapter:
    def __init__(self, executable=None):
        self.executable = executable

    def validate_input(self, image, request):
        if image.domain != 'linear':
            raise ProcessingError('External sky operations require unstretched scene-linear RGB.')
        if not 0 <= request.strength <= 1 or not 0 <= request.opacity <= 1 or not 0 <= request.feather <= 500:
            raise ProcessingError('Tool strength and opacity must be between zero and one.')
        x0, y0, x1, y1 = request.region or (0, 0, image.width, image.height)
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ProcessingError('External processing region must lie inside the sky master.')
        region = np.s_[y0:y1, x0:x1]
        if min(x1-x0, y1-y0) < 24 or not image.valid[region].all():
            raise ProcessingError('Choose a sky-only rectangle of at least 24 × 24 pixels with full valid coverage.')
        crop = Image(image.rgb[region], coordinates=Coordinates(image.coordinates.space, image.coordinates.anchor,
                     image.coordinates.history + ('external sky rectangle',)), sources=image.sources)
        return region, crop

    def validate_output(self, before, path, job, *, expect_background=False):
        if not path.is_file() or path.is_symlink():
            raise ProcessingError('The tool did not create the requested regular output image.')
        result = load_image(path, job, transfer='linear')
        if result.shape != before.shape or not result.valid.all() or result.metadata.get('bits', 32) != 32:
            raise ProcessingError('The external result has unexpected dimensions, coverage, or precision.')
        original = np.quantile(before.rgb, [.02, .5, .98])
        returned = np.quantile(result.rgb, [.02, .5, .98])
        before_range, after_range = original[2] - original[0], returned[2] - returned[0]
        if not expect_background and before_range > .0001 and not .095 <= (after_range / before_range) <= 9:
            raise ProcessingError('The external result appears to have rescaled the working range.')
        if not expect_background and before_range > .0001 and abs(original[1] - returned[1]) > max(.15, 4*before_range):
            raise ProcessingError('The external result changed the working intensity offset unexpectedly.')
        return result

    def cancel(self, job):
        job.cancel.set()

    def run(self, image, request, job=None):
        job = job or Job()
        capability = self.probe(request.operation, job)
        if request.operation not in capability.operations:
            raise ProcessingError(capability.detail or 'The installed version does not expose that operation.')
        region, crop = self.validate_input(image, request)
        with tempfile.TemporaryDirectory(prefix='nightscape-tool-') as folder:
            work = Path(folder)
            if shutil.disk_usage(work).free < crop.rgb.nbytes * 4 + 64 * 1024**2:
                raise ProcessingError('Insufficient scratch space for the external round trip.')
            job.report(f'Running {capability.tool}', .15)
            input_path, output_path, background, actual_model = self.execute(capability, crop, request, work, job)
            result = self.validate_output(crop, output_path, job)
            background_image = (self.validate_output(crop, background, job, expect_background=True)
                                if background else None)
            job.report('Validating external output', .9)
            delta = result.rgb - crop.rgb
            if request.region and request.feather:
                from .edit import smoothstep
                left, top, right, bottom = request.region
                yy, xx = np.ogrid[0:crop.height, 0:crop.width]
                weight = np.ones(crop.shape, dtype='f4')
                for distance, internal in ((xx, left > 0), (crop.width-1-xx, right < image.width),
                                           (yy, top > 0), (crop.height-1-yy, bottom < image.height)):
                    if internal:
                        weight *= smoothstep(distance/request.feather)
                delta *= weight[..., None]
            output = image.rgb.copy()
            output[region] += delta * request.opacity
            residual = np.zeros_like(image.rgb)
            residual[region] = delta
            valid = np.zeros(image.shape, bool)
            valid[region] = True
            receipt = {'tool': capability.tool, 'version': capability.version, 'executable': capability.path,
                       'model': actual_model or request.model or 'vendor default not identified in tool output',
                       'operation': request.operation,
                       'parameters': asdict(request), 'device': 'CPU', 'input': input_path.suffix,
                       'crop_shape': list(crop.shape), 'output_shape': list(result.shape),
                       'input_range': [float(crop.rgb.min()), float(crop.rgb.max())],
                       'output_range': [float(result.rgb.min()), float(result.rgb.max())]}
            rendered = replace(image, rgb=output, metadata=image.metadata | {'external': receipt})
            return ToolResult(rendered, Image(residual, valid, image.coordinates, image.sources), background_image, receipt)


class GraXpert(Adapter):
    name = 'GraXpert'

    def probe(self, operation=None, job=None):
        executable = self.executable or find_tool('GraXpert', 'GraXpert-linux', 'graxpert')
        if not executable:
            return Capability(self.name, None, detail='GraXpert executable is missing.')
        try:
            version = invoke([executable, '--version'], job, timeout=12, checked=False).output
            detected = version_line(version)
            operations, models = [], set()
            for keyword in (operation,) if operation else ('background-extraction', 'denoising'):
                if keyword is None:
                    continue
                help_text = invoke([executable, '-cli', '-cmd', keyword, '-h'], job, timeout=15, checked=False).output
                if not re.search(r'(?<![\w-])-ai_version\b', help_text) or '-output' not in help_text or not detected:
                    continue
                required = '-strength' if keyword == 'denoising' else '-smoothing'
                if required in help_text:
                    operations.append(keyword)
                match = re.search(r'available locally:\s*\[([^\]]*)\]', help_text)
                if match:
                    models.update(re.findall(r'\b\d+\.\d+(?:\.\d+)?\b', match[1]))
            detail = ('Detected documented CLI flags. Install the appropriate model through GraXpert.'
                      if operations else 'Installed GraXpert CLI version or operation flags could not be verified.')
            return Capability(self.name, executable, detected, tuple(operations), detail, tuple(sorted(models)))
        except ProcessingError as exc:
            if job:
                job.check()
            return Capability(self.name, executable, detail=str(exc))

    def execute(self, capability, crop, request, work, job):
        if not request.model or request.model not in capability.models:
            raise ProcessingError('Choose an installed model version reported by GraXpert diagnostics. Set up models in GraXpert.')
        source, target = work / 'input.fits', work / 'result.fits'
        export_image(crop, source, 32, job=job)
        args = [capability.path, source, '-cli', '-cmd', request.operation, '-output', str(target.with_suffix('')),
                '-gpu', 'false', '-ai_version', request.model]
        if request.operation == 'denoising':
            args += ['-strength', str(request.strength)]
        else:
            args += ['-smoothing', str(request.strength), '-correction', 'Subtraction', '-bg']
        invoke(args, job, cwd=work, timeout=1800)
        background = None
        if request.operation == 'background-extraction':
            matches = [path for path in sorted(work.glob('*.fits')) if 'background' in path.stem.lower() or path.stem.lower().endswith('_bg')]
            if len(matches) != 1:
                raise ProcessingError('GraXpert did not return an identifiable background model for review.')
            background = matches[0]
        return source, target, background, request.model


RC_OPERATIONS = {'bxt': 'BlurXTerminator', 'nxt': 'NoiseXTerminator', 'sxt': 'StarXTerminator'}


class RCAstro(Adapter):
    name = 'RC Astro'

    def probe(self, operation=None, job=None):
        executable = self.executable or find_tool('rc-astro')
        if not executable:
            return Capability(self.name, None, detail='The standalone rc-astro executable is missing.')
        try:
            version = invoke([executable, '--version'], job, timeout=8, checked=False, include_error=False).output
            detected = version_line(version)
            if not detected:
                version = invoke([executable, '--help'], job, timeout=8, checked=False, include_error=False).output
                detected = version_line(version)
            operations, notes = [], []
            for code in (operation,) if operation else RC_OPERATIONS:
                if code not in RC_OPERATIONS:
                    continue
                help_text = invoke([executable, code, '--help'], job, timeout=8, checked=False, include_error=False).output
                if not all(flag in help_text for flag in ('--output', '--depth', '--engine', '--license')) or not detected:
                    notes.append(f'{RC_OPERATIONS[code]} flags or CLI version could not be verified.')
                    continue
                license_state = invoke([executable, code, '--license'], job, timeout=8, checked=False, include_error=False)
                text = license_state.output.lower()
                positive = any(re.search(pattern, text) for pattern in
                               (r'\bpermanently licensed\b', r'\blicen[cs]e\s+(?:is\s+)?(?:active|valid)\b',
                                r'\blicensed to\b', r'\btrial (?:licen[cs]e|expires|valid|active)\b'))
                negative = re.search(r'\b(?:unlicensed|expired|not activated|not licensed|no (?:valid )?licen[cs]e)\b', text)
                if license_state.status == 0 and positive and not negative:
                    operations.append(code)
                else:
                    notes.append(f'{RC_OPERATIONS[code]} license is inactive or its status format is unsupported.')
            return Capability(self.name, executable, detected, tuple(operations), ' '.join(notes) or
                              'Product-specific flags and active licenses detected.')
        except ProcessingError as exc:
            if job:
                job.check()
            return Capability(self.name, executable, detail=str(exc))

    def execute(self, capability, crop, request, work, job):
        source, target = work / 'input.tif', work / 'result.tif'
        export_image(crop, source, 32, job=job)
        args = [capability.path, request.operation, source, '--output', target, '--depth', '32F', '--engine', 'cpu']
        help_text = invoke([capability.path, request.operation, '--help'], job, timeout=8, checked=False, include_error=False).output
        if request.operation == 'bxt':
            if '--sharpen-stars' not in help_text:
                raise ProcessingError('The installed BlurXTerminator does not advertise stellar sharpening.')
            args += ['--sharpen-stars', str(.7 * request.strength)]
        elif request.operation == 'nxt':
            if '--denoise' not in help_text:
                raise ProcessingError('The installed NoiseXTerminator does not advertise the supported denoise option.')
            args += ['--denoise', str(request.strength)]
        if request.model:
            if '--ml-version' not in help_text or not re.fullmatch(r'[1-9]\d{0,3}', request.model):
                raise ProcessingError('This product requires a positive integer model version supported by its CLI.')
            args += ['--ml-version', request.model]
        execution = invoke(args, job, cwd=work, timeout=1800, include_error=False)
        identified = re.search(r'\bAI\s+version\s+([\d.]+)', execution.output, flags=re.IGNORECASE)
        return source, target, None, identified[1] if identified else request.model


def diagnostics(job=None):
    job = job or Job()
    return {'GraXpert': asdict(GraXpert().probe(job=job)), 'RC Astro': asdict(RCAstro().probe(job=job)),
            'Hugin': {name: find_tool(name) for name in HUGIN}, 'Astrometry.net': {'solve-field': find_tool('solve-field')}}


def save_external_result(project, result, signature, job):
    """Store the unblended measured residual as a validated, content-addressed asset."""
    from hashlib import sha256
    import json

    from .project import fingerprint

    if not project.root:
        raise ProcessingError('Save the project before adding an external sky result.')
    root = project.root / 'assets'
    if root.is_symlink() or not root.is_dir():
        raise ProcessingError('Project assets directory is unavailable.')
    key = sha256(json.dumps({'input': signature, 'tool': result.receipt}, sort_keys=True).encode()).hexdigest()
    asset = f'sky-tool-{key}.fits'
    path = root / asset
    export_image(result.residual, path, 32, job=job)
    record = {'asset': asset, 'sha256': fingerprint(path)['sha256'], 'signature': signature, 'opacity': 1.,
              'receipt': result.receipt}
    if result.background is not None:
        background_asset = f'sky-background-{key}.fits'
        background = root / background_asset
        export_image(result.background, background, 32, job=job)
        record.update(background_asset=background_asset, background_sha256=fingerprint(background)['sha256'])
    return record


def read_saved_product(operation, root, signature, job, background=False):
    from .project import fingerprint

    asset, checksum, prefix = ('background_asset', 'background_sha256', 'background') if background else ('asset', 'sha256', 'tool')
    name = operation.get(asset, '')
    if operation.get('signature') != signature:
        raise ProcessingError('The external sky result is stale. Refresh it for this sky stack or clear it.')
    if not root or not re.fullmatch(rf'sky-{prefix}-[a-f0-9]{{64}}\.fits', name):
        raise ProcessingError('The requested external diagnostic was not produced by this operation.')
    path = root / 'assets' / name
    if path.is_symlink() or fingerprint(path)['sha256'] != operation.get(checksum):
        raise ProcessingError('The saved external sky asset was changed or moved.')
    return load_image(path, job)


def apply_saved_external(image, operation, root, signature, job, selection=None):
    residual = read_saved_product(operation, root, signature, job)
    if residual.shape != image.shape or np.any(residual.valid & ~image.valid):
        raise ProcessingError('External sky residual coverage does not match the current master.')
    opacity = operation.get('opacity', 1.)
    if not 0 <= opacity <= 1:
        raise ProcessingError('External sky opacity is outside the supported range.')
    delta = np.where(residual.valid[..., None], residual.rgb * opacity, 0)
    if selection is not None:
        delta *= selection[..., None]
    return replace(image, rgb=image.rgb + delta, metadata=image.metadata | {'external': operation.get('receipt', {})})
