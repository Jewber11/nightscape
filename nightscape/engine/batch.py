"""Run saved projects in a sequential, no-overwrite export queue."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from uuid import uuid4

from .color import INTENTS, read_profile, rgb_transform
from .core import Cancelled, Job, ProcessingError
from .io import export_image
from .pipeline import process, processing_receipt, render
from .presets import ScopedPreset, apply_scoped_presets, read_scoped_preset
from .project import atomic_json, load_project


PRODUCTS = ('composite', 'sky', 'foreground', 'stars', 'mask', 'coverage', 'foreground-coverage', 'effective',
            'rejection', 'focus-sources', 'motion', 'horizon-gaps', 'edge-difference', 'ha-signal', 'red-emission',
            'external-residual', 'external-background')
PHOTO_PRODUCTS = {'composite', 'sky', 'foreground', 'stars'}
FORMATS = {
    'tiff16': ('.tif', 16),
    'tiff32': ('.tif', 32),
    'fits': ('.fits', 32),
    'jpeg': ('.jpg', 16),
    'png': ('.png', 16),
}


@dataclass(frozen=True)
class BatchOptions:
    product: str = 'composite'
    format: str = 'tiff16'
    presets: tuple[ScopedPreset, ...] = ()
    recover: bool = False
    output_icc: bytes | None = None
    intent: str = 'relative'
    sharpen: float = 0.
    private: bool = False


@dataclass(frozen=True)
class BatchSetup:
    projects: tuple[Path, ...]
    directory: Path
    product: str = 'composite'
    format: str = 'tiff16'
    presets: tuple[Path, ...] = ()
    recover: bool = False
    output_icc: Path | None = None
    intent: str = 'relative'
    sharpen: float = 0.
    private: bool = False

    def prepare(self):
        options = BatchOptions(
            product=self.product, format=self.format, recover=self.recover, intent=self.intent, sharpen=self.sharpen,
            private=self.private,
            presets=tuple(read_scoped_preset(path) for path in self.presets),
            output_icc=read_profile(self.output_icc) if self.output_icc is not None else None,
        )
        return plan_batch(self.projects, self.directory, options)


def save_batch_setup(path, setup):
    validate_batch_options(setup.product, setup.format, setup.output_icc is not None, setup.intent, setup.sharpen)
    if not setup.projects:
        raise ProcessingError('Add at least one saved project to the batch setup.')
    root = Path(path).absolute().parent.resolve()
    atomic_json(path, {
        'version': 1, 'projects': [relpath(item, root) for item in setup.projects],
        'output_directory': relpath(setup.directory, root), 'product': setup.product, 'format': setup.format,
        'presets': [relpath(item, root) for item in setup.presets], 'recover_autosave': setup.recover,
        'output_icc': relpath(setup.output_icc, root) if setup.output_icc else None,
        'intent': setup.intent, 'output_sharpening': setup.sharpen, 'private': setup.private,
    })


def read_batch_setup(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        data = stream.read(1_048_577)
    if len(data) > 1_048_576:
        raise ProcessingError('The batch setup exceeds 1 MiB.')

    def resolve(value):
        if not isinstance(value, str) or not value or '\x00' in value:
            raise ValueError('Expected a project, output directory, preset or ICC path.')
        return (path.parent / value).resolve()

    try:
        document = json.loads(data.decode('utf-8'))
        projects, presets = document['projects'], document.get('presets', [])
        if document.get('version') != 1 or not isinstance(projects, list) or not isinstance(presets, list) or not projects:
            raise ValueError('Expected a version 1 batch setup with at least one project.')
        product, format_ = document.get('product', 'composite'), document.get('format', 'tiff16')
        recover, intent = document.get('recover_autosave', False), document.get('intent', 'relative')
        private = document.get('private', False)
        sharpen = document.get('output_sharpening', 0.)
        if not isinstance(recover, bool) or not isinstance(private, bool) or type(sharpen) not in (int, float):
            raise ValueError('Invalid format, rendering intent or output setting.')
        icc = document.get('output_icc')
        validate_batch_options(product, format_, icc is not None, intent, sharpen)
        return BatchSetup(projects=tuple(map(resolve, projects)), directory=resolve(document['output_directory']),
                          product=product, format=format_, presets=tuple(map(resolve, presets)), recover=recover,
                          output_icc=None if icc is None else resolve(icc), intent=intent, sharpen=sharpen,
                          private=private)
    except (AttributeError, KeyError, TypeError, ValueError, ProcessingError) as exc:
        raise ProcessingError(f'Could not read batch setup {path.name}: {exc}') from exc


@dataclass(frozen=True)
class BatchItem:
    project: Path
    image: Path

    @property
    def receipt(self):
        return self.image.with_name(self.image.name + '.nightscape.json')


@dataclass(frozen=True)
class BatchPlan:
    directory: Path
    options: BatchOptions
    items: tuple[BatchItem, ...]


def project_folder(path):
    if path.suffix == '.nightscape-project' or path.name == 'project.json':
        return path.parent
    return path


def validate_batch_options(product, format_, custom_icc, intent, sharpen):
    if product not in PRODUCTS or format_ not in FORMATS:
        raise ProcessingError('Choose a supported batch product and format.')
    if intent not in INTENTS or (not custom_icc and intent != 'relative'):
        raise ProcessingError('A custom RGB ICC profile is required for this rendering intent.')
    if custom_icc and (format_ != 'tiff16' or product not in PHOTO_PRODUCTS):
        raise ProcessingError('Custom RGB ICC profiles require a 16-bit photographic TIFF export.')
    if not 0 <= sharpen <= 1:
        raise ProcessingError('Output sharpening must be between zero and one.')
    if sharpen and (product not in PHOTO_PRODUCTS or format_ in {'tiff32', 'fits'}):
        raise ProcessingError('Output sharpening requires a rendered photographic export.')


def plan_batch(projects, directory, options=None):
    options = options or BatchOptions()
    validate_batch_options(options.product, options.format, options.output_icc is not None, options.intent,
                           options.sharpen)
    directory = Path(directory).resolve()
    suffix, _ = FORMATS[options.format]
    selected = list(dict.fromkeys(Path(path).resolve() for path in projects))
    if not selected:
        raise ProcessingError('Add at least one saved project to the batch.')
    used = set()
    items = []
    for index, path in enumerate(selected, 1):
        if options.private:
            stem = f'nightscape-{index:03d}'
        else:
            folder = project_folder(path)
            stem = folder.stem.encode('utf-8', errors='replace')[:150].decode('utf-8', errors='ignore') or 'Nightscape'
        label = stem if options.product == 'composite' else f'{stem}-{options.product}'
        name, counter = label + suffix, 2
        while name.casefold() in used:
            name = f'{label}-{counter}{suffix}'
            counter += 1
        used.add(name.casefold())
        items.append(BatchItem(path, directory / name))
    return BatchPlan(directory, options, tuple(items))


def render_batch_item(item, options, batch_details, job):
    project = apply_scoped_presets(load_project(item.project, recover=options.recover), options.presets)
    masters = process(project, job)
    image = render(masters, project.recipe, options.product, job)
    job.report('Writing output', .98)
    _, bits = FORMATS[options.format]
    originals = (frame.source(project.root) for frame in project.frames)
    exported = export_image(image, item.image, bits, originals, job, output_icc=options.output_icc,
                            intent=options.intent, sharpen=options.sharpen, overwrite=False, private=options.private)
    receipt = processing_receipt(project, masters, exported, write_project=False)
    if not options.private:
        receipt['batch'] = batch_details | {'project': str(project.root), 'recovered_autosave': project.recovered}
    try:
        atomic_json(item.receipt, receipt, overwrite=False)
    except (OSError, ValueError) as exc:
        return {'export': exported, 'warning': f'Could not write the batch receipt: {exc}'}
    return {'export': exported, 'receipt': str(item.receipt)}


def private_batch_report(report):
    summary = {key: report[key] for key in ('version', 'product', 'format', 'cancelled', 'counts')}
    summary.update(private=True, manifest=Path(report['manifest']).name, items=[])
    if 'manifest_warning' in report:
        summary['manifest_warning'] = 'The batch report could not be updated.'
    for item in report['items']:
        safe = {'output': Path(item['output']).name, 'status': item['status']}
        if 'export' in item:
            safe['export'] = item['export']
        if 'receipt' in item:
            safe['receipt'] = Path(item['receipt']).name
        if 'warning' in item:
            safe['warning'] = 'The image was written. Could not save its receipt.'
        summary['items'].append(safe)
    return summary


def run_batch(plan, job=None, on_item=None):
    job = job or Job()
    options = plan.options
    if options.output_icc is not None:
        with rgb_transform('linear', options.output_icc, options.intent):
            pass
    plan.directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    identifier = uuid4().hex[:10]
    if not options.private:
        identifier = f'{timestamp:%Y%m%dT%H%M%SZ}-{identifier}'
    manifest = plan.directory / f'nightscape-batch-{identifier}.json'
    records = [{'project': str(item.project), 'output': str(item.image), 'status': 'pending'} for item in plan.items]
    report = {'version': 1, 'started': timestamp.isoformat(), 'manifest': str(manifest), 'product': options.product,
              'format': options.format, 'recover_autosave': options.recover,
              'output_sharpening': options.sharpen,
              'presets': [{'name': preset.name, 'scope': preset.scope, 'sha256': preset.digest}
                          for preset in options.presets],
              'cancelled': False, 'items': records}
    if options.output_icc is not None:
        report['output_icc'] = {'sha256': sha256(options.output_icc).hexdigest(), 'intent': options.intent}

    def save(*, first=False):
        report['counts'] = dict(Counter(record['status'] for record in records))
        try:
            atomic_json(manifest, private_batch_report(report) if options.private else report, overwrite=not first)
        except OSError as exc:
            if first:
                raise ProcessingError(f'Could not create the batch report in {plan.directory}: {exc}') from exc
            report['manifest_warning'] = str(exc)

    def set_item(index, status, **details):
        record = records[index]
        record.update(status=status, **details)
        if on_item is not None:
            on_item(index, record.copy())

    save(first=True)
    batch_details = {'manifest': str(manifest), 'presets': report['presets']}
    for index, item in enumerate(plan.items):
        fraction = 0.
        label = f'{index+1}/{len(plan.items)} · {project_folder(item.project).name}'

        def progress(message, value):
            nonlocal fraction
            fraction = max(fraction, min(value, 1.))
            job.report(f'{label} · {message}', (index+fraction)/len(plan.items))

        current = Job(job.cancel, progress)
        try:
            job.check()
            if any(path.exists() or path.is_symlink() for path in (item.image, item.receipt)):
                set_item(index, 'skipped', message='The image or receipt already exists.')
            else:
                set_item(index, 'running')
                save()
                progress('Loading project', 0.)
                details = render_batch_item(item, options, batch_details, current)
                set_item(index, 'exported', **details)
        except Cancelled:
            set_item(index, 'cancelled', message='Canceled before publication.')
            report['cancelled'] = True
            for remaining in range(index+1, len(plan.items)):
                set_item(remaining, 'not run')
            break
        except FileExistsError:
            set_item(index, 'skipped', message='Another writer published the output first.')
        except (ProcessingError, OSError, ValueError) as exc:
            set_item(index, 'failed', message=str(exc))
        save()
    report['finished'] = datetime.now(timezone.utc).isoformat()
    save()
    return private_batch_report(report) if options.private else report
