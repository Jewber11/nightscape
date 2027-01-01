"""Offline project execution using the same stages as the Qt application."""
import argparse
from dataclasses import replace
import json
import signal
import sys
from pathlib import Path

from .engine.batch import FORMATS, PHOTO_PRODUCTS, PRODUCTS, BatchSetup, read_batch_setup, run_batch
from .engine.color import INTENTS, read_profile
from .engine.core import Cancelled, Job, ProcessingError
from .engine.io import SUPPORTED, export_image, load_image, raw_api
from .engine.lens_profiles import PROJECTIONS as LENS_PROJECTIONS, calibrate_lens, read_lens_matches, read_lens_profile
from .engine.pipeline import SKY_ROLES, frame_lens, process, processing_receipt, render
from .engine.project import Mode, Project, Role, atomic_json, load_project

def paths(inputs):
    for item in inputs:
        if item.is_dir():
            yield from (path for path in sorted(item.iterdir()) if path.is_file() and path.suffix.lower() in SUPPORTED)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(prog='nightscape-cli', description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    create = subcommands.add_parser('create', help='Create a project from files or folders')
    create.add_argument('project', type=Path)
    create.add_argument('sources', nargs='+', type=Path)
    create.add_argument('--foreground', nargs='+', type=Path, default=[])
    create.add_argument('--portable', action='store_true')
    create.add_argument('--mode', choices=list(Mode), default=Mode.FOREGROUND)
    create.add_argument('--method', choices=('Mean', 'Median', 'Robust mean'), default='Robust mean')
    stack = subcommands.add_parser('render', help='Run the saved recipe and export a product')
    stack.add_argument('project', type=Path)
    stack.add_argument('destination', type=Path)
    stack.add_argument('--product', choices=PRODUCTS, default='composite')
    stack.add_argument('--bits', type=int, choices=(16, 32), default=16)
    stack.add_argument('--output-icc', type=Path, help='Embed a custom RGB ICC in a 16-bit photographic TIFF.')
    stack.add_argument('--intent', choices=INTENTS, default='relative', help='Rendering intent for a custom output ICC.')
    stack.add_argument('--output-sharpen', type=float, default=0., metavar='AMOUNT',
                       help='Sharpen final rendered pixels at an amount between 0 and 1.')
    stack.add_argument('--quiet', action='store_true')
    stack.add_argument('--saved', action='store_true', help='Run the saved project without the autosave journal')
    stack.add_argument('--private', action='store_true', help='Omit capture details and FITS sky coordinates.')
    batch = subcommands.add_parser('batch', help='Queue exports from several saved projects')
    batch.add_argument('projects', type=Path, nargs='*')
    batch.add_argument('--setup', type=Path, help='Open a saved batch setup.')
    batch.add_argument('--output-directory', '-o', type=Path, help='Destination for exported images and receipts.')
    batch.add_argument('--product', choices=PRODUCTS, default='composite')
    batch.add_argument('--format', choices=FORMATS, default='tiff16')
    batch.add_argument('--preset', type=Path, action='append', default=[],
                       help='Apply a scoped finishing preset to each project. May be repeated.')
    batch.add_argument('--recover-autosave', action='store_true', help='Use a newer valid autosave journal when available.')
    batch.add_argument('--output-icc', type=Path, help='Embed a custom RGB ICC in a 16-bit photographic TIFF.')
    batch.add_argument('--intent', choices=INTENTS, default='relative')
    batch.add_argument('--output-sharpen', type=float, default=0., metavar='AMOUNT')
    batch.add_argument('--quiet', action='store_true')
    batch.add_argument('--private', action='store_true', help='Omit capture details and use numbered output filenames.')
    inspect = subcommands.add_parser('inspect', help='Decode and report image properties')
    inspect.add_argument('image', type=Path)
    check = subcommands.add_parser('verify', help='Verify all project source fingerprints')
    check.add_argument('project', type=Path)
    sessions = subcommands.add_parser('sessions', help='Inspect or assign capture sessions and response options')
    sessions.add_argument('project', type=Path)
    sessions.add_argument('--assign', action='append', metavar='SOURCE_ID=NAME', default=[],
                          help='Set one session name. An empty name restores capture-night grouping.')
    sessions.add_argument('--sky-response', choices=('compatible', 'reviewed-mixed'))
    sessions.add_argument('--ground-scope', choices=('reference-session', 'all'))
    lens_fit = subcommands.add_parser('calibrate-lens', help='Fit a reusable lens profile from matched catalog stars')
    lens_fit.add_argument('image', type=Path)
    lens_fit.add_argument('matches', type=Path, help='CSV of decoded x,y and matching ra_deg,dec_deg.')
    lens_fit.add_argument('destination', type=Path)
    lens_fit.add_argument('--field', type=float, required=True, help='Approximate horizontal field in degrees.')
    lens_fit.add_argument('--projection', choices=LENS_PROJECTIONS, default='Rectilinear')
    lens_fit.add_argument('--name', required=True)
    lens_fit.add_argument('--camera', help='Camera identity override.')
    lens_fit.add_argument('--lens', help='Lens identity override.')
    lens_fit.add_argument('--focal-mm', type=float, help='Physical focal length metadata override.')
    lens_use = subcommands.add_parser('apply-lens-profile', help='Embed a profile in a saved project or remove it')
    lens_use.add_argument('project', type=Path)
    lens_use.add_argument('profile', nargs='?', type=Path)
    lens_use.add_argument('--clear', action='store_true')
    mosaic = subcommands.add_parser('mosaic', help='Stack named panels and assemble independent Hugin solutions')
    mosaic.add_argument('project', type=Path)
    mosaic.add_argument('work_directory', type=Path)
    mosaic.add_argument('destination', type=Path)
    mosaic.add_argument('--projection', choices=('Rectilinear', 'Cylindrical', 'Equirectangular'), default='Cylindrical')
    mosaic.add_argument('--panel-fov', type=float, default=70.)
    mosaic.add_argument('--width', type=int, default=0)
    mosaic.add_argument('--level', action='store_true', help='Estimate panorama leveling from the terrestrial solution.')
    mosaic.add_argument('--crop', type=float, nargs=4, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
                        help='Crop the shared panorama in normalized coordinates from 0 to 1.')
    mosaic.add_argument('--order', nargs='+')
    mosaic.add_argument('--reference')
    mosaic.add_argument('--reference-time', metavar='ISO_TIME',
                        help='Sky time with a UTC offset. A time shift requires a calibrated WCS on the reference panel.')
    mosaic.add_argument('--panel-wcs', metavar='PANEL=PATH', action='append', default=[],
                        help='Calibrated FITS WCS for a panel’s decoded sky reference. May be repeated.')
    mosaic.add_argument('--resume', action='store_true')
    mosaic.add_argument('--no-sky-gradients', action='store_true',
                        help='Match panel exposure and color without spatial sky correction.')
    mosaic.add_argument('--private', action='store_true', help='Omit capture details from the final image and printed receipt.')
    solve = subcommands.add_parser('solve', help='Solve the unstretched sky and save checked WCS in the project')
    solve.add_argument('project', type=Path)
    solve.add_argument('--field', type=float, nargs=2, default=(1., 170.))
    solve.add_argument('--config', type=Path)
    solve.add_argument('--catalog', type=Path, help='Use a local constrained catalog solve instead of Astrometry.net')
    solve.add_argument('--pointing', nargs=2, type=float, metavar=('RA_DEG', 'DEC_DEG'))
    solve.add_argument('--known-fov', type=float, help='Measured horizontal field for the local rectilinear solve')
    solve.add_argument('--epoch', type=float)
    color = subcommands.add_parser('photometry', help='Fit broadband RGB gains against a local response catalog')
    color.add_argument('project', type=Path)
    color.add_argument('catalog', type=Path)
    color.add_argument('--response', required=True)
    color.add_argument('--epoch', type=float)
    color.add_argument('--wcs', type=Path)
    color.add_argument('--apply-review-fit', action='store_true')
    plugin = subcommands.add_parser('external', help='Run an installed sky tool and save its result in a project')
    plugin.add_argument('project', type=Path)
    plugin.add_argument('operation', choices=('background-extraction', 'denoising', 'bxt', 'nxt', 'sxt'))
    plugin.add_argument('--region', nargs=4, type=int, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    plugin.add_argument('--model', default='')
    plugin.add_argument('--strength', type=float, default=.5)
    plugin.add_argument('--opacity', type=float, default=1.)
    subcommands.add_parser('diagnostics', help='List installed decoder and external tool capabilities')
    args = parser.parse_args(argv)
    try:
        if args.command == 'create':
            if (args.project / 'project.json').exists():
                raise ProcessingError('That project already exists. Choose a new project location.')
            project = Project()
            project.add(paths(args.sources))
            for frame in project.add(paths(args.foreground)):
                frame.role = Role.GROUND
            if not project.frames:
                raise ProcessingError('No supported inputs were found.')
            project.recipe.mode, project.recipe.method = Mode(args.mode), args.method
            print(project.save(args.project, portable=args.portable))
        elif args.command in ('render', 'batch'):
            last_message = ''
            private = args.private
            def progress(message, fraction):
                nonlocal last_message
                if not args.quiet and not private and message != last_message:
                    print(message, file=sys.stderr, flush=True)
                last_message = message
            job = Job(progress=progress)
            signal.signal(signal.SIGINT, lambda *_: job.cancel.set())
            if args.command == 'batch':
                if args.setup:
                    if (args.projects or args.preset or args.output_icc or args.recover_autosave or args.output_sharpen or
                            args.product != 'composite' or args.format != 'tiff16' or args.intent != 'relative'):
                        raise ProcessingError('Use the saved setup with an optional output directory or supply the project settings explicitly.')
                    setup = read_batch_setup(args.setup)
                    if args.output_directory is not None:
                        setup = replace(setup, directory=args.output_directory)
                    if private:
                        setup = replace(setup, private=True)
                else:
                    if args.output_directory is None:
                        raise ProcessingError('Choose a batch output directory with --output-directory.')
                    setup = BatchSetup(projects=tuple(args.projects), directory=args.output_directory, product=args.product,
                                       format=args.format, presets=tuple(args.preset), recover=args.recover_autosave,
                                       output_icc=args.output_icc, intent=args.intent, sharpen=args.output_sharpen,
                                       private=private)
                private = setup.private
                def report_error(index, record):
                    if record['status'] == 'failed' and not args.quiet:
                        print(f"Item {index + 1} failed: {record['message']}", file=sys.stderr)
                report = run_batch(setup.prepare(), job, report_error if private else None)
                print(json.dumps(report, indent=2, allow_nan=False))
                if report['cancelled']:
                    return 130
                warnings = report.get('manifest_warning') or any(item.get('warning') for item in report['items'])
                return 1 if report['counts'].get('failed') or warnings else 0
            project = load_project(args.project, recover=not args.saved)
            if (args.output_icc or args.output_sharpen) and args.product not in PHOTO_PRODUCTS:
                raise ProcessingError('Choose a photographic product for a custom output ICC or output sharpening.')
            output_icc = read_profile(args.output_icc) if args.output_icc else None
            masters = process(project, job)
            image = render(masters, project.recipe, args.product, job)
            receipt = export_image(image, args.destination, args.bits, (frame.source(project.root) for frame in project.frames),
                                   job, output_icc=output_icc, intent=args.intent, sharpen=args.output_sharpen,
                                   private=private)
            print(json.dumps(processing_receipt(project, masters, receipt), indent=2, allow_nan=False))
        elif args.command == 'inspect':
            image = load_image(args.image)
            pixels = image.rgb[image.valid]
            print(json.dumps({'width': image.width, 'height': image.height, 'domain': image.domain,
                              'valid': int(image.valid.sum()), 'range': [float(pixels.min()), float(pixels.max())] if pixels.size else [],
                              'metadata': image.metadata}, indent=2))
        elif args.command == 'verify':
            project = load_project(args.project)
            for frame in project.frames:
                print(frame.inspect(project.root, verify=True))
        elif args.command == 'sessions':
            project = load_project(args.project)
            for assignment in args.assign:
                source, separator, name = assignment.partition('=')
                frame = project.lookup(source)
                if not separator or not frame or len(name) > 100 or any(ord(char) < 32 for char in name):
                    raise ProcessingError('Use --assign SOURCE_ID=NAME with a known source ID and a single-line session name.')
                frame.session = name.strip()
            if args.sky_response:
                project.recipe.allow_mixed_sky_response = args.sky_response == 'reviewed-mixed'
            if args.ground_scope:
                project.recipe.ground_session_only = args.ground_scope == 'reference-session'
            if args.assign or args.sky_response or args.ground_scope:
                project.save(project.root)
            print(json.dumps({'sources': [{'id': frame.id, 'name': frame.metadata.get('source_name', Path(frame.path).name),
                                           'role': frame.role, 'assigned_session': frame.session or None}
                                          for frame in project.frames],
                              'allow_mixed_sky_response': project.recipe.allow_mixed_sky_response,
                              'ground_session_only': project.recipe.ground_session_only}, indent=2))
        elif args.command == 'calibrate-lens':
            job = Job()
            signal.signal(signal.SIGINT, lambda *_: job.cancel.set())
            matches, digest = read_lens_matches(args.matches)
            frame = load_image(args.image, job=job)
            info = {'camera_model': args.camera, 'lens': args.lens, 'focal_length': args.focal_mm}
            metadata = frame.metadata | {key: value for key, value in info.items() if value is not None}
            profile = calibrate_lens(frame.shape, matches, field=args.field, projection=args.projection,
                                     name=args.name, metadata=metadata, digest=digest, job=job)
            atomic_json(args.destination, profile.state(), overwrite=False)
            print(json.dumps(profile.state(), indent=2, allow_nan=False))
        elif args.command == 'apply-lens-profile':
            if bool(args.profile) == args.clear:
                raise ProcessingError('Supply one lens profile file or choose --clear.')
            project = load_project(args.project)
            if args.clear:
                project.recipe.lens_profile = {}
            else:
                profile = read_lens_profile(args.profile)
                frame = project.lookup(project.recipe.sky_reference) or next(
                    (item for item in project.frames if item.included and item.role in SKY_ROLES), None)
                if frame:
                    image = load_image(frame.inspect(project.root), transfer=frame.transfer)
                    profile.for_frame(image.shape, image.metadata | frame.metadata)
                project.recipe.lens_profile = profile.state()
                project.recipe.sky_alignment = 'Camera rotation'
            print(project.save(project.root))
        elif args.command in ('mosaic', 'solve', 'photometry', 'external'):
            run_advanced(args)
        elif args.command == 'diagnostics':
            from .engine.external import diagnostics
            try:
                raw = {'version': raw_api().libraw_version().decode(), 'camera_entries': raw_api().libraw_cameraCount()}
            except ProcessingError as exc:
                raw = {'error': str(exc)}
            print(json.dumps({'LibRaw': raw, 'external': diagnostics()}, indent=2))
    except Cancelled as exc:
        print(exc, file=sys.stderr)
        return 130
    except (ProcessingError, OSError, ValueError) as exc:
        print(f'Nightscape: {exc}', file=sys.stderr)
        return 1
    return 0


def run_advanced(args):
    from .engine.external import GraXpert, RCAstro, ToolRequest, save_external_result
    from .engine.photometry import Astrometry, Catalog, Solution, calibrate_photometry, read_cards, solve_local_catalog
    from .engine.mosaic import assemble

    project = load_project(args.project)
    job = Job()
    signal.signal(signal.SIGINT, lambda *_: job.cancel.set())
    if args.command == 'mosaic':
        solutions = {}
        for assignment in args.panel_wcs:
            name, separator, path = assignment.partition('=')
            if not separator or not name.strip() or not path or name in solutions:
                raise ProcessingError('Use one --panel-wcs PANEL=PATH per named panel.')
            solutions[name] = path
        work = assemble(project, args.work_directory, projection=args.projection, fov=args.panel_fov,
                        width=args.width, order=args.order, reference=args.reference, reference_time=args.reference_time,
                        level=args.level, crop=args.crop, resume=args.resume, panel_wcs=solutions,
                        match_sky_gradients=not args.no_sky_gradients, job=job)
        exported = export_image(work.image, args.destination, 32, (frame.source(project.root) for frame in project.frames),
                                job, private=args.private)
        report = {'schema': 1, 'export': exported} if args.private else {'processing': work.report, 'export': exported}
        print(json.dumps(report, indent=2))
        return
    if 'Sky' in project.recipe.locked:
        raise ProcessingError('Unlock the Sky edit scope before saving a sky operation.')
    if project.recipe.mode == Mode.GROUND_ONLY:
        raise ProcessingError('Select an alignment mode with a sky branch before running sky measurements.')
    masters = process(project, job)
    sky = masters.sky.image
    signature = masters.report['signatures']['sky']
    if args.command == 'solve':
        if args.catalog:
            if args.pointing is None or args.known_fov is None:
                raise ProcessingError('A constrained local catalog solve needs --pointing and --known-fov.')
            lens = frame_lens(sky, project.recipe)
            if lens.projection != 'Rectilinear' or lens.k1 or lens.k2:
                raise ProcessingError('The constrained local solver requires a rectilinear image with negligible residual distortion.')
            solution, report = solve_local_catalog(sky, Catalog.load(args.catalog), args.pointing, args.known_fov, args.epoch, job)
        else:
            solution, report = Astrometry().solve(sky, args.field, args.config, job)
        project.recipe.sky_solution = {'cards': list(solution.cards), 'signature': signature, 'report': report}
        project.recipe.color_gains = [1., 1., 1.]
        project.recipe.photometry_report = {}
    elif args.command == 'photometry':
        saved = project.recipe.sky_solution
        if args.wcs:
            cards = read_cards(args.wcs)
        elif saved.get('signature') == signature:
            cards = saved['cards']
        else:
            cards = sky.metadata.get('wcs', [])
        solution = Solution.parse(cards, sky.shape)
        catalog = Catalog.load(args.catalog)
        calibration = calibrate_photometry(sky, solution, catalog, args.response, args.epoch)
        report = calibration.receipt()
        if calibration.confidence == 'review' and not args.apply_review_fit:
            print(json.dumps(report, indent=2))
            raise ProcessingError('Fit requires review. Inspect scatter and rerun with --apply-review-fit to accept.')
        project.recipe.photometry_report = report
        project.recipe.color_gains = calibration.gains
        project.recipe.sky_solution = {'cards': list(solution.cards), 'signature': signature}
    else:
        tool = RCAstro() if args.operation in ('bxt', 'nxt', 'sxt') else GraXpert()
        request = ToolRequest(args.operation, args.model, args.strength)
        if args.region:
            request = replace(request, region=tuple(args.region))
        if not 0 <= args.opacity <= 1:
            raise ProcessingError('Tool opacity must be between zero and one.')
        result = tool.run(sky, request, job)
        project.recipe.external_sky = save_external_result(project, result, signature, job)
        project.recipe.external_sky['opacity'] = args.opacity
        report = result.receipt
    job.check()
    project.save()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
