# Verification record

## Commands

The latest offscreen run collected 85 tests. Eighty-one passed and four optional host-tool smoke tests skipped for missing dependencies.

    make check
    make test
    make deb
    /usr/bin/python3 -m nightscape.cli verify "fixtures/sample/Nightscape Example.nightscape"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 -m fixtures.resource_benchmark build/resource-24mp
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 -m fixtures.mosaic_benchmark build/panorama-benchmark

The latest suite covers dual-domain geometry, known rotation and distortion, noise and coverage, rejection, manual focus and motion, HDR, conservative bias paths, profiled float and integer output, signed FITS, catalog gains, WCS, glow and Ha, and project recovery. [Numerical and project tests](../tests/test_engine.py)

The Qt suite imports photos, paints at decoded coordinates using the actual widget, stacks, reorders scoped edits, exercises undo and redo, exports and reopens the project. It checks panorama time, leveling and crop controls at workstation size and checks that originals retain their SHA-256 fingerprints. The test and screenshots use the actual desktop at 1366 × 768 with the Qt offscreen plugin. The host X11 display was inaccessible from the workspace sandbox, so live display and screen-reader checks remain unverified. [Desktop tests](../tests/test_desktop.py) · [Stack setup](../screenshots/stack-setup.png) · [Editor](../screenshots/editor.png)

The real-photograph pass used Darkest Hour by Risto Saukonpää, edited exposure and contrast in the native desktop, and verified the 2,560 × 1,600 sRGB ICC 16-bit TIFF created under **dist/**. The screenshot and edited example use the source photograph's LGPLv3 terms. [Real photograph in the editor](../screenshots/real-photograph.png) · [Attribution](../fixtures/real/README.md)

The print proof used the host's colord-data FOGRA39L Coated CMYK profile. Controlled color patches verify gamut warnings and paper-white simulation. Tests also verify exact embedding of an output ICC, a valid-pixel 16-bit round trip, sharpening across a tile boundary and desktop proof settings that leave the project and image unchanged. Previewing a 1000 × 667 test image with paper simulation and gamut warnings took about 1.16 seconds on this host, so proofing runs on a background worker. Physical printer and monitor calibration were outside this verification. [Print proof on Evening Glow](../screenshots/print-proof.png) · [Attribution](../fixtures/real/README.md)

The controlled star field checks that a single isolated unsaturated star shrinks from about 2.33 to 1.83 pixels by the second-moment radius measure, with RGB flux conservation and centroid agreement within 0.1 pixel. Saturated and crowded profiles and pixels outside the eligible aperture remain unchanged. The Qt test saves, undoes and reopens a star mark picked after crop, rotation and resize. The tiled glow test compares a 44-pixel radius against a full-image convolution across tile seams, coverage gaps and three redistribution strengths. These checks use synthetic stars. [Star review](../screenshots/stellar-review.png)

Batch tests use saved projects with independent references and output widths. They check reusable scoped presets, a portable setup with relative paths, saved and autosave recovery, locked scopes, cancellation and resume, duplicate output names, and a writer that creates the destination after preflight. The mixed queue finishes both valid projects around a failing entry. The Qt test loads a saved setup and verifies completed output and receipt files. [Batch export](../screenshots/batch-export.png)

Private export tests verify identical covered FITS pixels and validity with no WCS in the shared file. They check that the normal project receipt survives a later private export, that private receipts omit source details, and that a private batch's manifest uses numbered names for both successful and failed entries. The Qt batch test switches on the privacy option and checks the published receipt. [Private export](../screenshots/private-export.png)

Trail tests verify that translated keep marks retain the measured RGB with a one-sample coverage count in mean, median, and robust integration. A saved synthetic sequence preserves one streak segment, rejects another, and leaves the ground unchanged. The desktop test paints and erases marks, undoes the erase, and reopens the marks at the original source coordinates. Timing checks cover separate EXIF offsets and a reference-only sky with full foreground integration. Review with real moving aurora and heterogeneous capture sets remains pending. [Trail review](../screenshots/trail-review.png)

The synthetic hydrogen-alpha test recovered 0.729 for an injected continuum scale of 0.730 and measured stellar widths of 0.919 and 1.639 px for inputs of 0.92 and 1.64 px. It tests both directions of PSF matching, signed deficits, star-core protection, anchored mask correction and consistent coverage. A two-exposure stack recovers a relative gain of approximately 2.22 for an input fraction of 0.45. A Qt test changes the continuum multiplier at zero mix strength, undoes and redoes the edit, and reopens the saved project. Real narrowband measurements and field-dependent PSF performance still need capture data. [Measured Ha preview](../screenshots/ha-review.png)

The broadband red fixture recovered approximate continuum weights of 0.806 and 0.402 from inputs of 0.81 and 0.41. Tests preserve the injected diffuse signal, red stellar core, solid terrain and noise-only areas. They verify that the mask predicts the blend under measured color correction, that Ha-only signal stays separate, and that continuum clicks survive crop, rotation, resize, undo and reopen. The two rendered landscape photographs exercise conservative finishing. The automatic guard withheld a broad change in the full-resolution Evening Glow sky when about 60% was selected by the fit. A local mask permitted a confined edit in the controlled test. Real broadband nebula captures still need review. [RGB red nebula mask](../screenshots/red-nebula-review.png) · [Photograph attribution](../fixtures/real/README.md)

The simulated optical calibrations test both rectilinear and equidistant models with bad star correspondences and spatially distributed held-out stars. On the rectilinear fixture, held-out RMS fell from 3.81 px to 0.047 px, with 0.043 px RMS in the outer field. On a separate half-resolution sequence, the embedded profile registered all three sources with corner RMS below 0.07 px. The camera-space diagnostic measured the injected red/green centroid separation at approximately 0.22 px in the outer field and 0.02 px near the center. Qt and CLI reuse, crop/framing checks, and the native panoramic panel preparation have controlled tests. Real optical captures and Hugin remapping still require separate validation. [Lens profile controls](../screenshots/lens-profile.png)

The synthetic observing sessions test a 3.75-fold change in sky background at identical stellar throughput. The measured throughput remains 1.00. An attenuation of 0.48 is recovered as 0.48, and a six-second exposure relative to the 15-second reference reports throughput 1.00 and a gain of approximately 2.50. The four sky captures combine while the default terrain branch uses two reference-session inputs. Known response mismatches trigger an explicit review requirement. The test also covers alternate foreground scope, unchanged terrain under sky normalization, recorded local nights across midnight, and desktop session settings that survive reopen. Real changes in sky transparency and heterogeneous camera responses need capture data. [Capture session controls](../screenshots/capture-sessions.png)

The external-process runner tests cancellation and errors. Hugin, Astrometry.net, GraXpert and standalone RC Astro were absent on this host and their real smoke tests skip. Set the fixture environment variables described in [the optional test cases](../tests/test_optional.py) on an equipped workstation.

## Data and geometry

[The generator](../fixtures/generate.py) creates star/terrain truth, controlled noise, rotation, a transient and Bayer DNG. [The portable starter project](../fixtures/sample) is synthetic. [Additional scenarios](../fixtures/scenarios.py) generate focus and HDR brackets, an identified synthetic Ha source and a multirow panorama with known time-offset geometry, optional radial distortion and parallax. [Real photographs](../fixtures/real) are licensed published rendered landscape images for import and horizon inspection. They do not provide a real raw capture sequence.

In an independently inspected 720 × 450 six-frame synthetic run, the five moving-frame fits measured 0.048–0.082 output pixels RMS. Corner RMS measured 0.025–0.036 pixels with 33–36 matched corner stars. The acceptance suite separately requires under 0.5 pixels in its test field and corners. Known catalog gains are checked within 0.012 absolute gain with outlier rejection. Tiled vs untiled subpixel sampling agrees within 2 × 10^-7 on covered samples.

The replacement-terrain fixture verifies recovery of known RGB gains near the skyline, with exact preservation of solid sky, deep terrain, and the independent foreground export. Panorama scenarios verify direct star matching on rotated panels, WCS fallback across different image sizes, rejection of a mismatched focal length, and separate map responses for gaps, skyline disagreement and RGB differences. Hugin projection and remapping still require the installed renderer to execute the optional smoke test.

The sky-balance fixture uses three pre-aligned panels with known RGB exposure and gradient differences, a common diffuse structure and bright star, and a panel-local bright patch. Smooth sky matching reduced the 95th-percentile overlap disagreement from 24.9% to 0.18%. The output's 95th-percentile absolute RGB error was approximately 0.00014 in scene-linear values. Coverage and the bright star were preserved within the test tolerances, and the remaining bright patch appeared in the seam map. A separate test verifies gain-only matching for narrow overlaps and foreground panels. [Panorama setup](../screenshots/panorama-setup.png) · [Overlap tests](../tests/test_scenarios.py)

The reference-time tests move an equatorial star by the expected 15.041° in one hour, check EXIF offset handling, and verify that changing the sky pose preserves the relative orientation of multiple panels. A separate test checks that the final panorama crop selects the same pixels in the sky, terrain, blend mask and coverage planes. The renderer adds a mixed-angle marker probe when it uses a reconciled pose. That probe and automatic leveling require an installed Hugin backend.

The sky mask tests recover one-pixel branches and openings that disappear at proxy scale. The opacity test compares a linear blend to known fractions and checks validity and tile boundaries.

| Real photograph | Automatic sky landmarks | Automatic foreground landmarks | Foreground landmarks after review |
| --- | --- | --- | --- |
| Darkest Hour | 6 / 6 | 3 / 8 | 8 / 8 after two foreground polygons |
| Evening Glow | 6 / 7 | 8 / 8 | No manual comparison run |

The Darkest Hour estimate included reflected sky and part of the dark bank. The Evening Glow estimate missed one sky landmark under bright clouds. These selected landmarks do not estimate full-image mask accuracy. [Annotations](../fixtures/real/sky-landmarks.json) · [Real photo mask review in Qt](../screenshots/mask-review.png)

## Resource run

| Workload | Memory setting | Result | Wall time | Peak RSS | Newly written decode data |
| --- | --- | --- | --- | --- | --- |
| 64 × 6000 × 4000, fixed-terrain streaming mean | 4096 MiB | Completed | 101.154 s | 2,833,608 KiB | 312,000,000 B |
| 100 × 9000 × 5000, fixed-terrain streaming mean | 8192 MiB | Completed | 272.683 s | 6,874,252 KiB | 585,000,000 B |

The 100-frame run integrated all 5,000 rows and reported 100 nominal effective samples at the center. A concurrent retry was refused by the project checkpoint lock. Its failure is separate from the completed run. The checkpoint suite independently interrupts and resumes integration and compares the final pixels.

[64-frame receipt](results/fixed-terrain-64x24mp.json) · [100-frame receipt](results/fixed-terrain-100x45mp.json)

The host is Linux 7.0.0-44-generic x86_64, 12 logical CPUs, and 46 GiB RAM. OpenBLAS and OpenMP were restricted to one thread. These runs reference one ramp TIFF repeatedly by design. Decode caching reuses the identical source across references. The runs exercise full-size integration and disk checkpoints but do not establish performance for independent RAW decoding or rotation across distinct 24 MP sky images. A first 64-frame attempt before the reusable decode cache was added was terminated while decoding after approximately 17 GB of scratch. No completed export was produced by that attempt.

## Editor and native panorama performance

A 6000 × 4000 input produced a 1000 × 667 editor proxy. Across twelve cached exposure, contrast, saturation and RGBA conversions, the median was 138.5 ms and the slowest was 149.5 ms. These timings cover the render and display conversion, excluding event debounce and window painting. [Editor receipt](results/editor-preview-24mp.json)

Three disk-backed, pre-aligned 7600 × 3800 panels were blended using halo-aware tiles in 20.3 seconds at 1,940,124 KiB peak RSS. All canvas pixels were covered. The maximum red-channel ramp error was approximately 1.5 × 10^-6. This isolates the native blend from Hugin geometry. [Panorama blend receipt](results/tiled-panorama-blend.json)
