# Project format

A Nightscape project is a directory ending in **.nightscape**. Version 2 files have the following layout.

| Path | Content |
| --- | --- |
| **Open.nightscape-project** | Desktop file association. The descriptor opens the project in its own directory. |
| **project.json** | Schema, sources, references, anchored corrections, scoped adjustments, measured operations, and snapshots. |
| **autosave.json** | Recovery journal. A newer valid journal can be reopened after interruption. |
| **masks/** | Reserved for mask assets. Version 2 brush and polygon records are stored in the recipe for atomic transactions. |
| **assets/** | Copied originals in portable projects and measured external-tool residuals. |
| **cache/** | Reusable or disposable processing files and kept branch products. Preserve this folder if deliberately retaining a computed branch. |
| **reports/** | Last successful export receipt with references, source IDs and diagnostics. Private exports record a reduced receipt in **last-private-export.json**. |

A linked project stores absolute source paths. A portable project stores paths inside **assets/**. Relative sources cannot escape that directory. Frames record an ID, path, source fingerprint, role, inclusion, overrides, group, focus position ID, tracking state, transfer preference, weight, and transient protection. Sky and terrain references use stable frame IDs. **Relink source** uses SHA-256. **nightscape-cli verify** rehashes all sources.

Print proof settings are saved in local desktop preferences. A photographic TIFF export with a custom RGB profile records the ICC description, SHA-256 and rendering intent in the processing receipt. Rendered exports also record any output sharpening applied after resizing.

Image exports omit original EXIF/GPS tags. Private exports also omit FITS WCS and save a minimal receipt with dimensions, coverage and clipping counts, and applicable output ICC hash, rendering intent and sharpening. Choose an appropriate filename for single-image exports. A custom ICC file is embedded as supplied and can contain its own metadata. Processing diagnostics visible in the desktop and CLI error messages may contain original paths.

## Batch setup and receipts

A version 1 batch setup JSON records the ordered `projects`, `output_directory`, `product`, `format`, scoped `presets`, and export settings. The desktop writes paths relative to the setup file. `nightscape-cli batch --setup FILE` can reuse that setup, including from another working directory. Use `--output-directory` to select a different destination for a run.

By default, the queue reads each project's saved recipe. Set `recover_autosave` in the setup, **Use a newer valid autosave** in the desktop, or `--recover-autosave` in the CLI to match the normal recovery rules. Scoped presets apply in order to the in-memory recipe. Existing references, calibration assets, masks and geometry keep their project bindings. A preset that would change a locked scope fails that project.

Exports and their `IMAGE.nightscape.json` receipts are published in the batch output directory. A uniquely named `nightscape-batch-…json` report records each project's status, output path, and any errors or receipt warnings. Saved project recipes and journals remain intact. A repeated queue skips existing image or receipt paths. A cancelled queue keeps completed exports.

Batch setups can store `private: true`. Private output names follow queue order, beginning at **nightscape-001**. The private batch report stores relative output names and statuses in place of project paths and detailed diagnostics. Batch setup files contain paths so that they can reopen the input projects. For `mosaic --private`, the final image and printed receipt use private output rules. The Hugin work directory stores the full working project and reports.

Pixel centers are zero-based with x increasing right and y increasing down. Mask strokes record a decoded coordinate-space tag, source frame ID, points, radius and label. Geometry inverse-maps output pixel centers to the source. Edit masks use their saved reference coordinates. Celestial and terrestrial products remain distinctly tagged. Crop and rotation append transform history and remove a WCS that no longer describes the result.

Source-anchored trail strokes use `trail-keep`, `trail-reject`, and `trail-erase` labels. Erasing trail corrections leaves the sky boundary and foreground paint intact. Processing receipts record marked sky pixels by source and report which sky frames the selected timing strategy excluded.

The optional recipe field `matte_edges` enables RGB edge-opacity estimation for unshifted scene-linear selections with positive feather. The default is false. Export receipts include the source selection method and the number of pixels assigned measured edge opacity.

Undo and redo operate within a desktop session. Snapshots persist. A kept branch stores a dependency fingerprint. Changes to its dependencies cause a stale warning. Releasing the branch and stacking recomputes it. Changes to the branch reference require an explicit decision before reuse.

Recipes can store an `edit_order` for each scope and a `horizon_match` strength. An omitted order uses the standard edit order. An omitted strength uses zero. The stack receipt records the measured horizon fit when a usable terrain correspondence exists.

The Stars scope stores `star_reduction` and `reduction_threshold` in its adjustments. Optional `star_overrides` map a sky-reference frame ID to pixel-center positions and an inclusion flag. These marks apply to the matching sky reference and are kept with the project and snapshots. Render receipts record the measured candidate and reduced-star counts.

Narrowband Ha sources use `metadata.filter` for their single-band identity and may have `metadata.filter_bandwidth_nm`. Use a common identity for a matched set. The Sky adjustments `ha_amount`, `ha_continuum`, `ha_luminance` and `ha_headroom` store the mix, continuum multiplier, neutral contribution and highlight compression. The stack report records relative exposure gains, registration, stellar aperture statistics, fitted widths, background offset and signed residual quantiles. The signed diagnostic is available at zero mix strength when the qualifying narrowband inputs are enabled.

Broadband continuum clicks are stored in `recipe.red_samples`, keyed by sky reference source ID. Coordinates use the uncropped sky grid. Fewer than four accepted patches use the automatic fit. Scoped presets carry portable strengths and thresholds, while samples belong to the project. The `red-emission` CLI product exports the Red nebula mask. The `red_nebula` export receipt records the continuum model, coefficients, noise threshold and automatic strength guard when applied.

A reusable lens profile is a version 1 JSON object. The project embeds the object in `recipe.lens_profile`. It includes the lens projection, `k1`, `k2`, the long-edge-normalized `focal_ratio`, the sensor `aspect`, and any known camera, lens and physical focal length. Its measurement records the SHA-256 of the match CSV and held-out residuals. Unknown capture metadata is flagged in the processing report. A conflicting known identity or incompatible framing requires a matching profile. The embedded values participate in sky cache and pin signatures. An empty profile uses the manual lens controls.

Each frame can store a `session` name. A blank name permits grouping by the recorded local capture night. The processing report records whether each session was assigned, inferred, or unknown. `ground_session_only` defaults to true and limits known comparable foreground sessions to that of the ground reference. `allow_mixed_sky_response` defaults to false. `normalize_sky` enables measured sky gain for compatible pairs with enough matching stellar apertures. Reports include response uncertainties, terrain exclusions, individual measured flux ratios, and the actual gains applied. Panorama workspaces also record frame settings used during preparation.

Recipes and journals are written to a temporary sibling, synced, and atomically renamed. Schema 1 has a read-time upgrade. Newer schemas are rejected and preserved. Project files reference validated data assets. Executable names and arguments are controlled by application adapters.

## Photometry catalog

Use a local catalog CSV with **ra_deg,dec_deg,red,green,blue** and optional **pmra_masyr,pmdec_masyr,epoch**. Fluxes must be positive predictions in the same declared sensor, filter and working RGB response. The adjacent JSON manifest supplies **name**, **response**, **license**, **provenance**, and exact file **sha256**. Provide a capture epoch for catalogs with proper motion if the capture time is unavailable. Photometric magnitudes in unrelated passbands require a documented camera-response transformation before use.

## Panorama workspace

The panorama work directory holds independent sky and foreground input, review and optimized PTOs. **panorama-inputs.json** records the ordered panel names, field of view, attached WCS header cards, source fingerprints, recipe and strokes. Resume a reviewed workspace with the same inputs. **panorama-report.json** records registration and seam statistics, and **panorama-seam-review.png** previews gaps and overlap disagreement. Use repeated `--panel-wcs 'Panel name=/path/to/file.wcs'` to attach FITS WCS files in the CLI.

Set `--reference-time '2026-08-12T04:25:00Z'` to render the sky for a different time. The capture timestamp and target timestamp must carry UTC offsets, and the reference panel needs a calibrated WCS. The report records both times, the change in seconds, and the agreement between WCS and lens. Changing this render option on resume reuses the original optimized PTOs and writes a freshly reconciled **sky.pto**.

Set `--level` to estimate leveling from the terrestrial solution. Use `--crop LEFT TOP RIGHT BOTTOM` with values from 0 to 1 to trim the final projected image. The review PNG and PTOs use the full canvas. When a crop is applied, the receipt includes its exact half-open pixel bounds and the uncovered-pixel counts for the canvas and export.

Sky balance records each panel's RGB gains and additive RGB plane in `gradient_planes`. A plane has three RGB rows in the order offset, horizontal slope, vertical slope. Canvas coordinates run from −1 to +1 on both axes, with y increasing downwards. Validated overlap fits record the median held-out RGB disagreement before and after fitting. Use `--no-sky-gradients` for gain-only matching. This is a render setting and can change when resuming the same geometry.
