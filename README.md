# Nightscape

Nightscape is a native Linux workstation for landscape astrophotography. It registers moving stars and terrain separately, combines the results through an editable sky mask, and exports color-managed images. The desktop and headless CLI share the same processing engine.

[Implementation status](IMPLEMENTATION_STATUS.md) · [Project format](docs/project-format.md) · [Algorithms](docs/algorithms.md) · [Verification](docs/verification.md)

![Nightscape’s native Qt editor after stacking a synthetic nightscape sequence](screenshots/editor.png)

## Start the desktop

On Debian or Ubuntu with the runtime dependencies from the [build guide](docs/build.md), run:

    make desktop

Use **File → Open project** to open **fixtures/sample/Nightscape Example.nightscape**. To work with your photos, choose **Import** or drop a folder onto the canvas.

1. Check frame roles and the sky and foreground reference markers in **Frames**.
2. Open **Stack** and inspect the blue sky overlay. Paint corrections if the skyline estimate crosses the terrain. Use **Blend alpha** to inspect the feathered boundary. **Measure edge opacity** estimates fractional coverage on unshifted scene-linear edges when feathering is enabled. Select **Stack frames**.
3. In **Edit**, use the Global, Sky, Foreground, and Stars scopes. Open the product selector to inspect coverage, rejection, and the blend mask.
4. Save a project and export. Use **16-bit TIFF · sRGB ICC** for the edited appearance or a floating format for eligible linear data.

For a replacement foreground, use **Foreground → Match horizon color** when Nightscape can measure the same terrain in the sky reference. Use **Reorder edit operations** in **Levels, curves and detail** to change the processing order in the selected scope.

In **Stars**, use **Size reduction** for measured, isolated star profiles. **Include** lets selected stars bypass the flux threshold, and **Exclude** omits their signal from reduction and glow. A click records a sky-reference mark that stays in place through crop and rotation. Use **Reset** to restore automatic selection for one star. [Star review in the desktop](screenshots/stellar-review.png)

## Review trails and moving sky

Stack the sky, then select a source and choose **Trail review** in Stack setup. The amber overlay highlights bright differences from a registered stack of uncalibrated sources. Use **Keep transient** to retain one capture in the painted area, **Reject trail** to exclude that capture's painted samples, and **Erase trail marks** to restore normal stacking. Stack again to apply the marks. [Trail review](screenshots/trail-review.png)

For moving aurora or cloud detail, use **Sky window (min)** to limit sky captures around the reference time, or **Sky reference only** to use one observation. The foreground retains its own integration settings.

## Stack multiple observing sessions

Set **Capture session** in **Frame metadata**. A blank field uses the night inferred from the recorded local clock. Session names are separate from calibration groups and panorama panels. In **Stack → Registration and resources**, keep **Use reference ground session** enabled to combine the sky across nights while using terrain from the foreground reference's session.

Review known camera, filter and input-domain differences before enabling **Allow mixed sky response**. **Stellar normalization** measures local-background-subtracted flux from matching stars. The frame assessment reports sky background, matched stellar flux, and exposure-adjusted throughput when the capture settings support it. [Multi-session stack](screenshots/capture-sessions.png)

The CLI can list source IDs and set session assignments in a saved project.

    nightscape-cli sessions "Nightscape project.nightscape"
    nightscape-cli sessions "Nightscape project.nightscape" --assign SOURCE_ID="Ridge night two" +        --ground-scope reference-session

## Enhance diffuse red structure in RGB

In **Sky → Astronomical finishing**, choose **Preview red nebula mask** before raising **Red nebula amount**. The mask shows measured broadband red excess after threshold, noise and star protection. Broad warm skies can trigger the automatic strength guard. Use the Sky local brush to limit the effect, or **Sample RGB continuum** to fit from at least four separate patches of clear sky. **Use automatic continuum** clears the reviewed points for the current sky reference. RGB red excess can include dust, atmospheric effects and continuum color. Measuring the H-alpha line requires narrowband data. [RGB red nebula mask](screenshots/red-nebula-review.png)

## Mix measured hydrogen-alpha

Assign a linear narrowband exposure or master the **Narrowband Ha** role. In **Frame metadata**, enter its single-band Ha filter identity and, if known, the filter bandwidth. Review the sky mask for each narrowband exposure that includes terrain. Use **Tracked** for a sky-only tracked source, then stack.

Choose **Ha signal** to inspect the signed continuum residual with the **Measured Ha amount** still at zero. Warm tones mark positive residuals and blue marks negative ones. In **Sky → Astronomical finishing**, adjust the continuum multiplier if needed, then set the mix amount, luminance contribution and highlight compression. The Sky local brush and eraser can confine the blend. [Measured Ha preview](screenshots/ha-review.png)

## Proof and export for print

Open **View → Print proof settings**, choose your printer and paper ICC profile, and set the rendering intent. You can simulate the paper and ink or mark out-of-gamut colors in magenta. Use **Print soft proof** in the View menu to return to the normal preview. The proof uses the selected monitor ICC or sRGB.

For a print service that specifies an RGB profile, choose **16-bit TIFF · Custom RGB ICC** in Export. **Output sharpening** applies to the final rendered size. The CLI equivalents for a 16-bit TIFF are `--output-icc /path/to/profile.icc --intent relative --output-sharpen 0.35`. [Print proof in the desktop](screenshots/print-proof.png)

For sharing, enable **Omit capture details** in image or batch export, or pass `--private` on the command line. The export omits FITS sky coordinates and records only output properties in its receipt. Private batches also use numbered filenames. Projects and panorama work directories contain source information. An explicitly selected ICC profile is embedded as supplied. [Private export in the desktop](screenshots/private-export.png)

## Assemble a panorama

Assign each exposure a **Group / panel** and stack it under the appropriate sky or foreground role. Choose **Assemble nightscape panorama**, enable the panels, choose a reference and enter the measured horizontal field of view. You can attach a FITS WCS for each decoded sky reference to help connect panels with sparse star overlap. Use a separate work directory for the PTOs, overlap diagnostics and processing report.

The sky defaults to the reference panel’s photographed orientation. To change it, attach that panel’s calibrated WCS and enter an ISO timestamp with a UTC offset in **Sky reference time**, such as `2026-08-12T04:25:00Z`. The reference sky frame needs its own capture time and UTC offset in **Frame metadata**. Use **Estimate horizon level** to straighten from terrestrial geometry and **Crop bounds** to trim the exported canvas.

Use **Open in Hugin** to adjust the saved Sky or Foreground review PTO, then select **Resume reviewed geometry** with the same source and panel settings. The seam review shows coverage gaps in red, skyline disagreement in green, and RGB differences in blue.

**Match smooth sky gradients** uses shared sky pixels to correct gradual panel differences when the overlap supports a fit. Clear it for exposure and color matching alone, or pass `--no-sky-gradients` to the CLI. This option can change when resuming reviewed geometry. [Panorama setup](screenshots/panorama-setup.png)

## Calibrate and reuse a lens

In **Stack → Registration and resources**, choose **Fit profile** with the full uncropped calibration frame selected. Supply matched stars as a CSV with `x,y,ra_deg,dec_deg` columns. Pixel positions use the decoded image with origin at the center of the upper-left pixel. Use at least 36 stars across the center and all four quadrants, including at least 12 near the outer field. Select the lens projection and an approximate horizontal field.

Use **Export profile** to save the measured calibration as a reusable JSON file. Loading a profile embeds it in the project and selects **Camera rotation**. Nightscape checks known camera, lens and focal length metadata and scales the profile to the capture dimensions. Use **Inspect assessment** in a frame's menu to see center and outer-field widths, elongation and color centroid shifts. [Lens profile controls](screenshots/lens-profile.png)

The same workflow is available offline from the CLI.

    nightscape-cli calibrate-lens "Calibration frame.tif" "Measured stars.csv" "Wide lens.json" +        --field 77 --projection Rectilinear --name "Wide lens"
    nightscape-cli apply-lens-profile "Nightscape project.nightscape" "Wide lens.json"

## Command line

    /usr/bin/python3 -m nightscape.cli diagnostics
    /usr/bin/python3 -m nightscape.cli inspect "fixtures/sample/Synthetic Bayer.dng"
    /usr/bin/python3 -m nightscape.cli render "fixtures/sample/Nightscape Example.nightscape" /tmp/nightscape.tif
    make test
    make deb

## Batch export

Open **File → Batch export** to queue saved projects, set an output folder, and optionally apply scoped finishing presets. The queue skips existing output paths and continues after an individual project fails. Each completed image gets a processing receipt, and the batch report records all outcomes.

Use **Save setup** to reuse the queue in the desktop or run it with the CLI.

    nightscape-cli batch --setup "Nightscape batch.json"

You can also queue projects directly.

    nightscape-cli batch "North ridge.nightscape" "East ridge.nightscape" \
        --output-directory "./Exports" --preset "./Finishing.json"

[Batch export in the desktop](screenshots/batch-export.png)

The package is written to **dist/nightscape_0.1.0_all.deb**. Hugin, Astrometry.net, GraXpert, and standalone RC Astro are optional local executables. Core stacking and editing work offline.
