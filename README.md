<div align="center">

# DentalCT

See your dental CT in 3D, in your browser.

[Open it](https://3dct.hackback.zip) · [X-rays](https://3dct.hackback.zip/xray/) · [Models and data](web/models/NOTICE.md) · [Development](#development)

<img src="docs/images/viewer.png" width="820" alt="A dental CT with see-through bone, showing the teeth and nerve canals in 3D beside three slices and a tooth chart">

</div>

- **Teeth.** Finds and numbers the teeth. Click one to see it alone.
- **Pulp and nerve canal.** Shown in 3D and outlined on the slices.
- **Every view.** Slices, panoramic with cross-sections, any-angle cuts and a ruler.
- **Private.** Scans are read on your computer and never uploaded.

## Use it

Go to [3dct.hackback.zip](https://3dct.hackback.zip) and drop in a scan:

- **DICOM**, as a `.zip`, a folder or loose files. Any scanner's software can export this.
- **NIfTI, NRRD or MetaImage**, as a single file.

No scan at hand? **Try an example** opens a public one.

Project files that only the scanner's own software can read, such as i-CAT's `.xstd`, won't open. Export DICOM instead.
Most testing was on Carestream scans; if yours looks wrong, please open an issue.

Finding teeth takes seconds on a dedicated GPU and a few minutes without one. The first time, it also downloads about
125 MB of models. **Save results** makes a small file that skips this step next time, on any computer.

## X-rays

The [X-ray page](https://3dct.hackback.zip/xray/) opens bitewings, periapicals and panoramics (DICOM, TIFF, PNG or JPEG),
including crops and screenshots, and shows:

- **Things to check:** possible cavities and dark areas at root tips. On panoramics also impacted teeth and
  leftover roots.
- **Existing work:** fillings, crowns and bridges, root canal fillings, and implants.
- **Tooth numbers,** on panoramics.

<div align="center">
<img src="web/xray/example-panoramic.webp" width="720" alt="A panoramic X-ray with numbered teeth, a possible cavity, a dark area at a root tip, and crowns, fillings and root canal fillings outlined in different colors">
<img src="web/xray/example-periapical.webp" width="720" alt="A periapical X-ray with possible cavities, fillings and root canal fillings outlined in different colors">
</div>

How it did on X-rays it never saw in training, checked against dentists' labels:

- **Bitewings.** At one clinic it found 34 of 56 cavities between teeth that reached the dentin and 21 of 96 that were only
  in the enamel, and wrongly marked 4 of 217 healthy surfaces. On films from Dutch practices it found 246 of 400 cavities
  beside fillings.
- **Periapicals.** Found 34 of 55 cavities at one clinic and 233 of 274 at others. Fewer than half of those marks were
  right. Found 383 of 394 root canal fillings and 214 of 228 fillings and crowns.
- **Root tips, on periapicals.** At one clinic it marked 199 of 246 films with a lesion and 3 of 239 healthy ones.
  Elsewhere it found 87 of 144 lesions, and 6 in 7 of those marks were right.
- **Pictures of a single tooth.** Marked 114 of 120 with a cavity and 34 of 289 healthy ones.
- **Panoramics.** Found 85% of fillings, 90% of crowns, 88% of root canal fillings, 15 of 16 implants, 84% of impacted teeth
  and 79% of leftover roots. About 9 in 10 marks on crowns, 8 in 10 on fillings, root canal fillings and impacted teeth, and
  7 in 10 on leftover roots were right.
- **Cavities and root tips, on panoramics.** Found 254 of 421 cavities, but only 311 of 1,306 in a set that counts far more
  teeth as decayed. About 7 in 10 of those marks were right. Found 107 of 190 dark areas at root tips, and half of those
  marks were right.
- **Tooth numbers, on panoramics.** Right for 1,670 of 1,782 teeth.

## How far to trust it

This is a hobby project, not a medical device. The labels are automatic, nobody has checked them, and some will be
wrong. Ask a dentist before acting on anything you see here.

On ten labelled CT scans it hadn't seen, the teeth it drew overlapped the experts' labels by 89% (median Dice). The lowest
was 78%, in a mouth with a lot of metal. For X-rays, see [above](#x-rays).

## Development

The site is static, so any web server works:

```sh
cd web && python3 -m http.server 8000
```

Tests need Node and Chrome:

```sh
npm install && npm test                                  # unit tests, including every file format
node tools/test_gpu_engine.cjs                           # tooth finding on your GPU
DENTALCT_SCAN=<export.zip> node tools/test_app_ui.cjs    # the CT viewer, on a real scan
node tools/test_xray_ui.cjs                              # the X-ray page
node tools/test_formats_ui.cjs                           # file formats, in Chrome
```

- `web/` is the site. Pushing to `main` publishes it.
- `tools/xray/` trains and scores the X-ray model.
- `tools/export_onnx.py` converts the CT models, `tools/render_demo.cjs` makes the pictures, and
  `tools/make_example.py` the example scan.
- `src/dentalct/` is a Python reader for the same scans, and [`lab/`](docs/lab.md) an older experiment.

Never commit scans. `.gitignore` covers the usual formats.

## License

Code: [MIT](LICENSE). The X-ray models are for non-commercial use only, because some of their training data is. See
[models and data](web/models/NOTICE.md).
