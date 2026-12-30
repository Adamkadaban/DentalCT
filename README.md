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

Project files that only the scanner's own software can read, such as i-CAT's `.xstd`, won't open. Export DICOM instead.
Most testing was on Carestream scans; if yours looks wrong, please open an issue.

Finding teeth takes seconds on a dedicated GPU and a few minutes without one. The first time, it also downloads about
125 MB of models. **Save results** makes a small file that skips this step next time, on any computer.

## X-rays

The [X-ray page](https://3dct.hackback.zip/xray/) opens bitewings, periapicals and panoramics (DICOM, TIFF, PNG or JPEG)
and outlines:

- **Things to check:** possible cavities and dark areas at root tips.
- **Existing work:** fillings, crowns and bridges, root canal fillings, and implants.

<div align="center">
<img src="web/xray/example-panoramic.webp" width="720" alt="A panoramic X-ray with crowns, fillings, root canal fillings and an implant outlined in different colors">
</div>

How it did on X-rays it never saw in training, checked against dentists' labels:

- **Bitewings, another clinic.** Found 37 of 56 cavities between teeth that reached the dentin and 22 of 96 that were only
  in the enamel. Wrongly marked 6 of 217 healthy surfaces.
- **Periapicals.** Found 37 of 55 cavities, and about a third of those marks were right. Found 385 of 394 root canal
  fillings and 216 of 228 fillings and crowns.
- **Root tips, on periapicals.** At one clinic it marked 208 of 246 films with a lesion and 5 of 239 healthy ones. At
  another it found 65 of 98 lesions, and about four in five of those marks were right.
- **Panoramics, other clinics.** Found 82% of fillings, 91% of crowns, 87% of root canal fillings, 15 of 16 implants, 63%
  of cavities and 48% of dark areas at root tips. About half of the cavity and root tip marks were right.

## How far to trust it

This is a hobby project, not a medical device. The labels are automatic, nobody has checked them, and some will be
wrong. Ask a dentist before acting on anything you see here.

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
- `tools/export_onnx.py` converts the CT models, and `tools/render_demo.cjs` makes the pictures.
- `src/dentalct/` is a Python reader for the same scans, and [`lab/`](docs/lab.md) an older experiment.

Never commit scans. `.gitignore` covers the usual formats.

## License

Code: [MIT](LICENSE). The X-ray models are for non-commercial use only, because some of its training data is. See
[models and data](web/models/NOTICE.md).
