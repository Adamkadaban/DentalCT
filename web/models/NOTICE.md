# Models and data

The code in this repository is MIT licensed. The models are not all the same.

## CT models

`teeth.onnx` and `pulp.onnx` are ONNX conversions of published nnU-Net checkpoints, made with `tools/export_onnx.py`.
Weights are stored as 16-bit floats; nothing else was changed.

- **`teeth.onnx`**: TotalSegmentator, `teeth` task (`Dataset113_ToothFairy3`, release `v2.5.0-weights`, fold 0).
  Apache-2.0. Its authors trained it on ToothFairy3, which is itself CC BY-NC-SA.
  Cite Bolelli et al., *Segmenting Maxillofacial Structures in CBCT Volumes*, CVPR 2025.
  https://github.com/wasserth/TotalSegmentator
- **`pulp.onnx`**: TAPSeg v0.1.0, pulp model. Apache-2.0.
  Cite Zhang et al., *J Dent* 2026, doi:10.1016/j.jdent.2026.106643.
  https://github.com/simzhangbest/TAPSeg

## X-ray models

**`../xray/small.onnx`** (bitewings and periapicals) and **`../xray/panoramic.onnx`** were trained for this project with
`tools/xray/`. They are licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): share and adapt them with credit, but not commercially.
They learned from:

- *Dental caries in bitewing radiographs*, Tichý et al., doi:10.17632/4fbdxs7s7w. CC BY-NC 3.0. Cavities.
- *Intraoral Radiographic Database for Periapical Lesions, Restorations, and Tooth Decay Detection*, Torres Mendez et
  al., doi:10.17632/znby8r7bvc. CC BY 4.0. Cavities, restorations and root tips.
- *RCT-PEARL*, Rasnayake et al., doi:10.5281/zenodo.24033967. CC BY 4.0. Root canal fillings.
- *Lesion_Dataset: Periapical Radiographs for Lesion Classification*, Can, doi:10.5281/zenodo.18824283. CC BY 4.0. Healthy
  root tips and lesions. Only used for `small.onnx`.
- *Dataset for Automating Dental Condition Detection on Panoramic Radiographs*, Mureșanu, Hedeșiu and Iacob,
  doi:10.5281/zenodo.15487430. CC BY 4.0. Everything, on panoramics.
- *Panoramic radiographs with periapical lesions*, Do, doi:10.17632/kx52tk2ddj. CC BY 4.0. Root tips, on panoramics.
- *PanoraDent*, Kohinoor et al., doi:10.17632/2w8ppb94s4. CC BY 4.0. Cavities and root tips, on panoramics. Only used for `small.onnx`.
- *DenPAR: Annotated Intra-Oral Periapical Radiographs*, Rasnayaka et al., doi:10.5281/zenodo.16645076. CC BY 4.0.
  Tooth outlines.

They start from EfficientNetV2-S ImageNet weights in [timm](https://github.com/huggingface/pytorch-image-models)
(Apache-2.0) and use [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT).

Cavity marks on bitewings were tested, never trained, on *ACTA-Bw25-RefStd*, González Valenzuela et al., doi:10.48338/VU01-UHGI3K. CC BY 4.0.
The example bitewing comes from that set, and the example panoramic from the test part of Mureșanu et al. above. Outlines
were added.

## Pictures

The example CT on the front page and in the README is case 600 of *MMDental*, Wang et al.,
doi:10.6084/m9.figshare.28505276. CC BY 4.0. It was cropped and rendered in DentalCT.

## File readers

DICOM, zip and image decoding use dicomParser, JSZip, jpeg-lossless-decoder-js, CharLS, OpenJPEG and libjpeg-turbo. Their
licenses are in `../vendor/LICENSES.txt` and `../vendor/codecs/LICENSE`.

## No warranty

The outputs are automatic predictions, not a diagnosis.
