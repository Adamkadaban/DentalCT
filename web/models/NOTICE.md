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

The teeth were tested, not trained, on ten scans of *STS-Tooth*, Wang et al., doi:10.5281/zenodo.10597292. CC BY 4.0.

## X-ray models

**`../xray/small.onnx`** (bitewings and periapicals) and **`../xray/panoramic.onnx`** were trained for this project with
`tools/xray/`. Each X-ray is read by one of them, which also tells how large the teeth are and, on panoramics, which tooth
is which. They are licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): share and adapt them with credit, but not commercially.
They learned from:

- *Dental caries in bitewing radiographs*, Tichý et al., doi:10.17632/4fbdxs7s7w. CC BY-NC 3.0. Cavities.
- *Intraoral Radiographic Database for Periapical Lesions, Restorations, and Tooth Decay Detection*, Torres Mendez et
  al., doi:10.17632/znby8r7bvc. CC BY 4.0. Cavities, restorations and root tips.
- *RCT-PEARL*, Rasnayake et al., doi:10.5281/zenodo.24033967. CC BY 4.0. Root canal fillings.
- *Lesion_Dataset: Periapical Radiographs for Lesion Classification*, Can, doi:10.5281/zenodo.18824283. CC BY 4.0. Healthy
  root tips and lesions.
- *Dataset for Automating Dental Condition Detection on Panoramic Radiographs*, Mureșanu, Hedeșiu and Iacob,
  doi:10.5281/zenodo.15487430. CC BY 4.0. Everything, on panoramics.
- *Panoramic radiographs with periapical lesions*, Do, doi:10.17632/kx52tk2ddj. CC BY 4.0. Root tips, on panoramics.
- *PanoraDent*, Kohinoor et al., doi:10.17632/2w8ppb94s4. CC BY 4.0. Cavities, root tips, impacted teeth and leftover
  roots, on panoramics.
- *Multi-clinic dental panoramic radiograph dataset with expert labels for six conditions*, Feroz et al.,
  doi:10.17632/24wytrvtcz.1. CC0. Cavities, crowns, root canal fillings and leftover roots, on panoramics. In
  `small.onnx` only for the size of teeth.
- The labels of *OralHybridNet*, Khurshid et al., doi:10.17632/t6v3thrkrc.2, CC BY 4.0, for fillings, crowns, bridges, root
  canal fillings and implants on the panoramics of four older sets. In `small.onnx` only for the size of teeth. The sets are:
  - *Panoramic radiography database*, López et al., doi:10.5281/zenodo.4457648. CC BY 4.0.
  - *Panoramic Dental X-rays With Segmented Mandibles*, Abdi, doi:10.17632/hxt48yk462.2. CC BY-NC 3.0.
  - *Panoramic Dental Xray Dataset*, Brahmi et al., doi:10.17632/73n3kz2k4k.3. CC BY 4.0.
  - *DC1000*, Wang et al., doi:10.1016/j.neucom.2023.03.069, https://github.com/Zzz512/MLUA. Used with the author's
    permission.
- *Annotated Dental Panoramic Radiograph Dataset*, Erdemir Aytekin et al., doi:10.6084/m9.figshare.32846093. CC BY 4.0.
  Fillings, crowns, root canal fillings, implants and impacted teeth, on panoramics.
- *MD-OPG*, Zanjan University of Medical Sciences and Institute for Advanced Studies in Basic Sciences,
  doi:10.5281/zenodo.17786082. CC BY 4.0. Cavities, on children's panoramics.
- *STS-Tooth*, Wang et al., doi:10.5281/zenodo.10597292. CC BY 4.0. Tooth outlines, on panoramics.
- *Teeth Segmentation Dataset*, Humans in the Loop, https://humansintheloop.org/resources/datasets/teeth-segmentation-dataset/.
  CC0. The outline and number of every tooth on the panoramics of López et al. above. For the tooth numbers.
- Panoramics without any marks, which an earlier model marked: *BRAR-anchored multimodal dataset*, Xia et al.,
  doi:10.6084/m9.figshare.30155974, *dental_clinical_dataset*, Zhang et al., doi:10.6084/m9.figshare.32219928, and
  *Molar48-OPG*, Abduljabber and Shakir, doi:10.5281/zenodo.25117425. All CC BY 4.0.
- *DentIRO: Single-Tooth Intraoral Radiograph Dataset*, Shoib et al., doi:10.6084/m9.figshare.32086377. CC BY 4.0. Pictures
  of single teeth, collected at Dhaka Dental Care, Dhaka, and Ma Dental Care, Cumilla, Bangladesh. Only used for the size
  of teeth.
- *DenPAR: Annotated Intra-Oral Periapical Radiographs*, Rasnayaka et al., doi:10.5281/zenodo.16645076. CC BY 4.0.
  Tooth outlines.

They start from EfficientNetV2 ImageNet weights in [timm](https://github.com/huggingface/pytorch-image-models)
(Apache-2.0) and use [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (MIT).

These sets were only used for testing, never for training:

- *ACTA-Bw25-RefStd*, González Valenzuela et al., doi:10.48338/VU01-UHGI3K. CC BY 4.0. Cavities on bitewings.
- *Detection of caries and confounders on bitewings using deep learning*, Chaves et al., doi:10.17605/OSF.IO/27E4Q. Cavities on
  bitewings.
- *A Multimodal Dental Dataset for Predictive and Assistive Dentistry AI Models*, Tahra et al.,
  https://www.kaggle.com/datasets/suhrathtahra/dental-dataset. CC BY 4.0. Cavities and root tips on periapicals.

- *DENTEX*, Hamamci et al., https://huggingface.co/datasets/ibrahimhamamci/DENTEX. CC BY-NC-SA 4.0. Tooth numbers, impacted
  teeth, cavities and root tips on panoramics.

The example bitewing comes from *ACTA-Bw25-RefStd*, the periapical from *DenPAR*, and the panoramic from the test part of
Mureșanu et al. above. Outlines were added.

## Example scan

The example CT, which is also in the pictures on the front page and in the README, is case 382 of *MMDental*, Wang et al.,
doi:10.6084/m9.figshare.28505276. CC BY 4.0. It was cropped to the jaws and stored more coarsely with
`tools/make_example.py`, and DentalCT labelled its teeth.

## File readers

DICOM, zip and image decoding use dicomParser, JSZip, jpeg-lossless-decoder-js, CharLS, OpenJPEG and libjpeg-turbo. Their
licenses are in `../vendor/LICENSES.txt` and `../vendor/codecs/LICENSE`.

## No warranty

The outputs are automatic predictions, not a diagnosis.
