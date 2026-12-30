"""Make tools/fixtures/formats.json: one small synthetic scan saved in many formats.

The object is lopsided in every direction, so a flipped or swapped axis can't go unnoticed. Everything
is generated, nothing comes from a patient. Needs pydicom, nibabel, pylibjpeg-openjpeg, pyjpegls.
"""

import base64
import gzip
import io
import json
import zipfile
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage, ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian, generate_uid

Z, Y, X = 14, 40, 36
SPACING = (0.4, 0.3, 0.2)  # z, y, x
OUT = Path(__file__).parent / "fixtures" / "formats.json"


def phantom():
    """Int16 HU, z up, y to the back, x to the patient's left."""
    k, j, i = np.mgrid[:Z, :Y, :X]
    v = np.where((j - 11) ** 2 / 90 + (i - 9) ** 2 / 60 < 1, 20 + k * 3, -1000).astype(np.int16)
    v[9:13, 4:9, 12:17] = 1500  # upper, front, left
    v[2:5, 15:19, 4:7] = 2500  # lower, back, right
    return v


def base(count, position, rows, cols, syntax=ExplicitVRLittleEndian, storage=CTImageStorage):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, meta.TransferSyntaxUID = storage, generate_uid(), syntax
    d = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128, is_implicit_VR=syntax == ImplicitVRLittleEndian, is_little_endian=syntax != ExplicitVRBigEndian)
    d.SOPClassUID, d.SOPInstanceUID, d.Modality, d.SeriesInstanceUID = storage, meta.MediaStorageSOPInstanceUID, "CT", "1.2.3.4"
    d.Rows, d.Columns, d.SamplesPerPixel, d.PhotometricInterpretation = rows, cols, 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
    d.RescaleSlope, d.RescaleIntercept, d.InstanceNumber, d.ManufacturerModelName = "1", "0", count, "Phantom"
    d.PixelSpacing, d.SliceThickness, d.ImageOrientationPatient = [SPACING[1], SPACING[2]], SPACING[0], [1, 0, 0, 0, 1, 0]
    d.ImagePositionPatient = position
    return d


def save(d):
    out = io.BytesIO()
    d.save_as(out, enforce_file_format=True)
    return out.getvalue()


def stack(v, change=None, order=None, **options):
    files = []
    for n, k in enumerate(order if order is not None else range(Z)):
        d = base(n + 1, [5.0, 6.0, 7.0 + k * SPACING[0]], Y, X, **options)
        d.PixelData = v[k].astype("<i2").tobytes()
        if change:
            change(d, v[k], k)
        files.append(save(d))
    return files


def compressed(encode, syntax, signed=False):
    def change(d, plane, k):
        d.file_meta.TransferSyntaxUID = syntax
        if not signed:
            d.PixelRepresentation, d.BitsStored, d.HighBit, d.RescaleIntercept = 0, 12, 11, "-1000"
            plane = (plane + 1000).astype(np.uint16)
        d.PixelData = encapsulate([encode(plane)])
        d["PixelData"].is_undefined_length = True

    return change


def rle(plane):
    from pydicom.pixels.encoders.native import _encode_frame

    class Runner:
        bits_allocated, bits_stored, samples_per_pixel, rows, columns = 16, 16, 1, Y, X

        def get_option(self, name, default=None):
            return {"byteorder": "<"}.get(name, getattr(self, name, default))

    return bytes(_encode_frame(plane.astype("<u2").tobytes(), Runner()))


def main():
    v, cases = phantom(), {}
    names = lambda files, pattern="IM{:04d}.dcm": {pattern.format(i + 1): f for i, f in enumerate(files)}  # noqa: E731
    cases["explicit"] = names(stack(v))
    cases["no extension, nested, shuffled"] = {"CD/DICOM/S1/" + str(1000 + i * 7 % 97): f for i, f in enumerate(stack(v, order=[(k * 5) % Z for k in range(Z)]))}
    cases["implicit"] = names(stack(v, syntax=ImplicitVRLittleEndian))

    def big(d, plane, k):
        d.PixelData = plane.astype(">i2").tobytes()

    cases["big endian"] = names(stack(v, big, syntax=ExplicitVRBigEndian))
    cases["head first"] = names(stack(v, order=range(Z - 1, -1, -1)))

    def twelve(d, plane, k):
        d.BitsStored, d.HighBit, d.PixelRepresentation, d.RescaleIntercept, d.RescaleSlope = 12, 15, 0, "-1000", "2"
        d.PixelData = (((plane + 1000) // 2).astype(np.uint16) << 4).astype("<u2").tobytes()

    cases["12 bits in the high bits, slope 2"] = names(stack(v // 2 * 2, twelve))

    from pydicom.uid import DeflatedExplicitVRLittleEndian

    cases["deflated"] = names(stack(v, syntax=DeflatedExplicitVRLittleEndian))
    from openjpeg.utils import encode_array
    from jpeg_ls import encode_array as encode_ls

    cases["JPEG 2000"] = names(stack(v, compressed(lambda p: bytes(encode_array(p, bits_stored=12, photometric_interpretation=2)), "1.2.840.10008.1.2.4.90")))
    cases["JPEG-LS"] = names(stack(v, compressed(lambda p: bytes(encode_ls(p)), "1.2.840.10008.1.2.4.80")))
    cases["RLE"] = names(stack(v, compressed(rle, "1.2.840.10008.1.2.5", signed=True)))

    # Stored front to back, as some viewers re-slice them: rows run down, columns to the left.
    files = []
    for n, j in enumerate(range(Y)):
        d = base(n + 1, [0.0, j * SPACING[1], (Z - 1) * SPACING[0]], Z, X)
        d.ImageOrientationPatient, d.PixelSpacing, d.SliceThickness = [1, 0, 0, 0, 0, -1], [SPACING[0], SPACING[2]], SPACING[1]
        d.PixelData = v[::-1, j, :].astype("<i2").tobytes()
        files.append(save(d))
    cases["coronal slices"] = names(files)

    # One file for the whole scan: plain multi-frame, then the newer Enhanced CT.
    d = base(1, [0.0, 0.0, 0.0], Y, X)
    d.NumberOfFrames, d.PixelData = Z, v.astype("<i2").tobytes()
    cases["multi-frame"] = {"scan.dcm": save(d)}
    d = base(1, [0.0, 0.0, 0.0], Y, X, storage=EnhancedCTImageStorage)
    for tag in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "SliceThickness", "RescaleSlope", "RescaleIntercept"):
        delattr(d, tag)
    shared, measure, plane, change = Dataset(), Dataset(), Dataset(), Dataset()
    measure.PixelSpacing, measure.SliceThickness = [SPACING[1], SPACING[2]], SPACING[0]
    plane.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    change.RescaleSlope, change.RescaleIntercept, change.RescaleType = "1", "-1000", "HU"
    shared.PixelMeasuresSequence, shared.PlaneOrientationSequence, shared.PixelValueTransformationSequence = Sequence([measure]), Sequence([plane]), Sequence([change])
    d.SharedFunctionalGroupsSequence, frames = Sequence([shared]), []
    for k in range(Z - 1, -1, -1):  # stored top down
        f, p = Dataset(), Dataset()
        p.ImagePositionPatient = [0.0, 0.0, k * SPACING[0]]
        f.PlanePositionSequence = Sequence([p])
        frames.append(f)
    d.PerFrameFunctionalGroupsSequence, d.NumberOfFrames, d.PixelRepresentation = Sequence(frames), Z, 0
    d.PixelData = (v[::-1] + 1000).astype("<u2").tobytes()
    cases["Enhanced CT"] = {"scan.dcm": save(d)}

    # A second, shorter series and unrelated files must not confuse it.
    extra = []
    for n in range(3):
        e = base(n + 1, [0.0, 0.0, float(n)], Y, X)
        e.SeriesInstanceUID, e.PixelData = "9.9.9", np.zeros((Y, X), "<i2").tobytes()
        extra.append(save(e))
    cases["scout and viewer files alongside"] = {**{"scout/" + str(i): f for i, f in enumerate(extra)}, **{"ct/" + str(i): f for i, f in enumerate(stack(v))}, "autorun.inf": b"[autorun]", "Viewer.exe": b"MZ" + b"\0" * 400}

    ras = np.diag([-SPACING[2], -SPACING[1], SPACING[0], 1.0])
    cases["NIfTI"] = {"scan.nii.gz": gzip.compress(nib.Nifti1Image(v.transpose(2, 1, 0), ras).to_bytes(), mtime=0)}
    lps = np.diag([SPACING[2], SPACING[1], SPACING[0], 1.0])
    cases["NIfTI, stored the other way"] = {"scan.nii": nib.Nifti1Image(v[:, ::-1, ::-1].transpose(2, 1, 0).astype(np.float32), lps).to_bytes()}
    head = "NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\nsizes: %d %d %d\nspace directions: (%g,0,0) (0,%g,0) (0,0,%g)\nendian: little\nencoding: gzip\n\n" % (X, Y, Z, SPACING[2], SPACING[1], SPACING[0])
    cases["NRRD"] = {"scan.nrrd": head.encode() + gzip.compress(v.astype("<i2").tobytes(), mtime=0)}
    mha = "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\nCompressedData = False\nTransformMatrix = 1 0 0 0 1 0 0 0 1\nElementSpacing = %g %g %g\nDimSize = %d %d %d\nElementType = MET_SHORT\nElementDataFile = LOCAL\n" % (SPACING[2], SPACING[1], SPACING[0], X, Y, Z)
    cases["MetaImage"] = {"scan.mha": mha.encode() + v.astype("<i2").tobytes()}

    # Each case is a zip; compressed scans share most of their bytes.
    packed = {}
    for name, files in cases.items():
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in files.items():
                z.writestr(zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0)), b, zipfile.ZIP_DEFLATED)
        packed[name] = base64.b64encode(out.getvalue()).decode()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"shape": [Z, Y, X], "spacing": SPACING, "volume": base64.b64encode(zlib.compress(v.astype("<i2").tobytes())).decode(), "cases": packed}, indent=0))
    print(len(packed), "cases,", OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
