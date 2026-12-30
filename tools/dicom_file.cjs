// Builds small uncompressed DICOM files for the tests.
const short = (v) => { const b = Buffer.alloc(2); b.writeUInt16LE(v & 65535); return b; };
const element = (group, number, vr, value) => {
  const data = Buffer.isBuffer(value) ? value : Buffer.from(value.length % 2 ? `${value}${vr === "UI" ? "\0" : " "}` : value), long = vr === "OW", head = Buffer.alloc(long ? 12 : 8);
  head.writeUInt16LE(group, 0); head.writeUInt16LE(number, 2); head.write(vr, 4); if (long) head.writeUInt32LE(data.length, 8); else head.writeUInt16LE(data.length, 6);
  return Buffer.concat([head, data]);
};
// position, axes, spacing: LPS numbers. gray: stored values. number, location: slice order.
exports.dicom = ({ width, height, gray, modality = "CT", series = "1.2.3", stored = 16, signed = false, inverted = false, slope = 1, intercept = 0, position, axes, spacing, thickness, number, location }) => {
  const pixels = Buffer.alloc(gray.length * 2); gray.forEach((v, p) => pixels.writeUInt16LE(v & (2 ** stored - 1), p * 2));
  const meta = element(2, 0x10, "UI", "1.2.840.10008.1.2.1"), size = Buffer.alloc(4), text = (group, n, vr, v) => v === undefined ? [] : [element(group, n, vr, [v].flat().join("\\"))]; size.writeUInt32LE(meta.length);
  return Buffer.concat([Buffer.alloc(128), Buffer.from("DICM"), element(2, 0, "UL", size), meta, ...text(8, 0x60, "CS", modality), ...text(0x18, 0x50, "DS", thickness), ...text(0x20, 0xe, "UI", series), ...text(0x20, 0x13, "IS", number), ...text(0x20, 0x32, "DS", position), ...text(0x20, 0x37, "DS", axes), ...text(0x20, 0x1041, "DS", location),
    element(0x28, 2, "US", short(1)), element(0x28, 4, "CS", inverted ? "MONOCHROME1" : "MONOCHROME2"), element(0x28, 0x10, "US", short(height)), element(0x28, 0x11, "US", short(width)), ...text(0x28, 0x30, "DS", spacing), element(0x28, 0x100, "US", short(16)), element(0x28, 0x101, "US", short(stored)), element(0x28, 0x102, "US", short(stored - 1)), element(0x28, 0x103, "US", short(+signed)),
    ...text(0x28, 0x1052, "DS", intercept), ...text(0x28, 0x1053, "DS", slope), element(0x7fe0, 0x10, "OW", pixels)]);
};
