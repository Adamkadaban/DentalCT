// The bundled X-ray models: one for bitewings and periapicals, one for panoramics. Settings and scores
// come from tools/xray/evaluate.py; see ../models/NOTICE.md.
export const MODEL = {
  small: { url: "./small.onnx", sha256: "357483eb0c25dba0c903bf324be0d5c41603d3946080854a3460c451909cb2e1", bytes: 44401469, tile: 640 },
  panoramic: { url: "./panoramic.onnx", sha256: "dcdf876a107a4ba52a519a5802047484853878d0663042827799d8aacbdfdd46", bytes: 44401469, tile: 512 },
  mean: 0.45, std: 0.25,
  maps: ["caries", "tooth", "filling", "crown", "root_filling", "implant", "lesion"], // in output order
  low: 0.06, // marks weaker than this are noise
  // range: the sensitivity slider at its strictest, middle (the tested setting) and loosest. show: a fixed
  // one. edge: where the outline runs, as a share of the peak. size: the smallest outline worth showing, in pixels at the model's scale. panoramic: the same, where
  // panoramics need other settings. From SETTINGS in evaluate.py.
  kinds: {
    caries: { one: "Possible cavity", many: "Possible cavities", color: "#ff9d45", edge: 0.5, range: [0.8, 0.35, 0.1], size: 50, panoramic: { range: [0.8, 0.5, 0.2] } },
    lesion: { one: "Dark area at a root tip", many: "Dark areas at root tips", color: "#ff6f91", edge: 0.5, range: [0.9, 0.8, 0.5], size: 200, panoramic: { range: [0.7, 0.4, 0.2] } },
    filling: { one: "Filling", many: "Fillings", color: "#6fb5ff", edge: 0.7, show: 0.6, size: 200 },
    crown: { one: "Crown or bridge", many: "Crowns and bridges", color: "#b9a0ff", edge: 0.7, show: 0.6, size: 200 },
    root_filling: { one: "Root canal filling", many: "Root canal fillings", color: "#7fd9a4", edge: 0.7, show: 0.7, size: 200 },
    implant: { one: "Implant", many: "Implants", color: "#5fd0d8", edge: 0.7, show: 0.5, size: 200 },
  },
  // On held-out bitewings, a median of 8, 7, 2 and 1 of 8 dentists had marked spots with these scores.
  // It is the model's score, not the chance or the depth of a cavity.
  strength: (peak) => peak >= 0.7 ? "Strong" : peak >= 0.55 ? "Medium" : peak >= 0.35 ? "Weak" : "Very weak",
  quality: [
    "Tested on X-rays the model never saw in training, against dentists’ labels.",
    "Bitewings, from another clinic: found 37 of 56 cavities between teeth that reached the dentin, and 22 of 96 that were only in the enamel. Wrongly marked 6 of 217 healthy surfaces. Fillings and crowns weren’t tested here.",
    "Periapicals: found 37 of 55 cavities, and about a third of those marks were right. Found 385 of 394 root canal fillings, and 216 of 228 fillings and crowns.",
    "Dark areas at root tips, on periapicals: at one clinic it marked 208 of 246 films with a lesion and 5 of 239 healthy ones. At another it found 65 of 98 lesions, and about four in five of those marks were right.",
    "Panoramics, from other clinics: found 82% of fillings, 91% of crowns, 87% of root canal fillings, 15 of 16 implants, 63% of cavities and 48% of dark areas at root tips. About half of the cavity and root tip marks were right.",
  ],
};
