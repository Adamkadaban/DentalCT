// The bundled X-ray models: one for bitewings and periapicals, one for panoramics. Settings and scores
// come from tools/xray/evaluate.py; see ../models/NOTICE.md.
export const MODEL = {
  small: { url: "./small.onnx", sha256: "357483eb0c25dba0c903bf324be0d5c41603d3946080854a3460c451909cb2e1", bytes: 44401469, tile: 640, channels: 7 },
  panoramic: { url: "./panoramic.onnx", sha256: "05de902fc3342d38f2b1a724a5502f774a4ddb28328bf736ec82d4aefe642a97", bytes: 44387502, tile: 512, channels: 9 },
  numbers: { url: "./numbers.onnx", sha256: "f48b25e027d0e3057acf3294c38f7f1f6cdb9f958d1d90c675bceb9dd19364fc", bytes: 14088674 }, // which tooth is which, on panoramics
  mean: 0.45, std: 0.25,
  // In output order. A model with fewer channels has the first ones.
  maps: ["caries", "tooth", "filling", "crown", "root_filling", "implant", "lesion", "impacted", "stump"],
  low: 0.06, // marks weaker than this are noise
  // range: the sensitivity slider at its strictest, middle (the tested setting) and loosest. show: a fixed
  // one. check: something for a dentist to look at, like everything with a range. edge: where the outline
  // runs, as a share of the peak. size: the smallest outline worth showing, in pixels at the model's scale.
  // panoramic: the same, where panoramics need other settings. only: on which films. From SETTINGS and
  // PANORAMIC in evaluate.py.
  kinds: {
    caries: { one: "Possible cavity", many: "Possible cavities", color: "#ff9d45", edge: 0.5, range: [0.8, 0.4, 0.1], size: 50, panoramic: { range: [0.8, 0.5, 0.2] } },
    lesion: { one: "Dark area at a root tip", many: "Dark areas at root tips", color: "#ff6f91", edge: 0.5, range: [0.9, 0.8, 0.5], size: 200, panoramic: { range: [0.75, 0.55, 0.25] } },
    impacted: { one: "Impacted tooth", many: "Impacted teeth", color: "#f0d34f", edge: 0.5, show: 0.4, size: 800, check: true, only: "panoramic" },
    stump: { one: "Leftover root", many: "Leftover roots", color: "#f08fe0", edge: 0.5, show: 0.5, size: 300, check: true, only: "panoramic" },
    filling: { one: "Filling", many: "Fillings", color: "#6fb5ff", edge: 0.7, show: 0.6, size: 200, panoramic: { size: 100 } },
    crown: { one: "Crown or bridge", many: "Crowns and bridges", color: "#b9a0ff", edge: 0.7, show: 0.6, size: 200, panoramic: { show: 0.7, size: 600 } },
    root_filling: { one: "Root canal filling", many: "Root canal fillings", color: "#7fd9a4", edge: 0.7, show: 0.7, size: 200 },
    implant: { one: "Implant", many: "Implants", color: "#5fd0d8", edge: 0.7, show: 0.5, size: 200, panoramic: { show: 0.7 } },
  },
  // On held-out bitewings, a median of 8, 7, 2 and 1 of 8 dentists had marked spots with these scores.
  // It is the model's score, not the chance or the depth of a cavity.
  strength: (peak) => peak >= 0.7 ? "Strong" : peak >= 0.55 ? "Medium" : peak >= 0.35 ? "Weak" : "Very weak",
  quality: [
    "Tested on X-rays the models never saw in training, against dentists’ labels.",
    "Bitewings: at one clinic it found 34 of 56 cavities between teeth that reached the dentin and 21 of 96 that were only in the enamel. It wrongly marked 4 of 217 healthy surfaces. On films from Dutch practices it found 246 of 400 cavities beside fillings.",
    "Periapicals: found 34 of 55 cavities at one clinic and 233 of 274 at others. Fewer than half of those marks were right. Found 383 of 394 root canal fillings, and 214 of 228 fillings and crowns.",
    "Dark areas at root tips, on periapicals: at one clinic it marked 199 of 246 films with a lesion and 3 of 239 healthy ones. Elsewhere it found 87 of 144 lesions, and 6 in 7 of those marks were right.",
    "Pictures of a single tooth: marked 114 of 120 with a cavity and 34 of 289 healthy ones.",
    "Panoramics: found 85% of fillings, 90% of crowns, 88% of root canal fillings, 15 of 16 implants, 84% of impacted teeth and 79% of leftover roots. About 9 in 10 marks on crowns, 8 in 10 on fillings, root canal fillings and impacted teeth, and 7 in 10 on leftover roots were right. 1,670 of 1,782 teeth got the right number.",
    "Cavities on panoramics: found 254 of 421, but only 311 of 1,306 in a set that counts far more teeth as decayed. About 7 in 10 marks were right. Dark areas at root tips: found 107 of 190, and half of the marks were right.",
  ],
};
