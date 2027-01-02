// The bundled X-ray models: one for bitewings and periapicals, one for panoramics. Each X-ray is read by one of
// them only. Settings and scores come from tools/xray/evaluate.py; see ../models/NOTICE.md.
export const MODEL = {
  small: { url: "./small.onnx", sha256: "b83646f7ce059dbaa6d59493384cada4289ebb9d92ffbc883c241a870f1fba3f", bytes: 44564747, tile: 640, channels: 7 },
  panoramic: { url: "./panoramic.onnx", sha256: "88d972d27f74ea50425f2107f19fc72e28b20109f7f701c7ff43015a9a28691f", bytes: 48681250, tile: 512, channels: 9 },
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
    "Bitewings: at one clinic it found 34 of 56 cavities between teeth that reached the dentin and 22 of 96 that were only in the enamel. It wrongly marked 4 of 217 healthy surfaces. On films from Dutch practices it found 243 of 400 cavities beside fillings.",
    "Periapicals: found 36 of 55 cavities at one clinic and 229 of 274 at others. About 4 in 10 of those marks were right. Found 383 of 394 root canal fillings, and 214 of 228 fillings and crowns.",
    "Dark areas at root tips, on periapicals: at one clinic it marked 203 of 246 films with a lesion and 1 of 239 healthy ones. Elsewhere it found 90 of 144 lesions, and 5 in 6 of those marks were right.",
    "Pictures of a single tooth: marked 116 of 120 with a cavity and 42 of 289 healthy ones.",
    "Panoramics: found 85% of fillings, 90% of crowns, 88% of root canal fillings, 15 of 16 implants, 85% of impacted teeth and 79% of leftover roots. About 9 in 10 marks on crowns, 8 in 10 on fillings, root canal fillings and impacted teeth, and 7 in 10 on leftover roots were right. 1,689 of 1,782 teeth got the right number.",
    "Cavities on panoramics: found 254 of 421, but only 314 of 1,306 in a set that counts far more teeth as decayed. About 7 in 10 marks were right. Dark areas at root tips: found 107 of 190, and half of the marks were right.",
  ],
};
