import * as THREE from "/vendor/build/three.module.js";
import { decodeMesh } from "./mesh-data.mjs";

const $ = (selector) => document.querySelector(selector);
const palette = ["#61c9d2", "#f0b66b", "#b2a1ed", "#9dcd86", "#e596ac"];
const state = {
  manifest: null, volume: null, labels: new Map(), method: null,
  selected: 0, isolated: false, index: { axial: 0, coronal: 0, sagittal: 0 },
  base: "", datasetToken: 0, methodToken: 0, meshes: [], context: null,
  datasets: [],
  compute: null,
  detailCompute: null,
  loading: false, currentPath: "", anatomyMasks: new Map(),
  layerMeshes: new Map(), layerPromises: new Map(), layerError: "",
  renderError: "",
  catalog: [], returnView: null, navigationToken: 0,
};
let scene, renderer, camera, group, cut;
let distance = 80, theta = -1.3, phi = 1.2;
const target = new THREE.Vector3();
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let scheduled = false;
const mobileLayout = matchMedia("(max-width: 720px)");

function placeAnatomyControls() {
  const controls = $("#anatomy-controls");
  if (mobileLayout.matches && document.body.classList.contains("native-detail")) {
    $(".scene-column").insertBefore(controls, $(".scene-controls"));
  } else {
    $("#workspace").insertBefore(controls, $(".viewer-layout"));
  }
}
mobileLayout.addEventListener("change", placeAnatomyControls);

function status(message, error = false) {
  $("#status").textContent = message;
  $("#status").classList.toggle("error", error);
}

async function fetchChecked(url, type = "json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return type === "json" ? response.json() : response.arrayBuffer();
}

function assetURL(path, base = state.base) {
  return path.startsWith("/") ? path : base + path;
}

function showLoadError(error) {
  state.loading = false;
  $("#dataset").disabled = false;
  status(`Dataset loading failed: ${error.message}`, true);
}

const viewControls = ["clip", "bone-opacity", "tooth-opacity", "show-pulp", "show-canals", "pulp-source", "overlay", "window-center", "window-width", "intensity-mode", "intensity-threshold"];

function captureView() {
  if (!state.method || state.loading) return null;
  return {
    path: state.currentPath, method: state.method.id, selected: state.selected,
    indices: { ...state.index }, isolated: state.isolated,
    camera: { distance, theta, phi, target: target.toArray() }, scrollY,
    controls: Object.fromEntries(viewControls.map((id) => {
      const element = $(`#${id}`);
      return [id, element.type === "checkbox" ? element.checked : element.value];
    })),
  };
}

async function restoreView(saved) {
  if (!saved?.method) return;
  if (state.manifest.methods.some((m) => m.id === saved.method)) await chooseMethod(saved.method);
  selectCandidate(state.manifest.candidates.some((c) => c.id === saved.selected) ? saved.selected : 0);
  for (const [id, value] of Object.entries(saved.controls || {})) {
    const element = $(`#${id}`);
    if (!element) continue;
    if (element.type === "checkbox") element.checked = value;
    else if (element.tagName !== "SELECT" || [...element.options].some((option) => option.value === value)) element.value = value;
  }
  for (const plane of Object.keys(state.index)) {
    const value = saved.indices?.[plane];
    if (Number.isInteger(value)) {
      state.index[plane] = Math.max(0, Math.min(+$(`#${plane}`).max, value));
      $(`#${plane}`).value = state.index[plane];
    }
  }
  state.isolated = saved.isolated && state.selected > 0;
  if (saved.camera) {
    ({ distance, theta, phi } = saved.camera);
    target.fromArray(saved.camera.target);
  }
  $("#tooth-opacity-value").value = `${$("#tooth-opacity").value}%`;
  $("#bone-value").value = `${$("#bone-opacity").value}%`;
  if (state.context) {
    state.context.material.opacity = +$("#bone-opacity").value / 100;
    state.context.visible = +$("#bone-opacity").value > 0;
  }
  $("#intensity-value").value = $("#intensity-threshold").value;
  updateClip(); updateAppearance(); updateOverlayControls();
  await refreshAnatomy();
  drawSlices();
  window.scrollTo(0, saved.scrollY || 0);
}

function pathFromLocation() {
  const number = new URL(location.href).searchParams.get("tooth");
  return number && /^(?:[1-9]|[12][0-9]|3[0-2])$/.test(number)
    ? `details/tooth-${number}/manifest.json` : state.datasets[0]?.manifest;
}

async function navigateDataset(path, { restore = null, push = true } = {}) {
  const navigationToken = ++state.navigationToken;
  const previous = captureView();
  if (push && previous) history.replaceState({ view: previous }, "", location.href);
  const url = new URL(location.href), match = path.match(/^details\/tooth-(\d+)\/manifest\.json$/);
  if (match) url.searchParams.set("tooth", match[1]); else url.searchParams.delete("tooth");
  url.hash = "";
  if (push) history.pushState({ view: restore || { path } }, "", url);
  else history.replaceState({ view: restore || { path } }, "", url);
  try {
    await loadDataset(path);
    if (navigationToken !== state.navigationToken) return;
    if (restore) await restoreView(restore);
    if (navigationToken !== state.navigationToken) return;
    history.replaceState({ view: captureView() }, "", url);
  } catch (error) {
    if (navigationToken === state.navigationToken) showLoadError(error);
  }
}

async function openDetailNumber(number) {
  const candidate = state.catalog.find((c) => c.universal === number);
  if (!candidate?.detail_manifest || state.loading) return;
  if (state.manifest.kind !== "tooth-detail") state.returnView = captureView();
  await navigateDataset(candidate.detail_manifest);
  $("#workspace").scrollIntoView({ block: "start" });
}

function pulpSource() {
  const anatomy = state.manifest?.anatomy;
  if (!anatomy) return null;
  return $("#pulp-source").value === "base" ? anatomy
    : anatomy.alternatives?.find((source) => source.id === $("#pulp-source").value);
}

function wantedLayers() {
  const anatomy = state.manifest?.anatomy;
  if (!anatomy) return [];
  const wanted = [];
  if ($("#show-canals").checked) {
    for (const segment of anatomy.segments.filter((s) => s.kind === "canal" && s.mesh)) {
      wanted.push({ key: `base:${segment.id}`, segment });
    }
  }
  const source = pulpSource();
  if ($("#show-pulp").checked && source) {
    for (const segment of source.segments.filter((s) => s.kind === "pulp" && s.mesh && (
      !state.selected || s.tooth_id === state.selected || (s.id === 239 && state.manifest.kind === "tooth-detail")
    ))) {
      wanted.push({ key: `${$("#pulp-source").value}:${segment.id}`, segment });
    }
  }
  return wanted;
}

function pulpAvailability(source, id) {
  const present = source?.segments.some((s) => s.kind === "pulp" && s.voxels > 0 && (!state.selected || s.tooth_id === state.selected));
  if (!present) return "No prediction for this tooth/model";
  const labels = state.anatomyMasks.get(id), [z, y, x] = state.manifest.shape;
  if (!labels || state.index.axial >= z) return "Prediction not available in this view";
  const offset = state.index.axial * y * x;
  for (let i = offset; i < offset + y * x; i++) {
    if (labels[i] > 0 && labels[i] < 239 && (!state.selected || labels[i] === state.selected)) return "Prediction crosses this axial slice";
  }
  return "Prediction exists, outside this axial slice";
}

function updateAnatomyNote() {
  if (!state.manifest?.anatomy) return;
  const source = pulpSource();
  const spacing = source?.processing_spacing_mm;
  const grid = Array.isArray(spacing) ? spacing.map((v) => v.toFixed(2)).join(" × ") : spacing?.toFixed(2);
  const selectedPresent = source?.segments.some((s) => s.kind === "pulp" && s.voxels > 0 && (!state.selected || s.tooth_id === state.selected));
  $("#anatomy-note").textContent = `Pulp: ${grid || "unknown"} mm model grid. Mandibular canal: 0.50 mm prediction, not a directly imaged nerve or vessel. ${selectedPresent ? "Pulp labels do not establish canal counts." : "No pulp prediction is available for this selection and model."}`;
  if (source?.association?.unassigned_voxels_in_roi) {
    $("#anatomy-note").textContent += " Orange fragments have no confident tooth association.";
  }
  if (!$("#overlay").checked) $("#anatomy-note").textContent += " Slice overlays are off; the 3D layers are independent.";
  $("#prediction-badge").textContent = `Predictions: pulp ${grid || "?"} mm · canal 0.50 mm`;
  $("#pulp-state").textContent = !selectedPresent ? "No pulp prediction for this tooth/model"
    : !$("#show-pulp").checked ? "Pulp layer hidden"
      : pulpAvailability(source, $("#pulp-source").value);
  $("#active-pulp-reference").textContent = `Selected: ${source?.name || "Existing pulp model"}`;
}

async function refreshAnatomy() {
  if (!state.manifest?.anatomy) return;
  updateAnatomyNote();
  const needed = wantedLayers();
  document.querySelectorAll(".pulp-preview").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.source === $("#pulp-source").value));
  });
  updateAppearance();
  drawSlices();
  if (!renderer) return;
  const token = state.datasetToken, base = state.base, pending = state.layerPromises;
  try {
    await Promise.all(needed.map(({ key, segment }) => {
      if (state.layerMeshes.has(key)) return Promise.resolve();
      if (!pending.has(key)) {
        const promise = loadMesh(segment.mesh, segment.id, false, { base, color: segment.color })
          .then((mesh) => {
            if (token !== state.datasetToken) { dispose(mesh); return; }
            mesh.userData.kind = segment.kind;
            mesh.renderOrder = 2;
            mesh.material.opacity = 0.95;
            state.layerMeshes.set(key, mesh);
            group.add(mesh);
          }).finally(() => pending.delete(key));
        pending.set(key, promise);
      }
      return pending.get(key);
    }));
    if (token === state.datasetToken) { state.layerError = ""; updateAppearance(); }
  } catch (error) {
    if (token === state.datasetToken) {
      state.layerError = error.message;
      $("#anatomy-note").textContent = `Anatomy surface failed to load: ${error.message}. Toggle the layer to retry.`;
      status(`Anatomy loading failed: ${error.message}`, true);
    }
  }
}

function color(id) {
  return state.manifest.candidates.find((c) => c.id === id)?.color || palette[(id - 1) % palette.length];
}

function rgb(hex) {
  return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
}

function scheduleDraw() {
  if (!renderer || scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    camera.position.set(
      target.x + distance * Math.sin(phi) * Math.sin(theta),
      target.y - distance * Math.sin(phi) * Math.cos(theta),
      target.z + distance * Math.cos(phi),
    );
    camera.lookAt(target);
    renderer.render(scene, camera);
  });
}

function setupScene() {
  const canvas = $("#surface");
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.localClippingEnabled = true;
  renderer.setClearColor(0x0a1117);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(36, 1, 0.1, 2000);
  camera.up.set(0, 0, 1);
  scene.add(new THREE.HemisphereLight(0xd9edf5, 0x36434d, 2.5));
  for (const [position, intensity] of [[[-100, -80, 120], 3], [[60, 80, 50], 2]]) {
    const light = new THREE.DirectionalLight(0xffffff, intensity);
    light.position.set(...position);
    scene.add(light);
  }
  group = new THREE.Group();
  scene.add(group);
  cut = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1000);
  new ResizeObserver(() => {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    scheduleDraw();
  }).observe(canvas);

  let down = null;
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    if (state.loading) return;
    down = { x: event.clientX, y: event.clientY, lastX: event.clientX, lastY: event.clientY, button: event.button };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!down) return;
    const dx = event.clientX - down.lastX, dy = event.clientY - down.lastY;
    if (down.button === 2 || event.shiftKey) {
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      target.addScaledVector(right, -dx * distance / 600).addScaledVector(up, dy * distance / 600);
    } else {
      theta -= dx * 0.008;
      phi = Math.max(0.06, Math.min(Math.PI - 0.06, phi + dy * 0.008));
    }
    down.lastX = event.clientX;
    down.lastY = event.clientY;
    scheduleDraw();
  });
  canvas.addEventListener("pointerup", (event) => {
    if (down && down.button === 0 && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 5) {
      const box = canvas.getBoundingClientRect();
      pointer.set((event.clientX - box.left) / box.width * 2 - 1, -(event.clientY - box.top) / box.height * 2 + 1);
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObjects(state.meshes.filter((mesh) => mesh.visible))
        .find((entry) => cut.distanceToPoint(entry.point) >= 0);
      selectCandidate(hit ? hit.object.userData.id : 0);
    }
    down = null;
  });
  canvas.addEventListener("pointercancel", () => { down = null; });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    distance = Math.max(8, Math.min(800, distance * Math.exp(event.deltaY * 0.001)));
    scheduleDraw();
  }, { passive: false });
  canvas.addEventListener("keydown", (event) => {
    if (state.loading || !state.manifest) return;
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "+", "-", "Escape", "n", "N", "p", "P"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "ArrowLeft") theta += 0.1;
    if (event.key === "ArrowRight") theta -= 0.1;
    if (event.key === "ArrowUp") phi = Math.max(0.06, phi - 0.1);
    if (event.key === "ArrowDown") phi = Math.min(Math.PI - 0.06, phi + 0.1);
    if (event.key === "+") distance = Math.max(8, distance * 0.9);
    if (event.key === "-") distance = Math.min(800, distance * 1.1);
    if (event.key === "Escape") selectCandidate(0);
    if (["n", "p"].includes(event.key.toLowerCase())) {
      if (state.manifest.kind === "tooth-detail") {
        const index = state.catalog.findIndex((c) => c.universal === state.manifest.tooth);
        const direction = event.key.toLowerCase() === "n" ? 1 : -1;
        openDetailNumber(state.catalog[(index + direction + state.catalog.length) % state.catalog.length].universal);
        return;
      }
      const candidates = state.manifest.candidates;
      const current = candidates.findIndex((c) => c.id === state.selected);
      const next = event.key.toLowerCase() === "n";
      const index = current < 0 ? (next ? 0 : candidates.length - 1) : (current + (next ? 1 : -1) + candidates.length) % candidates.length;
      selectCandidate(candidates[index].id);
    }
    scheduleDraw();
  });
}

function dispose(mesh) {
  group.remove(mesh);
  mesh.geometry.dispose();
  mesh.material.dispose();
}

async function loadMesh(descriptor, id, context = false, options = {}) {
  const buffer = await fetchChecked(assetURL(descriptor.file, options.base || state.base), "buffer");
  const { positions, indices } = decodeMesh(buffer);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  const material = new THREE.MeshStandardMaterial({
    color: options.color || (context ? 0x82949f : color(id)), roughness: 0.65, metalness: 0,
    transparent: true, opacity: context ? +$("#bone-opacity").value / 100 : 1,
    depthWrite: !context, side: THREE.DoubleSide, clippingPlanes: [cut],
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.userData.id = id;
  mesh.renderOrder = context ? 0 : 1;
  return mesh;
}

function resetView() {
  if (!state.manifest || !renderer) return;
  const [z, y, x] = state.manifest.shape, s = state.manifest.spacing_mm;
  target.set(x * s / 2, y * s / 2, z * s / 2);
  distance = Math.max(x, y, z) * s * 2.35;
  if (state.manifest.kind === "tooth-detail" && state.meshes.length) {
    const box = new THREE.Box3();
    state.meshes.forEach((mesh) => box.expandByObject(mesh));
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    target.copy(sphere.center);
    distance = Math.max(8, sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.15);
  }
  theta = -1.3; phi = 1.2;
  $("#clip").value = 100;
  updateClip();
  scheduleDraw();
}

function updateClip() {
  if (!cut || !state.manifest) return;
  const fraction = +$("#clip").value / 100;
  cut.constant = state.manifest.shape[0] * state.manifest.spacing_mm * fraction + 0.01;
  $("#clip-value").value = fraction === 1 ? "Off" : `${Math.round(fraction * 100)}%`;
  scheduleDraw();
}

function updateAppearance() {
  const shellOpacity = +$("#tooth-opacity").value / 100;
  for (const mesh of state.meshes) {
    const active = !state.selected || mesh.userData.id === state.selected;
    mesh.visible = !state.isolated || active;
    mesh.material.opacity = active ? shellOpacity : Math.min(0.25, shellOpacity);
    mesh.material.depthWrite = active && shellOpacity >= 0.95;
    mesh.visible = mesh.visible && shellOpacity > 0;
    mesh.material.emissive.setHex(state.selected && active ? 0x292118 : 0x000000);
  }
  $("#isolate").disabled = !state.selected;
  const candidate = state.manifest?.candidates.find((c) => c.id === state.selected);
  $("#tooth-shell-swatch").style.setProperty("--swatch", candidate ? color(candidate.id) : "#82949f");
  $("#open-detail").disabled = !candidate?.detail_manifest || state.loading;
  $("#isolate").setAttribute("aria-pressed", String(state.isolated));
  document.querySelectorAll("#tooth-list button").forEach((button) => {
    button.setAttribute("aria-pressed", String(+button.dataset.candidate === state.selected));
  });
  const visibleLayers = new Set(wantedLayers().map((entry) => entry.key));
  for (const [key, mesh] of state.layerMeshes) mesh.visible = visibleLayers.has(key);
  scheduleDraw();
}

function selectCandidate(id) {
  if (state.loading || !state.method) return;
  state.selected = id;
  if (!id) state.isolated = false;
  $("#candidate").value = id;
  const candidate = state.manifest.candidates.find((c) => c.id === id);
  $("#selection-label").textContent = candidate?.name || "All candidates";
  const segment = state.method.segments.find((s) => s.id === id);
  if (segment?.centroid_zyx) {
    const [z, y, x] = segment.centroid_zyx.map(Math.round);
    Object.assign(state.index, { axial: z, coronal: y, sagittal: x });
    for (const plane of Object.keys(state.index)) $(`#${plane}`).value = state.index[plane];
  }
  updateAppearance();
  updateMetrics();
  drawSlices();
  refreshAnatomy();
}

function dimensions(plane) {
  const [z, y, x] = state.manifest.shape;
  return plane === "axial" ? [x, y] : plane === "coronal" ? [x, z] : [y, z];
}

function voxelIndex(plane, u, v) {
  const [z, y, x] = state.manifest.shape;
  if (plane === "axial") return (state.index.axial * y + v) * x + u;
  if (plane === "coronal") return ((z - 1 - v) * y + state.index.coronal) * x + u;
  return ((z - 1 - v) * y + u) * x + state.index.sagittal;
}

function paintSlice(canvas, plane, labels, preview = false, pulpPreview = null) {
  const [width, height] = dimensions(plane);
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  const center = +$("#window-center").value, span = +$("#window-width").value;
  const low = center - span / 2;
  const colors = new Map(state.manifest.candidates.map((c) => [c.id, rgb(color(c.id))]));
  const overlay = preview || $("#overlay").checked;
  const difference = preview && pulpPreview === null && $("#difference").checked;
  const reference = state.labels.get(state.method?.id);
  const anatomy = state.anatomyMasks.get("base");
  const pulp = state.anatomyMasks.get(pulpPreview || $("#pulp-source").value);
  const showPulp = pulpPreview !== null || (!preview && $("#show-pulp").checked);
  const showCanals = pulpPreview === null && !preview && $("#show-canals").checked;
  const intensity = !preview && state.manifest.kind === "tooth-detail" && $("#intensity-mode").checked;
  const threshold = +$("#intensity-threshold").value;
  for (let v = 0; v < height; v++) {
    for (let u = 0; u < width; u++) {
      const index = voxelIndex(plane, u, v), offset = (v * width + u) * 4;
      const gray = Math.max(0, Math.min(255, (state.volume[index] - low) / span * 255));
      const id = labels?.[index] || 0;
      let tint = null, alpha = 0;
      if (difference) {
        if (reference && id !== reference[index]) { tint = [240, 182, 107]; alpha = 0.8; }
      } else if (overlay && id && pulpPreview === null) {
        const boundary = u === 0 || v === 0 || u === width - 1 || v === height - 1
          || labels[voxelIndex(plane, u - 1, v)] !== id || labels[voxelIndex(plane, u + 1, v)] !== id
          || labels[voxelIndex(plane, u, v - 1)] !== id || labels[voxelIndex(plane, u, v + 1)] !== id;
        tint = colors.get(id);
        alpha = boundary ? 0.95 : 0.13;
        if (state.selected && id !== state.selected && !preview) alpha *= 0.35;
      }
      if (overlay && intensity && id && (!state.selected || id === state.selected)) {
        const delta = state.volume[index] - threshold;
        tint = Math.abs(delta) <= 100 ? null : delta > 0 ? [242, 228, 187] : [103, 163, 223];
        alpha = tint ? 0.45 : 0;
      }
      const pulpId = pulp?.[index] || 0;
      if (overlay && showPulp && pulpId > 0 && pulpId < 240 && (
        !state.selected || pulpId === state.selected || (pulpId === 239 && (pulpPreview !== null || state.manifest.kind === "tooth-detail"))
      )) {
        tint = pulpId === 239 ? [233, 193, 110] : [239, 143, 154]; alpha = 0.8;
      }
      if (overlay && showCanals && (anatomy?.[index] === 240 || anatomy?.[index] === 241)) {
        tint = [156, 219, 146]; alpha = 0.8;
      }
      for (let c = 0; c < 3; c++) image.data[offset + c] = tint ? gray * (1 - alpha) + tint[c] * alpha : gray;
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  if (!preview && state.manifest.kind === "tooth-detail") {
    const [z] = state.manifest.shape;
    const u = plane === "sagittal" ? state.index.coronal : state.index.sagittal;
    const v = plane === "axial" ? state.index.coronal : z - 1 - state.index.axial;
    context.strokeStyle = "#b8e4ed"; context.lineWidth = 0.6;
    context.setLineDash([2, 2]);
    context.beginPath(); context.moveTo(u, 0); context.lineTo(u, height);
    context.moveTo(0, v); context.lineTo(width, v); context.stroke();
    context.setLineDash([]);
    if (overlay && intensity) {
      context.fillStyle = "#111d"; context.fillRect(0, 0, width, 13);
      context.fillStyle = "#f0d7a4"; context.font = "5px sans-serif";
      context.fillText("EXPLORATORY INTENSITY", 2, 5);
      context.fillText("not enamel / dentin masks", 2, 11);
    }
  }
  if (!preview && overlay) {
    const [z] = state.manifest.shape;
    for (const candidate of state.manifest.candidates) {
      for (const [sz, sy, sx] of candidate.seeds_zyx || []) {
        const seedSlice = plane === "axial" ? sz : plane === "coronal" ? sy : sx;
        if (Math.abs(seedSlice - state.index[plane]) > 3) continue;
        const u = plane === "sagittal" ? sy : sx, v = plane === "axial" ? sy : z - 1 - sz;
        context.strokeStyle = color(candidate.id); context.lineWidth = 1;
        context.beginPath(); context.moveTo(u - 4, v); context.lineTo(u + 4, v);
        context.moveTo(u, v - 4); context.lineTo(u, v + 4); context.stroke();
      }
    }
  }
}

function drawSlices() {
  if (!state.method) return;
  const labels = state.labels.get(state.method.id);
  for (const plane of ["axial", "coronal", "sagittal"]) {
    paintSlice($(`#${plane}-canvas`), plane, labels);
    $(`#${plane}-value`).value = `${state.index[plane] + 1} / ${+$(`#${plane}`).max + 1}`;
    $(`#${plane}`).setAttribute("aria-valuetext", `Slice ${state.index[plane] + 1} of ${+$(`#${plane}`).max + 1}`);
  }
  for (const canvas of document.querySelectorAll(".method-preview canvas")) {
    paintSlice(canvas, "axial", state.labels.get(canvas.dataset.method), true);
  }
  for (const canvas of document.querySelectorAll(".pulp-preview canvas")) {
    paintSlice(canvas, "axial", null, true, canvas.dataset.source);
    const source = canvas.dataset.source === "base" ? state.manifest.anatomy
      : state.manifest.anatomy.alternatives.find((item) => item.id === canvas.dataset.source);
    canvas.parentElement.querySelector("small").textContent = pulpAvailability(source, canvas.dataset.source);
  }
  $("#compare-axial").value = state.index.axial;
  $("#compare-axial-value").value = `${state.index.axial + 1} / ${state.manifest.shape[0]}`;
  $("#compare-axial").setAttribute("aria-valuetext", `Slice ${state.index.axial + 1} of ${state.manifest.shape[0]}`);
  $("#crosshair-position").textContent = state.manifest.kind === "tooth-detail"
    ? `Linked voxel: X ${state.index.sagittal + 1} · Y ${state.index.coronal + 1} · Z ${state.index.axial + 1}. Arrow keys on a source pane move the crosshair.`
    : "";
  updateAnatomyNote();
}

function updateMetrics() {
  if (!state.method) return;
  const segments = state.method.segments.filter((s) => !state.selected || s.id === state.selected);
  const volume = segments.reduce((sum, s) => sum + s.volume_mm3, 0);
  const present = segments.filter((s) => s.voxels > 0).length;
  const touches = segments.some((s) => s.touches_boundary);
  $("#metrics").replaceChildren();
  for (const [name, value, unit] of [
    [state.selected ? "Selected tooth-mask volume" : "Total tooth-mask volume", volume.toLocaleString(undefined, { maximumFractionDigits: 0 }), "mm³"],
    ["Tooth label masks", `${present} / ${segments.length}`, ""],
    ["Crop boundary", touches ? "Reached" : "Inside", ""],
  ]) {
    const block = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = name; dd.textContent = value + " ";
    const small = document.createElement("span"); small.textContent = unit; dd.append(small);
    block.append(dt, dd); $("#metrics").append(block);
  }
  $("#method-note").textContent = state.method.note;
  const notices = [...(state.method.warnings || [])];
  if (state.method.merged_seeds?.length) notices.push("Multiple foreground seeds joined into one mass; separate teeth were not recovered.");
  if (touches) notices.push("Mask reaches the crop edge: possible leakage or truncation, not a measured error rate.");
  if (state.selected && !present) notices.push("This method did not recover a mask for the selected candidate.");
  if (state.manifest.kind === "tooth-detail" && state.manifest.roi?.other_component_voxels) {
    notices.push("The detail crop centers the largest predicted component; disconnected fragments may lie outside this view.");
  }
  $("#method-warnings").textContent = notices.join(" ");
  const flags = [];
  if (state.method.merged_seeds?.length) flags.push("Seeded teeth merged");
  if (touches) flags.push("Mask reaches crop edge");
  if (state.method.warnings?.length) flags.push("Run has limitations / warnings");
  if (state.selected && !present) flags.push("Selected mask is absent");
  $("#method-alert").textContent = flags.join(" · ") + (flags.length ? " — inspect the source and notes below." : "");
  $("#method-alert").hidden = !flags.length;
  $("#selection-status").textContent = `${$("#selection-label").textContent}. ${state.method.name}. ${present} nonempty masks; volume ${Math.round(volume)} cubic millimeters. Unverified segmentation.`;
}

async function chooseMethod(id) {
  const firstMethod = !state.method;
  const token = ++state.methodToken;
  const method = state.manifest.methods.find((item) => item.id === id);
  state.method = method;
  $("#method").value = id;
  $("#resolution").textContent = state.manifest.kind === "tooth-detail"
    ? `Source ${state.manifest.spacing_mm.toFixed(2)} mm · method ${method.processing_spacing_mm.toFixed(2)} mm`
    : `Processing grid ${method.processing_spacing_mm.toFixed(2)} mm`;
  $("#scene-title").textContent = renderer ? method.name : `${method.name} · 3D unavailable`;
  $("#difference-label").textContent = `Differences vs. ${method.name}`;
  $("#boundary-grid").textContent = method.family === "Source-guided refinement" ? "0.15 mm source-guided processing" : "0.50 mm model prediction";
  document.querySelectorAll("[data-boundary]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.boundary === id)));
  document.querySelectorAll(".method-preview").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.method === id)));
  if (renderer) {
    state.meshes.forEach(dispose);
    state.meshes = [];
    scheduleDraw();
    status(`Loading ${method.name} surfaces…`);
    try {
      const meshes = await Promise.all(method.segments.filter((s) => s.mesh).map((s) => loadMesh(s.mesh, s.id)));
      if (token !== state.methodToken) { meshes.forEach(dispose); return; }
      state.meshes = meshes;
      meshes.forEach((mesh) => group.add(mesh));
      status(`${state.manifest.methods.length} completed ${state.manifest.methods.length === 1 ? "method" : "methods"} · ${state.manifest.candidates.length} candidate ${state.manifest.candidates.length === 1 ? "label" : "labels"} · no expert ground truth`);
    } catch (error) {
      if (token === state.methodToken) status(`Surface loading failed: ${error.message}. Source overlays remain available.`, true);
    }
  } else {
    status(`Source slices ready; 3D is unavailable: ${state.renderError}`, true);
  }
  updateAppearance();
  updateMetrics();
  drawSlices();
  if (firstMethod && state.manifest.kind === "tooth-detail") resetView();
}

function methodInputs(method) {
  if (method.family === "Learned segmentation") return "Automatic model";
  if (method.family === "Source-guided refinement") return "Model seeds + native image";
  return "Manual seeds";
}

function buildComparison() {
  const single = state.manifest.methods.length === 1;
  $("#comparison-grid").hidden = single;
  $(".compare-controls").hidden = single;
  $("#comparison-switch").hidden = !single || state.manifest.kind === "tooth-detail";
  $("#comparison .section-head h2").textContent = state.manifest.kind === "tooth-detail"
    ? "Inspect the boundary change." : single ? "Compare the approaches." : "See the disagreements.";
  $("#comparison .section-head > p").textContent = single
    ? "Full-scan model overview above. Detailed comparison below."
    : "Choose a method to inspect it in 3D. Differences are not an accuracy score.";
  $("#comparison-grid").replaceChildren();
  $("#runs tbody").replaceChildren();
  for (const method of state.manifest.methods) {
    const button = document.createElement("button");
    button.className = "method-preview"; button.dataset.method = method.id;
    button.setAttribute("aria-label", `Inspect ${method.name}`);
    const canvas = document.createElement("canvas"); canvas.dataset.method = method.id;
    const title = document.createElement("span"); title.className = "preview-name"; title.textContent = method.name;
    const note = document.createElement("span"); note.className = "preview-note";
    note.textContent = `${method.family} · ${method.processing_spacing_mm.toFixed(2)} mm · ${methodInputs(method)}`;
    const flags = document.createElement("span"); flags.className = "preview-flags";
    flags.textContent = [
      method.merged_seeds?.length ? "Merged seed groups" : "",
      method.segments.some((s) => s.touches_boundary) ? "Reaches crop edge" : "",
      method.warnings?.length ? "Run warnings" : "",
    ].filter(Boolean).join(" · ");
    button.append(canvas, title, note, flags);
    button.onclick = () => { chooseMethod(method.id); };
    $("#comparison-grid").append(button);
    const tr = document.createElement("tr");
    const total = method.segments.reduce((sum, s) => sum + s.volume_mm3, 0);
    for (const text of [
      method.name, methodInputs(method),
      `${method.processing_spacing_mm.toFixed(2)} mm`, `${method.seconds.toFixed(1)} s`,
      `${Math.round(total).toLocaleString()} mm³`,
      method.segments.some((s) => s.touches_boundary) ? "Reaches crop edge" : "Stays inside crop",
      method.merged_seeds?.length ? "Merged" : method.family === "Threshold islands" ? "No shared island" : "—",
    ]) {
      const td = document.createElement("td"); td.textContent = text;
      if (text === "Merged" || text === "Reaches crop edge") td.className = "flag";
      tr.append(td);
    }
    $("#runs tbody").append(tr);
  }
}

function buildPulpComparison() {
  const anatomy = state.manifest.anatomy;
  const show = anatomy?.alternatives?.length > 0 && state.manifest.candidates.length <= 3;
  $("#pulp-comparison").hidden = !show;
  $("#pulp-comparison-grid").replaceChildren();
  if (!show) return;
  $("#pulp-comparison-note").textContent = "Independent full-scan pulp predictions, not verified canal anatomy. Tooth association uses the original tooth model; orange fragments remain unassociated. Select a preview to use that pulp layer in 3D.";
  for (const [id, source] of [["base", anatomy], ...anatomy.alternatives.map((item) => [item.id, item])]) {
    const button = document.createElement("button"), canvas = document.createElement("canvas"), text = document.createElement("span"), availability = document.createElement("small");
    button.className = "pulp-preview"; button.dataset.source = id;
    canvas.dataset.source = id;
    const spacing = source.processing_spacing_mm;
    const grid = Array.isArray(spacing) ? spacing.map((v) => v.toFixed(2)).join(" × ") : spacing.toFixed(2);
    text.textContent = `${source.name || "Existing pulp model"} · ${grid} mm model grid`;
    button.setAttribute("aria-label", `Use ${source.name || "existing pulp model"}`);
    button.onclick = () => {
      $("#pulp-source").value = id;
      $("#show-pulp").checked = true;
      refreshAnatomy();
    };
    button.append(canvas, text, availability); $("#pulp-comparison-grid").append(button);
  }
}

const research = [
  {
    title: "Threshold, growth & watershed", tag: "RUN HERE",
    description: "Simple, inspectable baselines. Threshold islands preserve merges instead of pretending each seed found a tooth. Adaptive growth uses seed-local intensity statistics; watershed adds explicit bone/background competition.",
    license: "Our experiment code uses SciPy (BSD-3-Clause) and scikit-image (BSD-3-Clause). These are generic methods, not reproductions of a dental paper.",
    links: [["scikit-image segmentation", "https://scikit-image.org/docs/stable/api/skimage.segmentation.html"], ["ITK confidence growth", "https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1ConfidenceConnectedImageFilter.html"]],
  },
  {
    title: "Random walker & active contours", tag: "RUN HERE",
    description: "Diffusion and edge-driven surface growth provide two different boundary models. Both start from manual foreground seeds. Coarser grids keep the experiments bounded; their outputs must not be mistaken for native-resolution detail.",
    license: "scikit-image implementation. The CBCT-specific Gan paper is background research, not the algorithm reproduced here.",
    links: [["Random walker / contours", "https://scikit-image.org/docs/stable/api/skimage.segmentation.html"], ["Gan et al., clinical CBCT, 2015", "https://www.osti.gov/biblio/22413371"]],
  },
  {
    title: "TotalSegmentator / teeth", tag: "RESEARCHED", model: true,
    description: "A learned model with individual FDI tooth classes, jaws and pulp labels. Its teeth stage runs at 0.5 mm. Narrow fields of view and domain differences still need checking; pulp output is not a reliable canal counter.",
    license: "Project declares Apache-2.0 for this task. Training data have separate noncommercial terms; verify intended-use licensing before redistribution.",
    links: [["Code & model releases", "https://github.com/wasserth/TotalSegmentator"], ["ToothFairy3 data", "https://ditto.ing.unimore.it/toothfairy3/"]],
  },
  {
    title: "Native boundary refinement", tag: "RUN HERE",
    description: "Original 0.15 mm source pixels guide a watershed inside a ±0.45 mm band around each tooth prediction. The model interior and its existing pulp exclusions stay fixed. This is a controlled comparison, not proof of more accurate boundaries.",
    license: "Our implementation uses SciPy and scikit-image. Both original and refined surfaces remain available; no mesh smoothing is used to imply additional anatomy.",
    links: [["Watershed reference", "https://scikit-image.org/docs/stable/api/skimage.segmentation.html"], ["CBCT resolution and artifacts", "https://pmc.ncbi.nlm.nih.gov/articles/PMC4277439/"]],
  },
  {
    title: "TAPSeg / independent pulp model", tag: "RESEARCHED", pulpModel: true,
    description: "The released binary pulp checkpoint uses a verified 0.30 mm grid. This lab runs its pulp stage on the full scan, independently of the 0.50 mm model. Tooth names are assigned for display using proximity to the existing tooth masks; unmatched fragments are retained in orange.",
    license: "The authors declare source and model weights Apache-2.0. Inference uses the released checkpoint and documented no-mirroring CPU pipeline. There is no patient-specific ground truth or validated canal count.",
    links: [["Code and released models", "https://github.com/simzhangbest/TAPSeg"], ["Published evaluation", "https://pubmed.ncbi.nlm.nih.gov/41865812/"]],
  },
  {
    title: "ToothSeg", tag: "RESEARCHED",
    description: "Purpose-built tooth instances and FDI numbering. Separate semantic and border/core branches help distinguish touching teeth. Public weights exist, but large patches make this a better GPU follow-up than a small CPU experiment.",
    license: "Code: Apache-2.0. Weight record: CC BY 4.0; training dataset has separate terms. Not run here.",
    links: [["MIC-DKFZ / ToothSeg", "https://github.com/MIC-DKFZ/ToothSeg"], ["Public weights", "https://zenodo.org/records/14893540"], ["Paper", "https://doi.org/10.1109/JBHI.2025.3650444"]],
  },
  {
    title: "DentalSegmentator", tag: "RESEARCHED",
    description: "A Slicer extension trained on CT and CBCT. It separates upper teeth, lower teeth, jaws and mandibular canals—but does not individually label each tooth. Useful as a tooth-versus-bone starting mask; requires a separate instance-splitting step.",
    license: "Code: Apache-2.0. Public weights: CC BY 4.0. Linux instructions recommend at least 32 GB RAM. Not run here.",
    links: [["Slicer extension", "https://github.com/gaudot/SlicerDentalSegmentator"], ["Weights", "https://zenodo.org/records/10829675"], ["Paper", "https://doi.org/10.1016/j.jdent.2024.105130"]],
  },
  {
    title: "3D Slicer / Grow from seeds", tag: "RESEARCHED",
    description: "A practical correction workflow: mark teeth and background, run competitive growth, inspect three planes, then edit the labels. Extra Effects adds local threshold, watershed and surface cut. Manual review remains part of the method.",
    license: "Slicer: BSD-style license. Extra Effects: BSD-3-Clause. Not executed in this lab.",
    links: [["Segment Editor guide", "https://slicer.readthedocs.io/en/latest/user_guide/modules/segmenteditor.html"], ["Extra Effects", "https://github.com/lassoan/SlicerSegmentEditorExtraEffects"]],
  },
  {
    title: "ToothFairy & tooth/bone literature", tag: "RESEARCHED",
    description: "Clinical CBCT benchmarks are the relevant comparison—not intraoral surface meshes or higher-resolution ex-vivo micro-CT. Cui et al. addresses tooth instances and alveolar bone, but usable pretrained checkpoints were not verified.",
    license: "ToothFairy challenge code: MIT; datasets have separate access and noncommercial terms. Cui repository license/weights availability is unresolved. Not run here.",
    links: [["ToothFairy challenge code", "https://github.com/AImageLab-zip/ToothFairy"], ["CVPR 2025 paper", "https://openaccess.thecvf.com/content/CVPR2025/html/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.html"], ["Cui implementation", "https://github.com/ErdanC/Tooth-and-alveolar-bone-segmentation-from-CBCT"]],
  },
];

function buildResearch() {
  $("#research-list").replaceChildren();
  for (const item of research) {
    const row = document.createElement("article"); row.className = "research-row";
    const heading = document.createElement("div"), h3 = document.createElement("h3"), license = document.createElement("p");
    h3.textContent = item.title; license.textContent = item.license; heading.append(h3, license);
    const detail = document.createElement("div"), paragraph = document.createElement("p"), links = document.createElement("p");
    paragraph.textContent = item.description; links.className = "sources";
    item.links.forEach(([text, url], index) => {
      if (index) links.append(document.createTextNode(" · "));
      const link = document.createElement("a"); link.href = url; link.textContent = text; link.target = "_blank"; link.rel = "noopener noreferrer"; links.append(link);
    });
    detail.append(paragraph, links);
    const tag = document.createElement("span");
    const ran = item.pulpModel ? state.manifest?.anatomy?.alternatives?.some((source) => source.id === "tapseg")
      : item.model ? state.manifest?.methods.some((method) => method.family === "Learned segmentation") : item.tag === "RUN HERE";
    tag.className = `tag${ran ? " ran" : ""}`; tag.textContent = ran ? "RUN HERE" : item.tag;
    heading.prepend(tag); row.append(heading, detail); $("#research-list").append(row);
  }
}

async function loadDataset(path) {
  const token = ++state.datasetToken;
  ++state.methodToken;
  state.loading = true;
  $("#workspace").hidden = true; $("#comparison").hidden = true;
  $("#dataset").disabled = true;
  state.method = null; state.labels.clear(); state.volume = null;
  state.anatomyMasks.clear();
  if (renderer) {
    state.meshes.forEach(dispose); state.meshes = [];
    if (state.context) { dispose(state.context); state.context = null; }
    state.layerMeshes.forEach(dispose);
  }
  state.layerMeshes = new Map(); state.layerPromises = new Map(); state.layerError = "";
  status("Loading bounded experiment arrays…");
  const base = `/experiments/${path.substring(0, path.lastIndexOf("/") + 1)}`;
  const manifest = await fetchChecked(`/experiments/${path}`);
  if (token !== state.datasetToken) return;
  manifest.candidates.sort((a, b) => (a.universal || a.id) - (b.universal || b.id));
  const size = manifest.shape.reduce((a, b) => a * b, 1);
  const volume = await fetchChecked(assetURL(manifest.volume, base), "buffer");
  if (volume.byteLength !== size * 2) throw new Error("Source volume dimensions do not match its manifest");
  const labelsByMethod = new Map(), anatomyMasks = new Map();
  for (const method of manifest.methods) {
    const labels = await fetchChecked(assetURL(method.labels, base), "buffer");
    if (labels.byteLength !== size) throw new Error(`Mask dimensions do not match: ${method.name}`);
    labelsByMethod.set(method.id, new Uint8Array(labels));
  }
  if (manifest.anatomy) {
    for (const [id, source] of [["base", manifest.anatomy], ...(manifest.anatomy.alternatives || []).map((s) => [s.id, s])]) {
      const labels = await fetchChecked(assetURL(source.labels, base), "buffer");
      if (labels.byteLength !== size) throw new Error(`Anatomy dimensions do not match: ${id}`);
      anatomyMasks.set(id, new Uint8Array(labels));
    }
  }
  if (token !== state.datasetToken) return;
  Object.assign(state, { manifest, base, currentPath: path, volume: new Int16Array(volume), labels: labelsByMethod, anatomyMasks });
  const detail = manifest.kind === "tooth-detail";
  document.body.classList.toggle("native-detail", detail);
  placeAnatomyControls();
  $("#notice-detail").textContent = detail
    ? "Unverified predictions, not a canal count or extraction-safety assessment."
    : "Candidate labels are not expert-verified. A clean-looking surface can include bone or omit roots. These masks do not establish canal counts.";
  $(".intro h1").textContent = detail ? `Tooth #${manifest.tooth} · native detail` : "Separating teeth from bone.";
  $(".intro .lede").textContent = detail
    ? "Inspect original source pixels, compare boundary methods, and switch between independent pulp predictions."
    : "Select a surface. Check its boundary against the scan. Compare what each method keeps—and what it gets wrong.";
  $("#detail-navigation").hidden = !detail;
  $("#boundary-choice").hidden = !detail;
  $("#detail-tooth").replaceChildren(...state.catalog.map((c) => new Option(`Predicted #${c.universal} · FDI ${c.fdi}`, c.universal)));
  $("#detail-prev").disabled = state.catalog.length < 2;
  $("#detail-next").disabled = state.catalog.length < 2;
  if (detail) $("#detail-tooth").value = manifest.tooth;
  $("#source-badge").textContent = detail
    ? `${manifest.spacing_mm.toFixed(2)} mm original source`
    : `${manifest.spacing_mm.toFixed(2)} mm source display sampling`;
  $("#native-note").hidden = !detail;
  $("#intensity-preview").hidden = !detail;
  $("#intensity-mode").checked = false;
  $("#intensity-threshold").value = manifest.intensity_preview?.threshold || 1500;
  $("#intensity-value").value = $("#intensity-threshold").value;
  $("#open-detail").hidden = detail; $("#detail-back").hidden = !detail;
  $("#detail-back").textContent = state.returnView?.path.includes("posterior") ? "← Back to comparison" : "← Full scan";
  if (![...$("#dataset").options].some((option) => option.value === path)) {
    $("#dataset").querySelectorAll("[data-detail]").forEach((option) => option.remove());
    const option = new Option(`Tooth #${manifest.tooth} / native detail`, path);
    option.dataset.detail = "true"; $("#dataset").append(option);
  }
  $("#dataset").value = path;
  $("#anatomy-controls").hidden = !manifest.anatomy;
  $("#pulp-source").replaceChildren(new Option("Existing model / 0.50 mm", "base"),
    ...(manifest.anatomy?.alternatives || []).map((source) => new Option(source.name, source.id)));
  if (detail && manifest.anatomy?.alternatives?.some((source) => source.id === "tapseg")) $("#pulp-source").value = "tapseg";
  $("#pulp-source-field").hidden = !manifest.anatomy?.alternatives?.length;
  $("#show-pulp").checked = detail;
  $("#show-canals").checked = detail;
  $("#tooth-opacity").value = detail ? 25 : 100;
  $("#tooth-opacity-value").value = `${$("#tooth-opacity").value}%`;
  state.selected = 0; state.isolated = false;
  $("#method").replaceChildren(...manifest.methods.map((m) => new Option(m.name, m.id)));
  $("#candidate").replaceChildren(new Option("All candidates", 0), ...manifest.candidates.map((c) => new Option(c.name, c.id)));
  $("#selection-label").textContent = "All candidates";
  $("#tooth-list").replaceChildren();
  for (const candidate of [{ id: 0, name: "All" }, ...manifest.candidates]) {
    const button = document.createElement("button");
    button.dataset.candidate = candidate.id;
    button.setAttribute("aria-label", candidate.name);
    button.setAttribute("aria-pressed", String(candidate.id === 0));
    button.title = candidate.anatomy || candidate.name;
    if (candidate.id) {
      const swatch = document.createElement("i");
      swatch.className = "swatch"; swatch.style.setProperty("--swatch", color(candidate.id));
      button.append(swatch);
    }
    button.append(document.createTextNode(candidate.universal ? `#${candidate.universal}` : candidate.name.split(" / ")[0]));
    button.onclick = () => selectCandidate(candidate.id);
    $("#tooth-list").append(button);
  }
  $("#legend").replaceChildren();
  for (const candidate of manifest.candidates) {
    if (manifest.candidates.length > 6) break;
    const item = document.createElement("span"), swatch = document.createElement("i");
    swatch.className = "swatch"; swatch.style.setProperty("--swatch", color(candidate.id));
    item.append(swatch, document.createTextNode(candidate.name.split(" / ")[0]));
    $("#legend").append(item);
  }
  $("#comparison-note").textContent = detail
    ? "Both tooth boundaries use the same native source grid. Only a narrow boundary band is changed by refinement; the original pulp exclusion is preserved. Differences are not an accuracy score."
    : manifest.candidates.length === 3
    ? "Classical masks use manual seeds A/B/C. Learned FDI 46/47/48 labels are mapped to A/B/C for comparison; that correspondence is not expert-verified. Differences are label disagreement, not error."
    : "Automatic tooth labels have no manual seeds. Their numbering and boundaries need expert verification; differences do not measure error.";
  const [z, y, x] = manifest.shape;
  $("#compare-axial").max = z - 1;
  $("#difference").checked = false;
  for (const [plane, length] of [["axial", z], ["coronal", y], ["sagittal", x]]) {
    $(`#${plane}`).max = length - 1;
    state.index[plane] = Math.floor(length / 2);
    $(`#${plane}`).value = state.index[plane];
  }
  $("#scope-detail").textContent = `${manifest.candidates.length} candidate ${manifest.candidates.length === 1 ? "label" : "labels"} · source display ${manifest.spacing_mm.toFixed(2)} mm · ${manifest.shape.join(" × ")} voxels`;
  $("#context-note").textContent = manifest.context_note || "Gray context is an intensity surface, not a separate bone mask.";
  $("#slice-note").textContent = manifest.seed_note || "Colored edges show computed boundaries. Crosses mark manual foreground seeds near the current slice.";
  $("#provenance").textContent = JSON.stringify({
    scope: manifest.limitations, origin_zyx: manifest.origin_zyx, axes: manifest.axes,
    source_sha256: manifest.input_sha256, versions: manifest.versions,
    compute: manifest.compute || state.compute, candidates: manifest.candidates, bone_seeds: manifest.bone_seeds_zyx,
    detail_compute: state.detailCompute,
    native_sha256: manifest.native_sha256, roi: manifest.roi, anatomy: manifest.anatomy,
    intensity_preview: manifest.intensity_preview,
    runs: manifest.methods.map(({ id, parameters, seconds, peak_process_rss_mb, warnings }) => ({ id, parameters, seconds, peak_process_rss_mb, warnings })),
  }, null, 2);
  $("#workspace").hidden = false; $("#comparison").hidden = false;
  if (renderer && manifest.context) {
    const context = await loadMesh(manifest.context, 0, true, { base });
    if (token !== state.datasetToken) { dispose(context); return; }
    state.context = context;
    group.add(context);
  }
  resetView();
  buildComparison(); buildPulpComparison(); buildResearch();
  $("#dataset").disabled = false;
  const preferred = manifest.methods.find((m) => m.family === "Learned segmentation") || manifest.methods.find((m) => m.id === "watershed") || manifest.methods[0];
  await chooseMethod(preferred.id);
  if (token !== state.datasetToken) return;
  state.loading = false;
  updateOverlayControls();
  if (detail) {
    selectCandidate(manifest.candidates[0].id);
  } else {
    await refreshAnatomy();
    updateAppearance();
  }
}

$("#method").onchange = (event) => chooseMethod(event.target.value);
$("#candidate").onchange = (event) => selectCandidate(+event.target.value);
$("#isolate").onclick = () => { state.isolated = !state.isolated; updateAppearance(); };
$("#reset").onclick = resetView;
$("#clip").oninput = updateClip;
$("#bone-opacity").oninput = () => {
  const opacity = +$("#bone-opacity").value / 100;
  $("#bone-value").value = `${Math.round(opacity * 100)}%`;
  if (state.context) { state.context.material.opacity = opacity; state.context.visible = opacity > 0; }
  scheduleDraw();
};
document.querySelectorAll("[data-view]").forEach((button) => {
  button.onclick = () => {
    theta = button.dataset.view === "right" ? -Math.PI / 2 : 0;
    phi = button.dataset.view === "top" ? 0.06 : Math.PI / 2;
    scheduleDraw();
  };
});
$("#zoom-in").onclick = () => { distance = Math.max(8, distance * 0.8); scheduleDraw(); };
$("#zoom-out").onclick = () => { distance = Math.min(800, distance * 1.25); scheduleDraw(); };
for (const plane of ["axial", "coronal", "sagittal"]) {
  $(`#${plane}`).oninput = (event) => { state.index[plane] = +event.target.value; drawSlices(); };
}
for (const id of ["window-center", "window-width"]) $(`#${id}`).oninput = drawSlices;
function updateOverlayControls() {
  $("#intensity-mode").disabled = !$("#overlay").checked;
  $("#intensity-threshold").disabled = !$("#overlay").checked;
  drawSlices();
}
$("#overlay").oninput = updateOverlayControls;
for (const id of ["show-pulp", "show-canals", "pulp-source"]) $(`#${id}`).onchange = refreshAnatomy;
$("#tooth-opacity").oninput = () => {
  $("#tooth-opacity-value").value = `${$("#tooth-opacity").value}%`;
  updateAppearance();
};
$("#intensity-mode").oninput = drawSlices;
$("#intensity-threshold").oninput = () => {
  $("#intensity-value").value = $("#intensity-threshold").value;
  drawSlices();
};
$("#difference").oninput = drawSlices;
$("#compare-axial").oninput = (event) => {
  state.index.axial = +event.target.value;
  $("#axial").value = state.index.axial;
  drawSlices();
};
$("#dataset").onchange = (event) => navigateDataset(event.target.value);
$("#open-detail").onclick = async () => {
  const candidate = state.manifest.candidates.find((c) => c.id === state.selected);
  if (candidate) await openDetailNumber(candidate.universal);
};
$("#detail-back").onclick = async () => {
  const number = state.manifest.tooth;
  const overview = state.datasets.find((d) => d.kind === "overview");
  await navigateDataset(state.returnView?.path || overview.manifest, { restore: state.returnView });
  if (!state.returnView) {
    const candidate = state.manifest.candidates.find((c) => c.universal === number);
    if (candidate) selectCandidate(candidate.id);
  }
};
$("#detail-tooth").onchange = (event) => openDetailNumber(+event.target.value);
for (const [id, direction] of [["detail-prev", -1], ["detail-next", 1]]) {
  $(`#${id}`).onclick = () => {
    const index = state.catalog.findIndex((c) => c.universal === state.manifest.tooth);
    openDetailNumber(state.catalog[(index + direction + state.catalog.length) % state.catalog.length].universal);
  };
}
document.querySelectorAll("[data-boundary]").forEach((button) => {
  button.onclick = () => chooseMethod(button.dataset.boundary);
});
$("#open-posterior").onclick = async () => {
  const dataset = state.datasets.find((d) => d.kind === "comparison");
  if (!dataset) { status("No posterior comparison dataset is available.", true); return; }
  $("#dataset").value = dataset.manifest;
  await navigateDataset(dataset.manifest);
  $("#comparison").scrollIntoView({ block: "start" });
};

function syncSliceControls() {
  for (const plane of Object.keys(state.index)) $(`#${plane}`).value = state.index[plane];
  drawSlices();
}

for (const plane of ["axial", "coronal", "sagittal"]) {
  $(`#${plane}-canvas`).onclick = (event) => {
    if (state.loading || state.manifest?.kind !== "tooth-detail") return;
    const canvas = event.currentTarget, box = canvas.getBoundingClientRect();
    const scale = Math.min(box.width / canvas.width, box.height / canvas.height);
    const left = box.left + (box.width - canvas.width * scale) / 2;
    const top = box.top + (box.height - canvas.height * scale) / 2;
    const u = Math.floor((event.clientX - left) / scale), v = Math.floor((event.clientY - top) / scale);
    if (u < 0 || v < 0 || u >= canvas.width || v >= canvas.height) return;
    const [z] = state.manifest.shape;
    if (plane === "axial") Object.assign(state.index, { sagittal: u, coronal: v });
    if (plane === "coronal") Object.assign(state.index, { sagittal: u, axial: z - 1 - v });
    if (plane === "sagittal") Object.assign(state.index, { coronal: u, axial: z - 1 - v });
    syncSliceControls();
  };
  $(`#${plane}-canvas`).onkeydown = (event) => {
    if (state.loading || state.manifest?.kind !== "tooth-detail" || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
    event.preventDefault();
    const horizontal = plane === "sagittal" ? "coronal" : "sagittal";
    const vertical = plane === "axial" ? "coronal" : "axial";
    const axis = event.key === "ArrowLeft" || event.key === "ArrowRight" ? horizontal : vertical;
    let delta = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : -1;
    if (axis === vertical && plane !== "axial") delta *= -1;
    state.index[axis] = Math.max(0, Math.min(+$(`#${axis}`).max, state.index[axis] + delta * (event.shiftKey ? 5 : 1)));
    syncSliceControls();
  };
}

addEventListener("popstate", (event) => {
  const saved = event.state?.view;
  const path = saved?.path || pathFromLocation();
  if (!path || (path === state.currentPath && !state.loading)) return;
  navigateDataset(path, { restore: saved, push: false });
});

async function init() {
  try { setupScene(); }
  catch (error) {
    renderer = null;
    state.renderError = error.message;
    $("#scene-title").textContent = `3D unavailable: ${error.message}`;
    $("#surface").setAttribute("aria-label", "3D rendering unavailable. Use source slices and method comparisons below.");
  }
  buildResearch();
  const index = await fetchChecked("/experiments/index.json");
  state.datasets = index.datasets;
  state.compute = index.compute;
  state.detailCompute = index.detail_compute;
  const overview = index.datasets.find((d) => d.kind === "overview");
  if (overview) {
    const catalog = await fetchChecked(`/experiments/${overview.manifest}`);
    state.catalog = catalog.candidates.filter((c) => c.detail_manifest).sort((a, b) => a.universal - b.universal);
  }
  $("#dataset").replaceChildren(...index.datasets.map((dataset) => new Option(dataset.name, dataset.manifest)));
  await navigateDataset(pathFromLocation(), { push: false, restore: history.state?.view });
}
init().catch(showLoadError);
