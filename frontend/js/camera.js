// Photo input: (+) menu, on-demand camera, gallery picker and drag & drop.
// Every source (camera, gallery, drop) ends up in the same `collectedFiles` queue.

let collectedFiles = [];
const MAX_FILES = 8;

// Mirrors the backend (ALLOWED_EXTENSIONS in backend/main.py)
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp'];
const ALLOWED_MIME = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];

const ANGLE_GUIDES = [
  'Angle 1/8: Front view',
  'Angle 2/8: Front-right (45°)',
  'Angle 3/8: Right side (90°)',
  'Angle 4/8: Back-right (135°)',
  'Angle 5/8: Back view (180°)',
  'Angle 6/8: Back-left (225°)',
  'Angle 7/8: Left side (270°)',
  'Angle 8/8: Top / Detail view'
];

const DEFAULT_CAMERA_WARNING =
  'The camera is unavailable. Use HTTPS (for example a Cloudflare Tunnel) or choose photos with Choose from Gallery.';

const $ = (id) => document.getElementById(id);

let stream = null;
let cameraOpen = false;
let cameraReady = false;
let cameraRequestId = 0; // invalidates a getUserMedia() request that was closed before it resolved
let noticeTimer = null;
let thumbUrls = [];

/* ------------------------------------------------------------------ */
/* Init                                                               */
/* ------------------------------------------------------------------ */

export function initCamera() {
  const frame = $('capture-frame');
  const btnAdd = $('btn-add');
  const menu = $('add-menu');
  const menuCamera = $('menu-camera');
  const menuGallery = $('menu-gallery');
  const fileUpload = $('file-upload');
  const btnSnap = $('btn-snap');
  const btnClose = $('btn-close-camera');

  // --- (+) menu -------------------------------------------------------
  btnAdd.addEventListener('click', () => (isMenuOpen() ? closeMenu() : openMenu()));

  menuCamera.addEventListener('click', () => {
    closeMenu();
    openCamera();
  });

  menuGallery.addEventListener('click', () => {
    closeMenu();
    fileUpload.click();
  });

  menu.addEventListener('keydown', (e) => {
    const items = Array.from(menu.querySelectorAll('[role="menuitem"]'));
    const i = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    if (e.key === 'Tab') closeMenu();
  });

  document.addEventListener('pointerdown', (e) => {
    if (isMenuOpen() && !e.target.closest('.add-wrap')) closeMenu();
  });

  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (isMenuOpen()) { closeMenu(); btnAdd.focus(); }
    else if (cameraOpen) closeCamera();
  });

  // --- Camera ---------------------------------------------------------
  btnClose.addEventListener('click', closeCamera);
  btnSnap.addEventListener('click', takePhoto);

  // Stop the camera when leaving the page or starting the processing step
  window.addEventListener('pagehide', stopStream);
  $('btn-process').addEventListener('click', closeCamera);

  // --- Gallery --------------------------------------------------------
  fileUpload.addEventListener('change', (e) => {
    addFiles(Array.from(e.target.files));
    fileUpload.value = '';
  });

  // --- Drag & drop ----------------------------------------------------
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');

  frame.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth += 1;
    setDragState(true);
  });

  frame.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = collectedFiles.length >= MAX_FILES ? 'none' : 'copy';
  });

  frame.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) setDragState(false);
  });

  frame.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    setDragState(false);
    closeMenu();
    addFiles(Array.from(e.dataTransfer.files));
  });

  // Dropping a file outside the dropzone must not make the browser open it
  ['dragover', 'drop'].forEach((type) =>
    window.addEventListener(type, (e) => {
      if (hasFiles(e) && !e.target.closest('#capture-frame')) e.preventDefault();
    })
  );
  window.addEventListener('dragend', () => { dragDepth = 0; setDragState(false); });

  renderThumbnails();
}

/* ------------------------------------------------------------------ */
/* (+) menu                                                           */
/* ------------------------------------------------------------------ */

function isMenuOpen() {
  return !$('add-menu').classList.contains('hidden');
}

function openMenu() {
  if (collectedFiles.length >= MAX_FILES) return;
  $('add-menu').classList.remove('hidden');
  $('btn-add').setAttribute('aria-expanded', 'true');
  $('menu-camera').focus({ preventScroll: true });
}

function closeMenu() {
  $('add-menu').classList.add('hidden');
  $('btn-add').setAttribute('aria-expanded', 'false');
}

/* ------------------------------------------------------------------ */
/* Camera (only runs after the user chooses "Open Camera")            */
/* ------------------------------------------------------------------ */

async function openCamera() {
  if (cameraOpen) return;
  cameraOpen = true;
  cameraReady = false;
  const requestId = ++cameraRequestId;

  const video = $('camera-feed');
  $('capture-frame').dataset.state = 'camera';
  $('dropzone').classList.add('hidden');
  $('camera-view').classList.remove('hidden');
  $('camera-warning').classList.add('hidden');
  $('camera-loading').classList.remove('hidden');
  syncControls();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCameraWarning(DEFAULT_CAMERA_WARNING);
    return;
  }

  try {
    const newStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 1280 }
      },
      audio: false
    });

    // The user closed the camera while the permission prompt was open
    if (requestId !== cameraRequestId || !cameraOpen) {
      newStream.getTracks().forEach((t) => t.stop());
      return;
    }

    stream = newStream;
    video.srcObject = stream;
    try { await video.play(); } catch (_) { /* autoplay attribute covers it */ }
    cameraReady = true;
    $('camera-loading').classList.add('hidden');
    syncControls();
  } catch (err) {
    if (requestId !== cameraRequestId) return;
    const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
    showCameraWarning(
      denied
        ? 'Camera access was blocked. Allow camera permission in your browser settings, or use Choose from Gallery.'
        : DEFAULT_CAMERA_WARNING
    );
  }
}

function showCameraWarning(message) {
  const warning = $('camera-warning');
  warning.textContent = message;
  warning.classList.remove('hidden');
  $('camera-loading').classList.add('hidden');
  cameraReady = false;
  syncControls();
}

function stopStream() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  const video = $('camera-feed');
  if (video) video.srcObject = null;
}

export function closeCamera() {
  cameraRequestId += 1; // cancel any pending getUserMedia()
  stopStream();
  cameraOpen = false;
  cameraReady = false;

  const frame = $('capture-frame');
  if (!frame) return;
  frame.dataset.state = 'idle';
  $('camera-view').classList.add('hidden');
  $('camera-warning').classList.add('hidden');
  $('dropzone').classList.remove('hidden');
  syncControls();
}

function takePhoto() {
  const video = $('camera-feed');
  if (!cameraReady || !video.videoWidth || collectedFiles.length >= MAX_FILES) return;

  const canvas = $('snapshot-canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);

  const flash = $('camera-flash');
  flash.classList.remove('go');
  void flash.offsetWidth; // restart the animation
  flash.classList.add('go');

  canvas.toBlob(
    (blob) => {
      if (!blob) return;
      const file = new File([blob], `scan_${Date.now()}.jpg`, { type: 'image/jpeg' });
      addFiles([file]);
    },
    'image/jpeg',
    0.9
  );
}

/* ------------------------------------------------------------------ */
/* Drag state                                                         */
/* ------------------------------------------------------------------ */

function setDragState(active) {
  const frame = $('capture-frame');
  const full = collectedFiles.length >= MAX_FILES;
  frame.classList.toggle('is-dragover', active);
  frame.classList.toggle('is-full', active && full);
  $('drop-overlay-text').textContent = full ? `Limit reached (${MAX_FILES}/${MAX_FILES} photos)` : 'Drop to add photos';
}

/* ------------------------------------------------------------------ */
/* Queue (shared by camera, gallery and drag & drop)                  */
/* ------------------------------------------------------------------ */

function isAllowedImage(file) {
  const name = (file.name || '').toLowerCase();
  const ext = name.includes('.') ? name.slice(name.lastIndexOf('.')) : '';
  if (ALLOWED_EXTENSIONS.includes(ext)) return true;
  return ALLOWED_MIME.includes((file.type || '').toLowerCase());
}

const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;

function addFiles(newFiles) {
  if (!newFiles.length) return;

  let wrongType = 0;
  let duplicates = 0;
  let overLimit = 0;
  const seen = new Set(collectedFiles.map(fileKey));
  const accepted = [];

  for (const file of newFiles) {
    if (!isAllowedImage(file)) { wrongType += 1; continue; }
    if (seen.has(fileKey(file))) { duplicates += 1; continue; }
    if (collectedFiles.length + accepted.length >= MAX_FILES) { overLimit += 1; continue; }
    seen.add(fileKey(file));
    accepted.push(file);
  }

  if (accepted.length) {
    collectedFiles = [...collectedFiles, ...accepted];
    renderThumbnails();
  }

  const plural = (n) => (n === 1 ? '1 file' : `${n} files`);
  const messages = [];
  if (wrongType) messages.push(`${plural(wrongType)} skipped: only JPG, PNG, WebP or BMP images are supported.`);
  if (overLimit) messages.push(`Limit reached: a maximum of ${MAX_FILES} photos is allowed (${plural(overLimit)} skipped).`);
  if (duplicates) messages.push(`${plural(duplicates)} skipped: already added.`);
  showNotice(messages.join(' '));
}

function removeFile(index) {
  collectedFiles.splice(index, 1);
  showNotice('');
  renderThumbnails();
}

function showNotice(text) {
  const el = $('photo-notice');
  if (!el) return;
  clearTimeout(noticeTimer);
  el.textContent = text;
  if (text) noticeTimer = setTimeout(() => { el.textContent = ''; }, 6000);
}

/* ------------------------------------------------------------------ */
/* UI sync                                                            */
/* ------------------------------------------------------------------ */

function updateAngleHint() {
  const hintEl = $('angle-hint');
  if (!hintEl) return;

  if (collectedFiles.length >= MAX_FILES) {
    hintEl.textContent = `Limit reached (${MAX_FILES}/${MAX_FILES} photos ready to process)`;
    return;
  }

  hintEl.textContent = ANGLE_GUIDES[collectedFiles.length];
}

// Enables / disables the controls that depend on the photo count or camera state
function syncControls() {
  const full = collectedFiles.length >= MAX_FILES;

  const btnAdd = $('btn-add');
  if (btnAdd) btnAdd.disabled = full;
  if (full) closeMenu();

  const btnSnap = $('btn-snap');
  if (btnSnap) btnSnap.disabled = full || !cameraReady;

  const sub = $('dz-sub');
  if (sub) {
    sub.textContent = full
      ? `You have ${MAX_FILES} of ${MAX_FILES} photos. Remove one to add another.`
      : 'Drag & drop images here, or tap +';
  }
}

function renderThumbnails() {
  const grid = $('preview-grid');
  const counter = $('photo-counter');
  const btnProcess = $('btn-process');

  thumbUrls.forEach((u) => URL.revokeObjectURL(u));
  thumbUrls = [];

  grid.innerHTML = '';
  counter.textContent = `${collectedFiles.length} / ${MAX_FILES}`;
  updateAngleHint();

  collectedFiles.forEach((file, index) => {
    const wrapper = document.createElement('div');

    const img = document.createElement('img');
    const url = URL.createObjectURL(file);
    thumbUrls.push(url);
    img.src = url;
    img.alt = `Photo ${index + 1}`;

    const btnDel = document.createElement('button');
    btnDel.type = 'button';
    btnDel.textContent = '×';
    btnDel.setAttribute('aria-label', `Remove photo ${index + 1}`);
    btnDel.addEventListener('click', () => removeFile(index));

    wrapper.appendChild(img);
    wrapper.appendChild(btnDel);
    grid.appendChild(wrapper);
  });

  btnProcess.disabled = collectedFiles.length === 0;
  syncControls();
}

export function getCollectedFiles() {
  return collectedFiles;
}

export function clearFiles() {
  collectedFiles = [];
  showNotice('');
  renderThumbnails();
}
