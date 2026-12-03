let collectedFiles = [];
const MAX_FILES = 4;
const ANGLE_GUIDES = [
  'Sudut 1/4: Tampak Depan',
  'Sudut 2/4: Samping Kanan',
  'Sudut 3/4: Samping Kiri / Belakang',
  'Sudut 4/4: Tampak Atas / Detail'
];

export async function initCamera() {
  const video = document.getElementById('camera-feed');
  const warning = document.getElementById('camera-warning');
  const guide = document.getElementById('framing-guide');
  const canvas = document.getElementById('snapshot-canvas');
  const btnSnap = document.getElementById('btn-snap');
  const fileUpload = document.getElementById('file-upload');

  updateAngleHint();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 1280 }
      },
      audio: false
    });
    video.srcObject = stream;
  } catch (err) {
    if (guide) guide.classList.add('hidden');
    warning.classList.remove('hidden');
    btnSnap.disabled = true;
    btnSnap.classList.add('opacity-50', 'cursor-not-allowed');
  }

  btnSnap.addEventListener('click', () => {
    if (!video.videoWidth || collectedFiles.length >= MAX_FILES) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `scan_${Date.now()}.jpg`, { type: 'image/jpeg' });
      addFiles([file]);
    }, 'image/jpeg', 0.9);
  });

  fileUpload.addEventListener('change', (e) => {
    const files = Array.from(e.target.files);
    addFiles(files);
    fileUpload.value = '';
  });
}

function updateAngleHint() {
  const hintEl = document.getElementById('angle-hint');
  if (!hintEl) return;

  if (collectedFiles.length >= MAX_FILES) {
    hintEl.textContent = 'Kuota penuh (4/4 foto siap diproses)';
    return;
  }

  hintEl.textContent = ANGLE_GUIDES[collectedFiles.length];
}

function addFiles(newFiles) {
  const remaining = MAX_FILES - collectedFiles.length;
  if (remaining <= 0) return;

  collectedFiles = [...collectedFiles, ...newFiles.slice(0, remaining)];
  renderThumbnails();
}

function removeFile(index) {
  collectedFiles.splice(index, 1);
  renderThumbnails();
}

function renderThumbnails() {
  const grid = document.getElementById('preview-grid');
  const counter = document.getElementById('photo-counter');
  const btnProcess = document.getElementById('btn-process');

  grid.innerHTML = '';
  counter.textContent = `${collectedFiles.length} / ${MAX_FILES}`;
  updateAngleHint();

  collectedFiles.forEach((file, index) => {
    const wrapper = document.createElement('div');
    wrapper.className = 'relative aspect-square';

    const img = document.createElement('img');
    img.src = URL.createObjectURL(file);
    img.className = 'w-full h-full object-cover rounded-lg border border-slate-700';

    const btnDel = document.createElement('button');
    btnDel.type = 'button';
    btnDel.textContent = '×';
    btnDel.className = 'absolute -top-1.5 -right-1.5 w-5 h-5 bg-rose-600 text-white rounded-full text-xs font-bold flex items-center justify-center shadow';
    btnDel.addEventListener('click', () => removeFile(index));

    wrapper.appendChild(img);
    wrapper.appendChild(btnDel);
    grid.appendChild(wrapper);
  });

  btnProcess.disabled = collectedFiles.length === 0;
}

export function getCollectedFiles() {
  return collectedFiles;
}

export function clearFiles() {
  collectedFiles = [];
  renderThumbnails();
}