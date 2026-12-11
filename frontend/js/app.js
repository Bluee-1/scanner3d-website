import { initCamera, getCollectedFiles, clearFiles } from './camera.js';
import { initViewer, loadSTLModel, loadGLBModel } from './viewer.js?v=2';

// Otomatis pakai origin saat disajikan lewat backend/Colab Tunnel, atau override via ?api=https://...
function resolveApiBase() {
  const apiParam = new URLSearchParams(window.location.search).get('api');
  if (apiParam) {
    return apiParam.replace(/\/+$/, '');
  }
  const { protocol, hostname, port, origin } = window.location;
  if (protocol === 'http:' || protocol === 'https:') {
    const isLocalHost = hostname === 'localhost' || hostname === '127.0.0.1';
    if (isLocalHost && port && port !== '8000') {
      return 'http://localhost:8000';
    }
    return origin;
  }
  return 'http://localhost:8000';
}

const API_BASE = resolveApiBase();
const USE_MOCK = false;

const POLL_INTERVAL_MS = 3000;
const MAX_POLL_ATTEMPTS = 300; // ~15 menit (aman untuk inferensi CPU / preload pertama)

const captureSec = document.getElementById('capture-section');
const loadingSec = document.getElementById('loading-section');
const viewerSec = document.getElementById('viewer-section');
const statusText = document.getElementById('status-text');

let pollTimer = null;

initCamera();
initViewer(document.getElementById('three-container'));

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function buildFullUrl(pathOrUrl) {
  if (!pathOrUrl) return '';
  if (pathOrUrl.startsWith('http://') || pathOrUrl.startsWith('https://')) {
    return pathOrUrl;
  }
  const cleanBase = API_BASE.replace(/\/+$/, '');
  const cleanPath = pathOrUrl.startsWith('/') ? pathOrUrl : `/${pathOrUrl}`;
  return `${cleanBase}${cleanPath}`;
}

document.getElementById('btn-process').addEventListener('click', async () => {
  const files = getCollectedFiles();
  if (!files.length) return;

  stopPolling();
  captureSec.classList.add('hidden');
  loadingSec.classList.remove('hidden');
  statusText.textContent = 'Uploading photos to the server...';

  if (USE_MOCK) {
    setTimeout(() => {
      showResult('./assets/sample.stl', null);
    }, 1500);
    return;
  }

  try {
    const formData = new FormData();
    files.forEach((file) => formData.append('images', file));

    const postRes = await fetch(`${API_BASE.replace(/\/+$/, '')}/api/scan`, {
      method: 'POST',
      body: formData
    });

    if (!postRes.ok) {
      throw new Error(`POST /api/scan failed (HTTP ${postRes.status})`);
    }

    const postData = await postRes.json();
    const jobId = postData.job_id;
    if (!jobId) {
      throw new Error('The server response did not include a job_id');
    }

    statusText.textContent = `Processing 3D object (${jobId})...`;

    let attempts = 0;
    pollTimer = setInterval(async () => {
      attempts += 1;

      try {
        const statusRes = await fetch(`${API_BASE.replace(/\/+$/, '')}/api/scan/${encodeURIComponent(jobId)}`);
        if (!statusRes.ok) {
          throw new Error(`GET /api/scan/${jobId} failed (HTTP ${statusRes.status})`);
        }

        const data = await statusRes.json();

        if (data.status === 'processing' || data.status === 'queued' || data.status === 'pending') {
          statusText.textContent = data.message
            ? `${data.message} (${attempts * 3}s)`
            : `Processing your 3D model... (${attempts * 3}s)`;
          return;
        }

        if (data.status === 'completed' && data.files?.stl_url) {
          stopPolling();
          const stlUrl = buildFullUrl(data.files.stl_url);
          const glbUrl = data.files.glb_url ? buildFullUrl(data.files.glb_url) : null;
          const selectedFormat = document.querySelector('input[name="output-format"]:checked')?.value || 'stl';
          showResult(stlUrl, data.dimensions_mm, glbUrl, selectedFormat);
          return;
        }

        if (data.status === 'failed' || data.status === 'not_found') {
          stopPolling();
          const detail = data.error || data.message || data.status;
          console.error('Scan job failed:', data);
          alert(`Processing failed: ${detail}`);
          resetView();
          return;
        }

        if (attempts >= MAX_POLL_ATTEMPTS) {
          stopPolling();
          alert('Processing timed out. Check the backend server status and try again.');
          resetView();
        }
      } catch (pollErr) {
        stopPolling();
        alert(pollErr.message || 'Could not check the job status on the backend.');
        resetView();
      }
    }, POLL_INTERVAL_MS);
  } catch (err) {
    stopPolling();
    alert(err.message || 'Could not connect to the backend server.');
    resetView();
  }
});

function showResult(stlUrl, dimensionsMm, glbUrl = null, format = 'stl') {
  loadingSec.classList.add('hidden');
  viewerSec.classList.remove('hidden');

  const btnDownload = document.getElementById('btn-download-stl');
  const btnDownloadGlb = document.getElementById('btn-download-glb');

  if (format === 'glb' && glbUrl) {
    if (btnDownload) btnDownload.classList.add('hidden');
    if (btnDownloadGlb) {
      btnDownloadGlb.href = glbUrl;
      btnDownloadGlb.classList.remove('hidden');
    }
    loadGLBModel(glbUrl);
  } else {
    if (btnDownloadGlb) btnDownloadGlb.classList.add('hidden');
    if (btnDownload) {
      btnDownload.href = stlUrl;
      btnDownload.classList.remove('hidden');
    }
    loadSTLModel(stlUrl);
  }

  if (dimensionsMm && dimensionsMm.length != null && dimensionsMm.width != null && dimensionsMm.height != null) {
    const dimText = document.getElementById('model-dimensions');
    if (dimText) {
      dimText.textContent = `${dimensionsMm.length} × ${dimensionsMm.width} × ${dimensionsMm.height} mm`;
    }
  }
}

function resetView() {
  stopPolling();
  clearFiles();
  loadingSec.classList.add('hidden');
  viewerSec.classList.add('hidden');
  captureSec.classList.remove('hidden');
}

document.getElementById('btn-reset').addEventListener('click', resetView);