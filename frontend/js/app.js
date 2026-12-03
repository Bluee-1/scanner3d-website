import { initCamera, getCollectedFiles, clearFiles } from './camera.js';
import { initViewer, loadSTLModel } from './viewer.js';

// Ganti ke URL backend Abror saat uji koneksi (contoh: 'http://localhost:8000' atau 'https://xxxx.trycloudflare.com')
const API_BASE = 'http://localhost:8000';
const USE_MOCK = false;

const POLL_INTERVAL_MS = 3000;
const MAX_POLL_ATTEMPTS = 40; // ~2 menit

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
  statusText.textContent = 'Mengunggah foto ke server...';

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
      throw new Error(`POST /api/scan gagal (HTTP ${postRes.status})`);
    }

    const postData = await postRes.json();
    const jobId = postData.job_id;
    if (!jobId) {
      throw new Error('Respons server tidak menyertakan job_id');
    }

    statusText.textContent = `Memproses objek 3D (${jobId})...`;

    let attempts = 0;
    pollTimer = setInterval(async () => {
      attempts += 1;

      try {
        const statusRes = await fetch(`${API_BASE.replace(/\/+$/, '')}/api/scan/${encodeURIComponent(jobId)}`);
        if (!statusRes.ok) {
          throw new Error(`GET /api/scan/${jobId} gagal (HTTP ${statusRes.status})`);
        }

        const data = await statusRes.json();

        if (data.status === 'processing' || data.status === 'queued' || data.status === 'pending') {
          statusText.textContent = `Sedang memproses model 3D... (${attempts * 3} detik)`;
          return;
        }

        if (data.status === 'completed' && data.files?.stl_url) {
          stopPolling();
          const stlUrl = buildFullUrl(data.files.stl_url);
          showResult(stlUrl, data.dimensions_mm);
          return;
        }

        if (data.status === 'failed' || data.status === 'not_found') {
          stopPolling();
          alert(`Proses gagal (${data.status}). Silakan coba ulang.`);
          resetView();
          return;
        }

        if (attempts >= MAX_POLL_ATTEMPTS) {
          stopPolling();
          alert('Waktu pemrosesan habis. Cek status server backend lalu coba lagi.');
          resetView();
        }
      } catch (pollErr) {
        stopPolling();
        alert(pollErr.message || 'Gagal mengecek status job ke backend.');
        resetView();
      }
    }, POLL_INTERVAL_MS);
  } catch (err) {
    stopPolling();
    alert(err.message || 'Tidak dapat terhubung ke server backend.');
    resetView();
  }
});

function showResult(stlUrl, dimensionsMm) {
  loadingSec.classList.add('hidden');
  viewerSec.classList.remove('hidden');

  const btnDownload = document.getElementById('btn-download-stl');
  if (btnDownload) {
    btnDownload.href = stlUrl;
  }

  loadSTLModel(stlUrl);

  if (dimensionsMm && dimensionsMm.x != null && dimensionsMm.y != null && dimensionsMm.z != null) {
    const dimText = document.getElementById('model-dimensions');
    if (dimText) {
      dimText.textContent = `${dimensionsMm.x} × ${dimensionsMm.y} × ${dimensionsMm.z} mm`;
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