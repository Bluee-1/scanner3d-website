import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

let scene, camera, renderer, controls, currentMesh;
let ambientLight, keyLight, fillLight;
let isWireframe = false;
let isFlatLighting = true;
let defaultCameraPos = new THREE.Vector3(0, 80, 150);
let defaultTarget = new THREE.Vector3(0, 0, 0);

export function initViewer(container) {
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f172a);

  const width = container.clientWidth || 360;
  const height = container.clientHeight || 320;

  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 2000);
  camera.position.copy(defaultCameraPos);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(width, height);
  container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;

  ambientLight = new THREE.AmbientLight(0xffffff, 0.55);
  scene.add(ambientLight);

  keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
  keyLight.position.set(60, 100, 80);
  scene.add(keyLight);

  fillLight = new THREE.DirectionalLight(0x94a3b8, 0.6);
  fillLight.position.set(-60, -40, -60);
  scene.add(fillLight);

  applyLightingState();

  const gridHelper = new THREE.GridHelper(160, 16, 0x334155, 0x1e293b);
  scene.add(gridHelper);

  bindViewerControls();

  window.addEventListener('resize', () => {
    if (!container.clientWidth) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });

  const animate = () => {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };
  animate();
}

function applyLightingState() {
  if (ambientLight && keyLight && fillLight) {
    if (isFlatLighting) {
      ambientLight.intensity = 1.65;
      keyLight.intensity = 0.25;
      fillLight.intensity = 0.25;
    } else {
      ambientLight.intensity = 0.55;
      keyLight.intensity = 1.2;
      fillLight.intensity = 0.6;
    }
  }

  if (currentMesh) {
    currentMesh.traverse((child) => {
      if (!child.isMesh) return;
      if (child.userData.flatMaterial && child.userData.shadedMaterial) {
        child.material = isFlatLighting ? child.userData.flatMaterial : child.userData.shadedMaterial;
      }
      if (child.material) {
        child.material.wireframe = isWireframe;
      }
    });
  }

  const btnLighting = document.getElementById('btn-toggle-lighting');
  if (btnLighting) {
    btnLighting.textContent = isFlatLighting ? 'Light: Full' : 'Light: Shaded';
    btnLighting.setAttribute('aria-pressed', String(isFlatLighting));
  }
}

function bindViewerControls() {
  const btnResetCam = document.getElementById('btn-reset-camera');
  const btnWireframe = document.getElementById('btn-toggle-wireframe');
  const btnLighting = document.getElementById('btn-toggle-lighting');

  if (btnResetCam) {
    btnResetCam.addEventListener('click', () => {
      camera.position.copy(defaultCameraPos);
      controls.target.copy(defaultTarget);
      controls.update();
    });
  }

  if (btnWireframe) {
    btnWireframe.addEventListener('click', () => {
      isWireframe = !isWireframe;
      if (currentMesh) {
        currentMesh.traverse((child) => {
          if (child.isMesh && child.material) {
            child.material.wireframe = isWireframe;
          }
        });
      }
      btnWireframe.textContent = isWireframe ? 'Wireframe: ON' : 'Wireframe: OFF';
    });
  }

  if (btnLighting) {
    btnLighting.addEventListener('click', () => {
      isFlatLighting = !isFlatLighting;
      applyLightingState();
      const hint = document.getElementById('lighting-hint');
      if (hint) hint.classList.add('hidden');
    });
  }

  const btnDismissHint = document.getElementById('btn-dismiss-lighting-hint');
  if (btnDismissHint) {
    btnDismissHint.addEventListener('click', () => {
      const hint = document.getElementById('lighting-hint');
      if (hint) hint.classList.add('hidden');
    });
  }
}

export function loadSTLModel(url) {
  const loader = new STLLoader();

  loader.load(
    url,
    (geometry) => {
      if (!geometry || !geometry.attributes || !geometry.attributes.position || geometry.attributes.position.count === 0) {
        useFallbackGeometry();
        return;
      }
      applyGeometryToScene(geometry);
    },
    undefined,
    () => useFallbackGeometry()
  );
}

export function loadGLBModel(url) {
  const loader = new GLTFLoader();

  loader.load(
    url,
    (gltf) => {
      if (!gltf || !gltf.scene) {
        useFallbackGeometry();
        return;
      }
      if (currentMesh) scene.remove(currentMesh);

      const model = gltf.scene;
      model.traverse((child) => {
        if (child.isMesh && child.material) {
          const hasVertexColors = Boolean(child.geometry?.attributes?.color);
          if (hasVertexColors) {
            child.material.vertexColors = true;
            child.material.needsUpdate = true;
          }
          child.userData.shadedMaterial = child.material;
          child.userData.flatMaterial = new THREE.MeshBasicMaterial({
            color: hasVertexColors ? 0xffffff : (child.material.color?.clone() ?? 0xffffff),
            vertexColors: hasVertexColors,
            map: child.material.map || null,
            wireframe: isWireframe
          });
          child.material = isFlatLighting ? child.userData.flatMaterial : child.userData.shadedMaterial;
          child.material.wireframe = isWireframe;
        }
      });

      const box = new THREE.Box3().setFromObject(model);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);

      model.position.set(-center.x, -box.min.y, -center.z);
      currentMesh = model;
      scene.add(currentMesh);

      const dimText = document.getElementById('model-dimensions');
      if (dimText) {
        dimText.textContent = `${size.x.toFixed(1)} × ${size.z.toFixed(1)} × ${size.y.toFixed(1)} mm`;
      }

      const maxDim = Math.max(size.x, size.y, size.z) || 50;
      camera.position.set(maxDim * 1.35, maxDim * 0.95, maxDim * 1.35);
      controls.target.set(0, size.y / 2, 0);
      controls.update();
    },
    undefined,
    () => useFallbackGeometry()
  );
}

function useFallbackGeometry() {
  const fallbackGeo = new THREE.TorusKnotGeometry(22, 7, 100, 16);
  applyGeometryToScene(fallbackGeo);
}

function applyGeometryToScene(geometry) {
  if (currentMesh) scene.remove(currentMesh);

  geometry.deleteAttribute('normal');
  geometry = mergeVertices(geometry);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();

  const box = geometry.boundingBox;
  const size = new THREE.Vector3();
  box.getSize(size);

  geometry.center();
  geometry.translate(0, size.y / 2, 0);

  const material = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    roughness: 0.35,
    metalness: 0.1,
    wireframe: isWireframe
  });

  currentMesh = new THREE.Mesh(geometry, material);
  scene.add(currentMesh);

  const dimText = document.getElementById('model-dimensions');
  if (dimText) {
    dimText.textContent = `${size.x.toFixed(1)} × ${size.z.toFixed(1)} × ${size.y.toFixed(1)} mm`;
  }

  const maxDim = Math.max(size.x, size.y, size.z) || 50;
  const fitDistance = maxDim * 2.2;

  defaultCameraPos = new THREE.Vector3(fitDistance * 0.7, fitDistance * 0.6, fitDistance);
  defaultTarget = new THREE.Vector3(0, size.y / 2, 0);

  camera.position.copy(defaultCameraPos);
  controls.target.copy(defaultTarget);
  controls.update();
}