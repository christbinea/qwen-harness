import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Box, Grid3X3, RotateCcw, RotateCw } from 'lucide-react';
import { fetchBinaryArrayBuffer } from '../api';

export type ViewerShadingMode = 'pbr' | 'clay' | 'wire';

export interface ViewerMeshStats {
  vertices: number;
  triangles: number;
}

interface Model3DViewerProps {
  modelUrl: string | null;
  filename?: string;
  className?: string;
  onStatsLoaded?: (stats: ViewerMeshStats) => void;
}

function disposeObject3D(root: THREE.Object3D) {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry?.dispose();
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (!m) continue;
        for (const val of Object.values(m)) {
          if (val instanceof THREE.Texture) {
            val.dispose();
          }
        }
        m.dispose();
      }
    }
  });
}

function countMeshStats(root: THREE.Object3D): ViewerMeshStats {
  let vertices = 0;
  let triangles = 0;
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry) {
      const pos = obj.geometry.getAttribute('position');
      if (pos) vertices += pos.count;
      const idx = obj.geometry.getIndex();
      if (idx) triangles += Math.floor(idx.count / 3);
      else if (pos) triangles += Math.floor(pos.count / 3);
    }
  });
  return { vertices, triangles };
}

export function Model3DViewer({ modelUrl, filename, className = '', onStatsLoaded }: Model3DViewerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [shading, setShading] = useState<ViewerShadingMode>('pbr');
  const [autoRotate, setAutoRotate] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<ViewerMeshStats | null>(null);

  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const modelRootRef = useRef<THREE.Object3D | null>(null);
  const originalMatsRef = useRef<Map<THREE.Mesh, THREE.Material | THREE.Material[]>>(new Map());
  const clayMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const wireMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const resetCamFnRef = useRef<(() => void) | null>(null);

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    const camera = new THREE.PerspectiveCamera(38, width / height, 0.01, 100);
    camera.position.set(2.1, 1.55, 2.4);
    cameraRef.current = camera;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch {
      setError('WebGL is unavailable in this browser.');
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    roomEnv.dispose();
    pmrem.dispose();

    const hemi = new THREE.HemisphereLight(0xf4f4f5, 0x27272a, 0.85);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(3.5, 5.2, 4.0);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    scene.add(key);

    const rim = new THREE.DirectionalLight(0xd4d4d8, 0.9);
    rim.position.set(-4.0, 2.5, -3.5);
    scene.add(rim);

    const grid = new THREE.GridHelper(6, 24, 0x52525b, 0x27272a);
    grid.position.y = 0;
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
    for (const gm of gridMats) {
      gm.transparent = true;
      gm.opacity = 0.45;
    }
    scene.add(grid);
    gridRef.current = grid;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.4;
    controls.target.set(0, 0.55, 0);
    controls.minDistance = 0.5;
    controls.maxDistance = 12;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.update();
    controlsRef.current = controls;

    clayMatRef.current = new THREE.MeshStandardMaterial({
      color: 0xd4d4d8,
      roughness: 0.72,
      metalness: 0.04,
    });
    wireMatRef.current = new THREE.MeshBasicMaterial({
      color: 0xf4f4f5,
      wireframe: true,
      transparent: true,
      opacity: 0.78,
    });

    resetCamFnRef.current = () => {
      camera.position.set(2.1, 1.55, 2.4);
      controls.target.set(0, 0.55, 0);
      controls.update();
    };

    const resizeObs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(Math.floor(entry.contentRect.width), 1);
        const h = Math.max(Math.floor(entry.contentRect.height), 1);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObs.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObs.disconnect();
      controls.dispose();
      if (modelRootRef.current) {
        scene.remove(modelRootRef.current);
        disposeObject3D(modelRootRef.current);
        modelRootRef.current = null;
      }
      originalMatsRef.current.clear();
      clayMatRef.current?.dispose();
      wireMatRef.current?.dispose();
      envTarget.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      rendererRef.current = null;
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      gridRef.current = null;
    };
  }, []);

  // Sync grid & autoRotate toggles
  useEffect(() => {
    if (gridRef.current) gridRef.current.visible = showGrid;
  }, [showGrid]);

  useEffect(() => {
    if (controlsRef.current) controlsRef.current.autoRotate = autoRotate;
  }, [autoRotate]);

  // Apply shading mode
  useEffect(() => {
    const root = modelRootRef.current;
    if (!root) return;
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        if (shading === 'clay' && clayMatRef.current) {
          obj.material = clayMatRef.current;
        } else if (shading === 'wire' && wireMatRef.current) {
          obj.material = wireMatRef.current;
        } else {
          const orig = originalMatsRef.current.get(obj);
          if (orig) obj.material = orig;
        }
      }
    });
  }, [shading]);

  // Load GLB when modelUrl changes
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    if (modelRootRef.current) {
      scene.remove(modelRootRef.current);
      disposeObject3D(modelRootRef.current);
      modelRootRef.current = null;
      originalMatsRef.current.clear();
    }
    setStats(null);
    setError(null);

    if (!modelUrl) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    setLoading(true);

    void (async () => {
      try {
        const buffer = await fetchBinaryArrayBuffer(modelUrl, controller.signal);
        if (controller.signal.aborted) return;

        const loader = new GLTFLoader();
        await new Promise<void>((resolve, reject) => {
          loader.parse(
            buffer,
            '',
            (gltf) => {
              if (controller.signal.aborted) {
                disposeObject3D(gltf.scene);
                resolve();
                return;
              }
              const root = gltf.scene;
              const box = new THREE.Box3().setFromObject(root);
              const size = new THREE.Vector3();
              const center = new THREE.Vector3();
              box.getSize(size);
              box.getCenter(center);

              const maxDim = Math.max(size.x, size.y, size.z, 0.001);
              const scale = 1.45 / maxDim;
              root.scale.setScalar(scale);

              // Recompute box after scale so bottom sits neatly on y = 0
              root.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);

              originalMatsRef.current.clear();
              root.traverse((obj) => {
                if (obj instanceof THREE.Mesh) {
                  obj.castShadow = true;
                  obj.receiveShadow = true;
                  originalMatsRef.current.set(obj, obj.material);
                  if (shading === 'clay' && clayMatRef.current) {
                    obj.material = clayMatRef.current;
                  } else if (shading === 'wire' && wireMatRef.current) {
                    obj.material = wireMatRef.current;
                  }
                }
              });

              const meshStats = countMeshStats(root);
              scene.add(root);
              modelRootRef.current = root;
              setStats(meshStats);
              onStatsLoaded?.(meshStats);

              if (cameraRef.current && controlsRef.current) {
                const fittedHeight = Math.max(0.45, size.y * scale * 0.52);
                controlsRef.current.target.set(0, fittedHeight, 0);
                cameraRef.current.position.set(2.05, fittedHeight + 0.95, 2.35);
                controlsRef.current.update();
              }
              resolve();
            },
            (err) => reject(err instanceof Error ? err : new Error(String(err))),
          );
        });
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Unable to load GLB model.');
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    })();

    return () => {
      controller.abort();
    };
    // Intentionally exclude `shading` so toggling shading doesn't refetch the GLB
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelUrl]);

  return (
    <div
      className={`relative w-full h-[380px] sm:h-[460px] overflow-hidden select-none ${className}`}
      style={{
        backgroundColor: 'var(--surface-inset)',
        border: '1px solid var(--line)',
        borderRadius: 'var(--r-md)',
      }}
    >
      <div ref={containerRef} className="w-full h-full" />

      {/* Empty state */}
      {!modelUrl && !loading && !error && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center p-6 gap-2">
          <Box size={26} style={{ color: 'var(--muted)' }} />
          <p className="text-[14px] font-medium m-0" style={{ color: 'var(--ink)' }}>
            3D viewport ready
          </p>
          <p className="text-[12.5px] m-0 max-w-[300px]" style={{ color: 'var(--muted)' }}>
            Upload an image or send one from Image Studio to generate a textured PBR GLB asset with TRELLIS.2-4B.
          </p>
        </div>
      )}

      {/* Loading overlay */}
      {loading && (
        <div
          className="absolute inset-0 flex flex-col items-center justify-center gap-2"
          style={{ backgroundColor: 'rgba(9, 9, 11, 0.72)' }}
        >
          <div className="w-5 h-5 border-2 border-t-transparent rounded-full animate-spin" style={{ borderColor: 'var(--ink)', borderTopColor: 'transparent' }} />
          <span className="text-[12.5px] font-mono-code" style={{ color: 'var(--ink)' }}>
            Loading {filename || 'GLB mesh'}...
          </span>
        </div>
      )}

      {/* Error overlay */}
      {error && (
        <div
          className="absolute inset-0 flex items-center justify-center p-6"
          style={{ backgroundColor: 'rgba(9, 9, 11, 0.85)' }}
        >
          <div
            className="max-w-[360px] p-4 text-[12.5px] text-center space-y-1.5"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line-strong)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--status-err)',
            }}
          >
            <div className="font-medium" style={{ color: 'var(--ink)' }}>Viewport error</div>
            <div>{error}</div>
          </div>
        </div>
      )}

      {/* Top-left shading controls */}
      <div
        className="absolute top-2.5 left-2.5 flex items-center gap-0.5 p-0.5"
        style={{
          backgroundColor: 'color-mix(in oklab, var(--surface) 88%, transparent)',
          border: '1px solid var(--line)',
          borderRadius: 'var(--r-sm)',
        }}
      >
        {(
          [
            { id: 'pbr', label: 'PBR' },
            { id: 'clay', label: 'Clay' },
            { id: 'wire', label: 'Wire' },
          ] as const
        ).map((m) => {
          const active = shading === m.id;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => setShading(m.id)}
              className="px-2 py-1 text-[11.5px] font-mono-code cursor-pointer transition-colors"
              style={{
                backgroundColor: active ? 'var(--action)' : 'transparent',
                color: active ? 'var(--action-ink)' : 'var(--muted)',
                borderRadius: '3px',
              }}
            >
              {m.label}
            </button>
          );
        })}
      </div>

      {/* Top-right viewport utilities */}
      <div className="absolute top-2.5 right-2.5 flex items-center gap-1">
        <button
          type="button"
          onClick={() => setAutoRotate((v) => !v)}
          className="btn-secondary !py-1 !px-2 !text-[11.5px]"
          title={autoRotate ? 'Pause turntable spin' : 'Enable turntable spin'}
          aria-pressed={autoRotate}
        >
          <RotateCw size={12} />
          Spin
        </button>
        <button
          type="button"
          onClick={() => setShowGrid((v) => !v)}
          className="btn-secondary !py-1 !px-2 !text-[11.5px]"
          title={showGrid ? 'Hide floor grid' : 'Show floor grid'}
          aria-pressed={showGrid}
        >
          <Grid3X3 size={12} />
          Grid
        </button>
        <button
          type="button"
          onClick={() => resetCamFnRef.current?.()}
          className="btn-secondary !py-1 !px-2 !text-[11.5px]"
          title="Reset camera view"
          aria-label="Reset camera view"
        >
          <RotateCcw size={12} />
        </button>
      </div>

      {/* Bottom telemetry bar */}
      {stats && (
        <div
          className="pointer-events-none absolute bottom-2.5 left-2.5 px-2 py-1 text-[11px] font-mono-code tabular-nums flex items-center gap-2.5"
          style={{
            backgroundColor: 'color-mix(in oklab, var(--surface) 84%, transparent)',
            border: '1px solid var(--line)',
            borderRadius: 'var(--r-sm)',
            color: 'var(--muted)',
          }}
        >
          <span>{stats.vertices.toLocaleString()} verts</span>
          <span>·</span>
          <span>{stats.triangles.toLocaleString()} tris</span>
          <span className="hidden sm:inline">· Drag to orbit · Scroll to zoom</span>
        </div>
      )}
    </div>
  );
}
