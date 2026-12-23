import { useEffect, useRef, useState, type DragEvent } from 'react';
import {
  Box,
  ChevronDown,
  ChevronUp,
  Dices,
  Download,
  Image as ImageIcon,
  MessageSquare,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  FileTreeNode,
  Generated3DModelItem,
  GeneratedImageItem,
  GpuStatus,
  MessageAttachment,
  TrellisPipelineType,
} from '../types';
import { delete3DModel, get3DJob, getRawFileUrl, list3DJobs, submit3DJob } from '../api';
import { collectImageFiles } from '../utils';
import { Model3DViewer, type ViewerMeshStats } from './Model3DViewer';

interface Studio3DViewProps {
  models: Generated3DModelItem[];
  gallery: GeneratedImageItem[];
  fileTree: FileTreeNode[];
  gpuStatus: GpuStatus | null;
  initialSource?: { path: string; url: string } | null;
  onClearInitialSource: () => void;
  onModelCreated: (model: Generated3DModelItem) => void;
  onModelDeleted: (modelId: string) => void;
  onRefreshModels: () => void;
  onAttachToHarness: (att: MessageAttachment) => void;
  onOpenCompute: () => void;
}

const RES_PRESETS: Array<{ id: TrellisPipelineType; label: string; desc: string }> = [
  { id: '512', label: '512³ Fast', desc: 'T4 / quick draft' },
  { id: '1024_cascade', label: '1024³ Balanced', desc: 'L4 default' },
  { id: '1536_cascade', label: '1536³ Ultra', desc: 'High detail' },
];

const TEX_SIZES = [1024, 2048, 4096] as const;
const DECIMATION_TARGETS = [
  { value: 100000, label: '100k' },
  { value: 300000, label: '300k' },
  { value: 500000, label: '500k' },
  { value: 1000000, label: '1M' },
] as const;

const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued for Colab GPU...',
  submitting_to_colab: 'Sending image to Colab...',
  preparing: 'Preparing GPU worker...',
  waiting_for_previous_3d_job: 'Waiting for previous 3D job...',
  stopping_llm: 'Stopping LLM to free VRAM...',
  unloading_image_model: 'Unloading Qwen-Image-2.1...',
  starting_trellis_worker: 'Starting TRELLIS.2 worker...',
  checking_hf_access: 'Checking Hugging Face access...',
  downloading_trellis2_weights: 'Downloading TRELLIS.2 weights (first run)...',
  loading_trellis2_model: 'Loading TRELLIS.2-4B onto GPU...',
  placing_on_cuda: 'Moving TRELLIS.2 onto CUDA...',
  generating_3d_geometry: 'Generating 3D geometry...',
  baking_glb: 'Baking PBR textures & GLB...',
  done: 'Complete',
};

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

async function prepare3DSourceFile(file: File): Promise<File> {
  const MAX_DIM = 1024;
  const MAX_BYTES = 350 * 1024;
  let objectUrl = '';
  try {
    objectUrl = URL.createObjectURL(file);
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('decode failed'));
      el.src = objectUrl;
    });
    const srcW = img.naturalWidth || img.width;
    const srcH = img.naturalHeight || img.height;
    const maxDim = Math.max(srcW, srcH);
    if (!srcW || !srcH || (maxDim <= MAX_DIM && file.size <= MAX_BYTES)) {
      return file;
    }

    const scale = maxDim > MAX_DIM ? MAX_DIM / maxDim : 1;
    const targetW = Math.max(1, Math.round(srcW * scale));
    const targetH = Math.max(1, Math.round(srcH * scale));
    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return file;

    ctx.drawImage(img, 0, 0, targetW, targetH);

    let hasAlpha = false;
    try {
      const data = ctx.getImageData(0, 0, targetW, targetH).data;
      // Step by 16 pixels (64 bytes) for fast transparency detection.
      for (let i = 3; i < data.length; i += 64) {
        if (data[i] < 250) {
          hasAlpha = true;
          break;
        }
      }
    } catch {
      hasAlpha = file.type === 'image/png' || file.type === 'image/webp';
    }

    const outMime = hasAlpha ? 'image/png' : 'image/jpeg';
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, outMime, hasAlpha ? undefined : 0.92),
    );
    if (!blob) return file;
    if (maxDim <= MAX_DIM && blob.size >= file.size) {
      return file;
    }

    const dotIdx = file.name.lastIndexOf('.');
    const baseName = dotIdx > 0 ? file.name.slice(0, dotIdx) : file.name || 'source';
    const ext = hasAlpha ? '.png' : '.jpg';
    return new File([blob], `${baseName}${ext}`, { type: blob.type || outMime });
  } catch {
    return file;
  } finally {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
}

export function Studio3DView({
  models,
  gallery,
  fileTree,
  gpuStatus,
  initialSource,
  onClearInitialSource,
  onModelCreated,
  onModelDeleted,
  onRefreshModels,
  onAttachToHarness,
  onOpenCompute,
}: Studio3DViewProps) {
  const [sourcePath, setSourcePath] = useState<string | null>(null);
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string | null>(null);
  const [sourceDragging, setSourceDragging] = useState(false);

  const [pipelineType, setPipelineType] = useState<TrellisPipelineType>('1024_cascade');
  const [textureSize, setTextureSize] = useState<number>(2048);
  const [decimationTarget, setDecimationTarget] = useState<number>(300000);
  const [preprocessImage, setPreprocessImage] = useState(true);
  const [remesh, setRemesh] = useState(true);
  const [seedText, setSeedText] = useState('');

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [ssSteps, setSsSteps] = useState(12);
  const [ssGuidance, setSsGuidance] = useState(7.5);
  const [slatSteps, setSlatSteps] = useState(12);
  const [slatGuidance, setSlatGuidance] = useState(7.5);

  const [selectedModel, setSelectedModel] = useState<Generated3DModelItem | null>(null);
  const [liveStats, setLiveStats] = useState<ViewerMeshStats | null>(null);
  const [sourceModalOpen, setSourceModalOpen] = useState(false);

  const [busy, setBusy] = useState(false);
  const [jobStage, setJobStage] = useState<string>('');
  const [jobElapsed, setJobElapsed] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollAbortRef = useRef(false);
  const activeJobIdRef = useRef<string | null>(null);
  const startedAtRef = useRef<number>(0);

  useEffect(() => {
    return () => {
      pollAbortRef.current = true;
    };
  }, []);

  // Smooth 1-second elapsed timer while a 3D job is running
  useEffect(() => {
    if (!busy) return;
    const id = window.setInterval(() => {
      if (startedAtRef.current > 0) {
        setJobElapsed(Math.round((Date.now() - startedAtRef.current) / 100) / 10);
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [busy]);

  // Pre-load image passed via Image Studio -> "To 3D"
  useEffect(() => {
    if (initialSource) {
      setSourcePath(initialSource.path);
      setSourceFile(null);
      setSourcePreviewUrl(initialSource.url);
      onClearInitialSource();
    }
  }, [initialSource, onClearInitialSource]);

  // Keep a selected model populated when list loads
  useEffect(() => {
    if (!selectedModel && models.length > 0) {
      setSelectedModel(models[0]);
    } else if (selectedModel && !models.some((m) => m.id === selectedModel.id)) {
      setSelectedModel(models[0] ?? null);
    }
  }, [models, selectedModel]);

  const workspaceImages = collectImageFiles(fileTree);
  const gpuConnected = Boolean(gpuStatus?.connected && gpuStatus?.ok);

  const pollJob = async (jobId: string, startedAtMs: number) => {
    activeJobIdRef.current = jobId;
    startedAtRef.current = startedAtMs;
    pollAbortRef.current = false;
    setBusy(true);
    try {
      while (!pollAbortRef.current && activeJobIdRef.current === jobId) {
        await new Promise((r) => setTimeout(r, 1500));
        if (pollAbortRef.current || activeJobIdRef.current !== jobId) break;

        const job = await get3DJob(jobId);
        setJobStage(job.stage || job.status);
        if (job.source_url) {
          setSourcePreviewUrl((prev) => prev || job.source_url || null);
        }
        if (typeof job.elapsed_s === 'number' && job.elapsed_s >= 0) {
          const syncedStart = Date.now() - job.elapsed_s * 1000;
          startedAtRef.current = Math.min(startedAtRef.current, syncedStart);
          setJobElapsed(job.elapsed_s);
        }

        if (job.status === 'done' && job.model) {
          setSelectedModel(job.model);
          setLiveStats(null);
          onModelCreated(job.model);
          break;
        }
        if (job.status === 'error') {
          throw new Error(job.error || 'TRELLIS.2-4B generation failed.');
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image-to-3D generation failed.');
    } finally {
      if (activeJobIdRef.current === jobId) {
        activeJobIdRef.current = null;
        setBusy(false);
        setJobStage('');
      }
    }
  };

  // Auto-resume any active 3D job on boot or reconnect (survives page refreshes)
  useEffect(() => {
    if (!gpuConnected || busy || activeJobIdRef.current) return;
    let cancelled = false;
    void list3DJobs()
      .then((jobs) => {
        if (cancelled || activeJobIdRef.current) return;
        const active = jobs.find((j) => j.status === 'queued' || j.status === 'running');
        if (!active) return;
        const elapsedMs = Math.max(0, (active.elapsed_s ?? 0) * 1000);
        setJobStage(active.stage || active.status);
        setJobElapsed(active.elapsed_s ?? 0);
        setError(null);
        if (active.source_url) {
          setSourcePreviewUrl((prev) => prev || active.source_url || null);
        }
        void pollJob(active.job_id, Date.now() - elapsedMs);
      })
      .catch(() => {
        // Ignore transient offline errors
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gpuConnected]);

  const handlePickLocalFile = (file: File) => {
    if (!file.type.startsWith('image/')) return;
    setSourceFile(file);
    setSourcePath(null);
    setSourcePreviewUrl(URL.createObjectURL(file));
    setError(null);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setSourceDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handlePickLocalFile(file);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sourcePath && !sourceFile) {
      setError('Upload or select a source image to convert to 3D.');
      return;
    }

    const parsedSeed = seedText.trim() !== '' ? parseInt(seedText.trim(), 10) : null;
    if (seedText.trim() !== '' && Number.isNaN(parsedSeed)) {
      setError('Seed must be an integer.');
      return;
    }

    pollAbortRef.current = false;
    setBusy(true);
    setError(null);
    setJobStage('submitting_to_colab');
    setJobElapsed(0);
    startedAtRef.current = Date.now();

    try {
      const preparedFile = sourceFile ? await prepare3DSourceFile(sourceFile) : undefined;
      const submitted = await submit3DJob({
        image_path: sourcePath ?? undefined,
        file: preparedFile,
        pipeline_type: pipelineType,
        texture_size: textureSize,
        decimation_target: decimationTarget,
        remesh,
        preprocess_image: preprocessImage,
        seed: parsedSeed,
        ss_guidance_strength: ssGuidance,
        ss_sampling_steps: ssSteps,
        slat_guidance_strength: slatGuidance,
        slat_sampling_steps: slatSteps,
      });
      await pollJob(submitted.job_id, startedAtRef.current);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image-to-3D generation failed.');
      setBusy(false);
      setJobStage('');
    }
  };

  const handleDelete = async (model: Generated3DModelItem) => {
    setDeletingId(model.id);
    try {
      await delete3DModel(model.id);
      onModelDeleted(model.id);
      if (selectedModel?.id === model.id) {
        setSelectedModel(null);
        setLiveStats(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to delete 3D model.');
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Header */}
      <div
        className="h-11 px-4 sm:px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <h1 className="text-[14.5px] font-medium m-0 truncate" style={{ color: 'var(--ink)' }}>
            3D studio
          </h1>
          <span
            className="hidden sm:inline-block px-2 py-0.5 text-[11.5px] font-mono-code truncate"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--muted)',
            }}
          >
            microsoft/TRELLIS.2-4B
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenCompute}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11.5px] font-mono-code cursor-pointer transition-colors"
            style={{
              backgroundColor: gpuConnected ? 'var(--status-ok-bg)' : 'var(--status-warn-bg)',
              color: gpuConnected ? 'var(--status-ok)' : 'var(--status-warn)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: gpuConnected ? 'var(--status-ok)' : 'var(--status-warn)' }}
            />
            {gpuConnected
              ? gpuStatus?.trellis_ready
                ? 'TRELLIS.2 ready'
                : gpuStatus?.trellis_installed
                  ? 'Standby'
                  : 'Run Cell 4'
              : 'GPU offline'}
          </button>
          <button
            type="button"
            onClick={onRefreshModels}
            className="btn-secondary !py-1 !px-2 !text-[12px]"
            aria-label="Refresh 3D models gallery"
            title="Refresh gallery"
          >
            <RefreshCw size={13} />
          </button>
        </div>
      </div>

      {/* Responsive 2-pane studio body */}
      <div className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-y-auto lg:overflow-hidden">
        {/* Left Control Form */}
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="w-full lg:w-[340px] shrink-0 p-4 sm:p-5 space-y-4 lg:overflow-y-auto"
          style={{ borderRight: '1px solid var(--line)' }}
        >
          {/* Source Image Dropzone */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
                Source image
              </span>
              {sourcePreviewUrl && (
                <button
                  type="button"
                  onClick={() => {
                    setSourcePath(null);
                    setSourceFile(null);
                    setSourcePreviewUrl(null);
                  }}
                  className="inline-flex items-center gap-1 text-[11.5px] cursor-pointer"
                  style={{ color: 'var(--muted)' }}
                >
                  <X size={12} /> Clear
                </button>
              )}
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setSourceDragging(true);
              }}
              onDragLeave={() => setSourceDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
              }}
              className="w-full min-h-[160px] flex flex-col items-center justify-center gap-2 p-3 cursor-pointer transition-colors"
              style={{
                backgroundColor: sourceDragging ? 'var(--surface-raised)' : 'var(--surface-inset)',
                border: `1px dashed ${sourceDragging ? 'var(--ink)' : 'var(--line-strong)'}`,
                borderRadius: 'var(--r-md)',
              }}
            >
              {sourcePreviewUrl ? (
                <img
                  src={sourcePreviewUrl}
                  alt="Source image for 3D conversion"
                  className="max-h-[180px] max-w-full object-contain block"
                />
              ) : (
                <>
                  <Upload size={20} style={{ color: 'var(--muted)' }} />
                  <div className="text-[12.5px] text-center" style={{ color: 'var(--ink)' }}>
                    Drop image or click to upload
                  </div>
                  <div className="text-[11.5px] text-center" style={{ color: 'var(--muted)' }}>
                    PNG / JPG / WEBP · Clear subject works best
                  </div>
                </>
              )}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handlePickLocalFile(file);
                e.target.value = '';
              }}
            />

            {/* Quick pick from Image Studio gallery / workspace */}
            {(gallery.length > 0 || workspaceImages.length > 0) && (
              <div className="space-y-1.5">
                <span className="block text-[11.5px]" style={{ color: 'var(--muted)' }}>
                  Or pick from gallery / workspace
                </span>
                <select
                  value={sourcePath ?? ''}
                  onChange={(e) => {
                    const rel = e.target.value;
                    if (!rel) return;
                    const foundGal = gallery.find((g) => g.path === rel);
                    const foundWs = workspaceImages.find((w) => w.path === rel);
                    setSourcePath(rel);
                    setSourceFile(null);
                    setSourcePreviewUrl(foundGal?.url || (foundWs ? getRawFileUrl(foundWs.path) : null));
                  }}
                  className="field-input !py-1.5 !text-[12px]"
                  aria-label="Pick source image from gallery or workspace"
                >
                  <option value="">Select workspace image...</option>
                  {gallery.length > 0 && (
                    <optgroup label="Image studio gallery">
                      {gallery.slice(0, 24).map((g) => (
                        <option key={g.path} value={g.path}>
                          {g.filename || g.path.split('/').pop()}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {workspaceImages.length > 0 && (
                    <optgroup label="Workspace files">
                      {workspaceImages.slice(0, 40).map((w) => (
                        <option key={w.path} value={w.path}>
                          {w.path}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </div>
            )}
          </div>

          {/* Resolution tier */}
          <div className="space-y-1.5">
            <span className="block text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
              Voxel resolution
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {RES_PRESETS.map((r) => {
                const active = pipelineType === r.id;
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => setPipelineType(r.id)}
                    className="p-2 text-left cursor-pointer transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--action)' : 'var(--surface)',
                      color: active ? 'var(--action-ink)' : 'var(--ink)',
                      border: `1px solid ${active ? 'var(--action)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="text-[11.5px] font-medium font-mono-code">{r.label}</div>
                    <div
                      className="text-[10.5px] mt-0.5 truncate"
                      style={{ color: active ? 'var(--action-ink)' : 'var(--muted)', opacity: active ? 0.8 : 1 }}
                    >
                      {r.desc}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Texture size & face target */}
          <div className="grid grid-cols-2 gap-2.5">
            <div className="space-y-1">
              <span className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                PBR texture size
              </span>
              <div
                className="grid grid-cols-3 gap-0.5 p-0.5"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                {TEX_SIZES.map((sz) => {
                  const active = textureSize === sz;
                  return (
                    <button
                      key={sz}
                      type="button"
                      onClick={() => setTextureSize(sz)}
                      className="py-1 text-[11px] font-mono-code cursor-pointer transition-colors"
                      style={{
                        backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                        color: active ? 'var(--ink)' : 'var(--muted)',
                        borderRadius: '3px',
                      }}
                    >
                      {sz}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1">
              <span className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                Face target
              </span>
              <select
                value={decimationTarget}
                onChange={(e) => setDecimationTarget(parseInt(e.target.value, 10))}
                className="field-input !py-1.5 !text-[12px] font-mono-code"
                aria-label="Mesh face decimation target"
              >
                {DECIMATION_TARGETS.map((d) => (
                  <option key={d.value} value={d.value}>
                    {d.label} faces
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Toggles */}
          <div className="space-y-2.5 pt-1">
            <label className="flex items-center justify-between gap-2 text-[12.5px] cursor-pointer">
              <span style={{ color: 'var(--ink)' }}>Auto remove background</span>
              <input
                type="checkbox"
                checked={preprocessImage}
                onChange={(e) => setPreprocessImage(e.target.checked)}
                className="accent-[var(--action)] w-4 h-4"
              />
            </label>
            <label className="flex items-center justify-between gap-2 text-[12.5px] cursor-pointer">
              <span style={{ color: 'var(--ink)' }}>Watertight remesh</span>
              <input
                type="checkbox"
                checked={remesh}
                onChange={(e) => setRemesh(e.target.checked)}
                className="accent-[var(--action)] w-4 h-4"
              />
            </label>
          </div>

          {/* Seed */}
          <div className="space-y-1">
            <label htmlFor="studio3d-seed" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
              Seed (blank for random)
            </label>
            <div className="flex items-center gap-1.5">
              <input
                id="studio3d-seed"
                type="text"
                inputMode="numeric"
                value={seedText}
                onChange={(e) => setSeedText(e.target.value)}
                placeholder="Random"
                className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
              />
              <button
                type="button"
                className="btn-secondary !py-1.5 !px-2.5"
                onClick={() => setSeedText(String(Math.floor(Math.random() * 2147483647)))}
                aria-label="Generate random seed"
                title="Random seed"
              >
                <Dices size={14} />
              </button>
            </div>
          </div>

          {/* Advanced sampler controls */}
          <div style={{ borderTop: '1px solid var(--line)', paddingTop: '0.6rem' }}>
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="w-full flex items-center justify-between text-[12px] cursor-pointer"
              style={{ color: 'var(--muted)' }}
            >
              <span>Advanced sampler</span>
              {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>
            {showAdvanced && (
              <div className="grid grid-cols-2 gap-2.5 mt-2.5">
                <div className="space-y-1">
                  <label htmlFor="ss-steps" className="block text-[11px]" style={{ color: 'var(--muted)' }}>
                    SS steps
                  </label>
                  <input
                    id="ss-steps"
                    type="number"
                    min={4}
                    max={50}
                    value={ssSteps}
                    onChange={(e) => setSsSteps(Math.max(4, parseInt(e.target.value, 10) || 12))}
                    className="field-input !py-1 !text-[12px] font-mono-code"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="ss-guidance" className="block text-[11px]" style={{ color: 'var(--muted)' }}>
                    SS guidance
                  </label>
                  <input
                    id="ss-guidance"
                    type="number"
                    min={1}
                    max={15}
                    step={0.5}
                    value={ssGuidance}
                    onChange={(e) => setSsGuidance(parseFloat(e.target.value) || 7.5)}
                    className="field-input !py-1 !text-[12px] font-mono-code"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="slat-steps" className="block text-[11px]" style={{ color: 'var(--muted)' }}>
                    SLAT steps
                  </label>
                  <input
                    id="slat-steps"
                    type="number"
                    min={4}
                    max={50}
                    value={slatSteps}
                    onChange={(e) => setSlatSteps(Math.max(4, parseInt(e.target.value, 10) || 12))}
                    className="field-input !py-1 !text-[12px] font-mono-code"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="slat-guidance" className="block text-[11px]" style={{ color: 'var(--muted)' }}>
                    SLAT guidance
                  </label>
                  <input
                    id="slat-guidance"
                    type="number"
                    min={1}
                    max={15}
                    step={0.5}
                    value={slatGuidance}
                    onChange={(e) => setSlatGuidance(parseFloat(e.target.value) || 7.5)}
                    className="field-input !py-1 !text-[12px] font-mono-code"
                  />
                </div>
              </div>
            )}
          </div>

          {error && (
            <div
              className="p-2.5 text-[12.5px] leading-snug"
              style={{
                backgroundColor: 'var(--status-err-bg)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--status-err)',
              }}
            >
              {error}
            </div>
          )}

          <button type="submit" disabled={busy} className="btn-primary w-full !py-2.5">
            <Box size={15} />
            {busy ? (STAGE_LABELS[jobStage] || 'Generating 3D mesh...') : 'Generate 3D mesh'}
          </button>

          {busy && (
            <div className="text-[11.5px] font-mono-code text-center tabular-nums" style={{ color: 'var(--muted)' }}>
              {STAGE_LABELS[jobStage] || jobStage || 'Running'} · {jobElapsed.toFixed(1)}s
            </div>
          )}
        </form>

        {/* Right Interactive 3D Viewport & Saved Models Gallery */}
        <div className="flex-1 flex flex-col min-w-0 lg:overflow-y-auto p-4 sm:p-5 gap-6">
          <section aria-label="Interactive 3D stage" className="space-y-3">
            <Model3DViewer
              modelUrl={selectedModel?.url ?? null}
              filename={selectedModel?.filename}
              onStatsLoaded={setLiveStats}
            />

            {selectedModel && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div
                  className="flex flex-wrap items-center gap-2.5 text-[12px] font-mono-code tabular-nums"
                  style={{ color: 'var(--muted)' }}
                >
                  <span style={{ color: 'var(--ink)' }}>{selectedModel.filename}</span>
                  <span>· {selectedModel.pipeline_type}</span>
                  <span>· {selectedModel.texture_size}px</span>
                  {(liveStats?.triangles || selectedModel.faces) ? (
                    <span>· {(liveStats?.triangles || selectedModel.faces).toLocaleString()} tris</span>
                  ) : null}
                  <span>· {formatBytes(selectedModel.size_bytes)}</span>
                  {selectedModel.seed !== undefined && selectedModel.seed !== null && (
                    <span>· seed {selectedModel.seed}</span>
                  )}
                  {selectedModel.elapsed_s ? <span>· {selectedModel.elapsed_s.toFixed(1)}s</span> : null}
                </div>

                <div className="flex items-center gap-2 flex-wrap">
                  {selectedModel.source_url && (
                    <button
                      type="button"
                      onClick={() => setSourceModalOpen(true)}
                      className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                    >
                      <ImageIcon size={13} />
                      Source
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      onAttachToHarness({
                        path: selectedModel.path,
                        name: selectedModel.filename,
                        mime_type: 'model/gltf-binary',
                      })
                    }
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                  >
                    <MessageSquare size={13} />
                    Attach
                  </button>
                  <a
                    href={selectedModel.url}
                    download={selectedModel.filename}
                    className="btn-primary !py-1.5 !px-2.5 !text-[12px] no-underline"
                  >
                    <Download size={13} />
                    Download .GLB
                  </a>
                  <button
                    type="button"
                    disabled={deletingId === selectedModel.id}
                    onClick={() => void handleDelete(selectedModel)}
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                    aria-label="Delete 3D model"
                    title="Delete model"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>
            )}

            {selectedModel?.note && (
              <div
                className="px-3 py-2 text-[12px]"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                  color: 'var(--muted)',
                }}
              >
                {selectedModel.note}
              </div>
            )}
          </section>

          {/* Persistent 3D Asset Gallery */}
          <section aria-label="3D model gallery" className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[13.5px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                Generated 3D assets ({models.length})
              </h2>
              <span className="text-[11.5px] font-mono-code" style={{ color: 'var(--muted)' }}>
                .harness/models3d/
              </span>
            </div>

            {models.length === 0 ? (
              <div
                className="p-6 text-center text-[13px]"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-md)',
                  color: 'var(--muted)',
                }}
              >
                No 3D assets yet. Run Cell 4 in Colab, upload an image on the left, and click Generate 3D mesh.
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-3">
                {models.map((item) => {
                  const active = selectedModel?.id === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setSelectedModel(item);
                        setLiveStats(null);
                      }}
                      className="text-left overflow-hidden cursor-pointer transition-colors"
                      style={{
                        backgroundColor: 'var(--surface)',
                        border: `1px solid ${active ? 'var(--ink)' : 'var(--line)'}`,
                        borderRadius: 'var(--r-sm)',
                      }}
                    >
                      <div
                        className="aspect-square flex items-center justify-center overflow-hidden"
                        style={{ backgroundColor: 'var(--surface-inset)' }}
                      >
                        {item.source_url ? (
                          <img
                            src={item.source_url}
                            alt={item.filename}
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <Box size={28} style={{ color: 'var(--muted)' }} />
                        )}
                      </div>
                      <div className="p-2 space-y-0.5">
                        <div className="text-[12px] font-medium truncate" style={{ color: 'var(--ink)' }}>
                          {item.filename}
                        </div>
                        <div className="text-[11px] font-mono-code tabular-nums" style={{ color: 'var(--muted)' }}>
                          {item.pipeline_type} · {formatBytes(item.size_bytes)}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Source Image Preview Modal */}
      {sourceModalOpen && selectedModel?.source_url && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-6"
          style={{ backgroundColor: 'rgba(0, 0, 0, 0.85)' }}
          onClick={() => setSourceModalOpen(false)}
          role="dialog"
          aria-modal="true"
        >
          <div
            className="modal-enter max-w-[720px] max-h-[86vh] overflow-hidden p-2"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line-strong)',
              borderRadius: 'var(--r-md)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <img
              src={selectedModel.source_url}
              alt="Source input image"
              className="max-h-[78vh] max-w-full object-contain block"
            />
          </div>
        </div>
      )}
    </div>
  );
}
