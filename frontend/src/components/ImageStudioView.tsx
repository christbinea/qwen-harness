import { useEffect, useRef, useState, type DragEvent } from 'react';
import {
  Box,
  Dices,
  Download,
  Image as ImageIcon,
  Maximize2,
  MessageSquare,
  Pencil,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import type { FileTreeNode, GeneratedImageItem, GpuStatus, MessageAttachment } from '../types';
import { editImage, enhanceImagePrompt, generateImage, getRawFileUrl } from '../api';
import { collectImageFiles } from '../utils';

interface ImageStudioViewProps {
  gallery: GeneratedImageItem[];
  fileTree: FileTreeNode[];
  gpuStatus: GpuStatus | null;
  initialEditSource?: { path: string; url: string } | null;
  onClearInitialEditSource: () => void;
  onImageCreated: (img: GeneratedImageItem) => void;
  onRefreshGallery: () => void;
  onAttachToHarness: (att: MessageAttachment) => void;
  onSendTo3D?: (src: { path: string; url: string }) => void;
  onOpenCompute: () => void;
}

const SIZE_PRESETS = [
  { label: '1:1', desc: '1024×1024', width: 1024, height: 1024 },
  { label: '4:3', desc: '1152×896', width: 1152, height: 896 },
  { label: '3:4', desc: '896×1152', width: 896, height: 1152 },
  { label: '16:9', desc: '1344×768', width: 1344, height: 768 },
  { label: '9:16', desc: '768×1344', width: 768, height: 1344 },
  { label: 'Compact', desc: '768×768', width: 768, height: 768 },
];

export function ImageStudioView({
  gallery,
  fileTree,
  gpuStatus,
  initialEditSource,
  onClearInitialEditSource,
  onImageCreated,
  onRefreshGallery,
  onAttachToHarness,
  onSendTo3D,
  onOpenCompute,
}: ImageStudioViewProps) {
  const [studioMode, setStudioMode] = useState<'generate' | 'edit'>('generate');
  const [prompt, setPrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState('');
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [turbo, setTurbo] = useState(true);
  const [steps, setSteps] = useState(4);
  const [guidanceScale, setGuidanceScale] = useState(1.0);
  const [seedText, setSeedText] = useState('');

  // Edit source image (either workspace/gallery path or uploaded File)
  const [sourcePath, setSourcePath] = useState<string | null>(null);
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string | null>(null);
  const [sourceDragging, setSourceDragging] = useState(false);

  const [selectedImage, setSelectedImage] = useState<GeneratedImageItem | null>(null);
  const [busy, setBusy] = useState(false);
  const [batchCount, setBatchCount] = useState(1);
  const [enhancing, setEnhancing] = useState(false);
  const [compareMode, setCompareMode] = useState(false);
  const [compareSplit, setCompareSplit] = useState(50);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const sourceFileInputRef = useRef<HTMLInputElement>(null);

  // If opened via "Edit in studio" from chat or inspector
  useEffect(() => {
    if (initialEditSource) {
      setStudioMode('edit');
      setSourcePath(initialEditSource.path);
      setSourceFile(null);
      setSourcePreviewUrl(initialEditSource.url);
      onClearInitialEditSource();
    }
  }, [initialEditSource, onClearInitialEditSource]);

  // Keep selected image populated when gallery loads
  useEffect(() => {
    if (!selectedImage && gallery.length > 0) {
      setSelectedImage(gallery[0]);
    }
  }, [gallery, selectedImage]);

  const workspaceImages = collectImageFiles(fileTree);

  const handleTurboChange = (nextTurbo: boolean) => {
    setTurbo(nextTurbo);
    if (nextTurbo) {
      setSteps(4);
      setGuidanceScale(1.0);
    } else {
      setSteps(35);
      setGuidanceScale(4.0);
    }
  };

  const handlePickLocalFile = (file: File) => {
    setSourceFile(file);
    setSourcePath(null);
    const objUrl = URL.createObjectURL(file);
    setSourcePreviewUrl(objUrl);
  };

  const handleSourceDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setSourceDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      handlePickLocalFile(file);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmedPrompt = prompt.trim();
    if (!trimmedPrompt) {
      setError('Enter a prompt describing what to render.');
      return;
    }
    if (studioMode === 'edit' && !sourcePath && !sourceFile) {
      setError('Select or drop a source image to edit.');
      return;
    }

    const parsedSeed = seedText.trim() !== '' ? parseInt(seedText.trim(), 10) : null;
    if (seedText.trim() !== '' && Number.isNaN(parsedSeed)) {
      setError('Seed must be an integer.');
      return;
    }

    setBusy(true);
    setError(null);
    try {
      const count = Math.max(1, Math.min(4, batchCount));
      for (let i = 0; i < count; i++) {
        const iterSeed = parsedSeed !== null ? parsedSeed + i : null;
        const created =
          studioMode === 'generate'
            ? await generateImage({
                prompt: trimmedPrompt,
                negative_prompt: negativePrompt.trim(),
                width,
                height,
                steps,
                guidance_scale: guidanceScale,
                seed: iterSeed,
                turbo,
              })
            : await editImage({
                prompt: trimmedPrompt,
                negative_prompt: negativePrompt.trim(),
                width,
                height,
                steps,
                guidance_scale: guidanceScale,
                seed: iterSeed,
                turbo,
                image_path: sourcePath ?? undefined,
                file: sourceFile ?? undefined,
              });
        setSelectedImage(created);
        onImageCreated(created);
        if (studioMode === 'edit' && sourcePreviewUrl) {
          setCompareMode(true);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image generation failed');
    } finally {
      setBusy(false);
    }
  };

  const loadIntoEditor = (img: GeneratedImageItem) => {
    setStudioMode('edit');
    setSourcePath(img.path);
    setSourceFile(null);
    setSourcePreviewUrl(img.url);
  };

  const gpuConnected = Boolean(gpuStatus?.connected && gpuStatus?.ok);

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Studio Header */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-[14.5px] font-medium m-0 whitespace-nowrap" style={{ color: 'var(--ink)' }}>
            Image studio
          </h1>
          <span className="text-[12px] font-mono-code truncate hidden md:inline" style={{ color: 'var(--muted)' }}>
            Qwen-Image-2.1-Uncensored-Omni-Quantized
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Mode Segmented Control */}
          <div
            role="tablist"
            aria-label="Image studio mode"
            className="inline-flex p-0.5"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            <button
              role="tab"
              type="button"
              aria-selected={studioMode === 'generate'}
              onClick={() => setStudioMode('generate')}
              className="px-3 py-1 text-[12.5px] font-medium cursor-pointer transition-colors"
              style={{
                backgroundColor: studioMode === 'generate' ? 'var(--surface-raised)' : 'transparent',
                color: studioMode === 'generate' ? 'var(--ink)' : 'var(--muted)',
                borderRadius: '3px',
              }}
            >
              Generate
            </button>
            <button
              role="tab"
              type="button"
              aria-selected={studioMode === 'edit'}
              onClick={() => setStudioMode('edit')}
              className="px-3 py-1 text-[12.5px] font-medium cursor-pointer transition-colors"
              style={{
                backgroundColor: studioMode === 'edit' ? 'var(--surface-raised)' : 'transparent',
                color: studioMode === 'edit' ? 'var(--ink)' : 'var(--muted)',
                borderRadius: '3px',
              }}
            >
              Edit image
            </button>
          </div>

          {!gpuConnected && (
            <button
              type="button"
              onClick={onOpenCompute}
              className="text-[12px] font-medium px-2.5 py-1 cursor-pointer"
              style={{
                backgroundColor: 'var(--status-warn-bg)',
                color: 'var(--status-warn)',
                border: '1px solid color-mix(in oklab, var(--status-warn) 35%, transparent)',
                borderRadius: 'var(--r-sm)',
              }}
            >
              GPU offline
            </button>
          )}
        </div>
      </div>

      {/* Main Split: Parameter Column + Studio Canvas & Gallery */}
      <div className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-hidden">
        {/* Left Controls Column */}
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="w-full lg:w-[340px] shrink-0 overflow-y-auto p-4 space-y-4"
          style={{
            borderRight: '1px solid var(--line)',
            backgroundColor: 'var(--surface)',
          }}
        >
          {/* Source Image Picker for Edit Mode */}
          {studioMode === 'edit' && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                  Source image
                </label>
                {sourcePreviewUrl && (
                  <button
                    type="button"
                    onClick={() => {
                      setSourcePath(null);
                      setSourceFile(null);
                      setSourcePreviewUrl(null);
                    }}
                    className="inline-flex items-center gap-1 text-[12px] cursor-pointer"
                    style={{ color: 'var(--muted)' }}
                  >
                    <X size={12} /> Clear
                  </button>
                )}
              </div>

              <input
                ref={sourceFileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                aria-label="Upload source image for editing"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handlePickLocalFile(file);
                  e.target.value = '';
                }}
              />

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setSourceDragging(true);
                }}
                onDragLeave={() => setSourceDragging(false)}
                onDrop={handleSourceDrop}
                className="p-2.5 flex flex-col items-center gap-2 transition-colors"
                style={{
                  backgroundColor: 'var(--bg)',
                  border: `1px dashed ${sourceDragging ? 'var(--action)' : 'var(--line-strong)'}`,
                  borderRadius: 'var(--r-sm)',
                }}
              >
                {sourcePreviewUrl ? (
                  <div className="w-full space-y-1.5">
                    <img
                      src={sourcePreviewUrl}
                      alt="Source image selected for editing"
                      className="w-full max-h-[160px] object-contain rounded-[3px]"
                      style={{ backgroundColor: 'var(--surface-inset)' }}
                    />
                    <div className="text-[11.5px] font-mono-code truncate" style={{ color: 'var(--muted)' }}>
                      {sourceFile ? sourceFile.name : sourcePath}
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => sourceFileInputRef.current?.click()}
                    className="w-full py-5 flex flex-col items-center gap-1.5 cursor-pointer"
                    style={{ color: 'var(--muted)' }}
                  >
                    <Upload size={16} />
                    <span className="text-[12.5px]">Drop image or browse disk</span>
                  </button>
                )}
              </div>

              {/* Pick from Workspace / Gallery dropdown */}
              {(gallery.length > 0 || workspaceImages.length > 0) && (
                <select
                  aria-label="Choose source image from workspace"
                  value={sourcePath ?? ''}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (!val) return;
                    setSourcePath(val);
                    setSourceFile(null);
                    const galMatch = gallery.find((g) => g.path === val);
                    setSourcePreviewUrl(galMatch ? galMatch.url : getRawFileUrl(val));
                  }}
                  className="field-input !text-[12.5px] !py-1.5 font-mono-code"
                >
                  <option value="">Or pick from workspace...</option>
                  {gallery.map((g) => (
                    <option key={`gal-${g.path}`} value={g.path}>
                      {g.filename || g.path}
                    </option>
                  ))}
                  {workspaceImages
                    .filter((w) => !gallery.some((g) => g.path === w.path))
                    .map((w) => (
                      <option key={`ws-${w.path}`} value={w.path}>
                        {w.path}
                      </option>
                    ))}
                </select>
              )}
            </div>
          )}

          {/* Prompt */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="studio-prompt" className="block text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                {studioMode === 'edit' ? 'Edit instruction' : 'Prompt'}
              </label>
              <button
                type="button"
                disabled={enhancing || !prompt.trim()}
                onClick={async () => {
                  setEnhancing(true);
                  setError(null);
                  try {
                    const res = await enhanceImagePrompt(prompt.trim(), studioMode);
                    if (res.prompt) setPrompt(res.prompt);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Unable to enhance prompt');
                  } finally {
                    setEnhancing(false);
                  }
                }}
                className="btn-secondary !py-0.5 !px-2 !text-[11.5px]"
              >
                <Sparkles size={11} />
                {enhancing ? 'Enhancing...' : 'Enhance prompt'}
              </button>
            </div>
            <textarea
              id="studio-prompt"
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
              placeholder={
                studioMode === 'edit'
                  ? 'Describe the exact edit to apply to the source image...'
                  : 'Describe the subject, framing, lighting, and material detail...'
              }
              className="field-input resize-y"
            />
            <div className="flex flex-wrap gap-1">
              {[
                { label: 'Editorial 35mm', add: 'shot on 35mm film, natural window light, subtle grain' },
                { label: 'Architectural', add: 'architectural daylight, crisp lines, neutral concrete and timber' },
                { label: 'Product Macro', add: 'studio macro photography, softbox rim light, shallow depth of field' },
                { label: 'Ink & Charcoal', add: 'architectural ink and charcoal study on bone paper' },
                { label: 'Cinematic', add: 'cinematic low-key lighting, moody contrast, anamorphic lens' },
              ].map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() =>
                    setPrompt((p) => (p.trim() ? `${p.trim().replace(/,\s*$/, '')}, ${preset.add}` : preset.add))
                  }
                  className="px-1.5 py-0.5 text-[11px] cursor-pointer transition-colors"
                  style={{
                    backgroundColor: 'var(--bg)',
                    border: '1px solid var(--line)',
                    borderRadius: '3px',
                    color: 'var(--muted)',
                  }}
                >
                  + {preset.label}
                </button>
              ))}
            </div>
          </div>

          {/* Negative Prompt */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="studio-neg-prompt" className="block text-[13px] font-medium" style={{ color: 'var(--muted)' }}>
                Negative prompt
              </label>
              <div className="flex items-center gap-1">
                {[
                  { label: 'Clean photo', val: 'blurry, low quality, distorted anatomy, oversaturated' },
                  { label: 'No text', val: 'text, watermark, signature, logo, frame' },
                ].map((np) => (
                  <button
                    key={np.label}
                    type="button"
                    onClick={() =>
                      setNegativePrompt((prev) => (prev.trim() ? `${prev.trim()}, ${np.val}` : np.val))
                    }
                    className="px-1.5 py-0.5 text-[10.5px] cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: '3px',
                      color: 'var(--muted)',
                    }}
                  >
                    + {np.label}
                  </button>
                ))}
              </div>
            </div>
            <input
              id="studio-neg-prompt"
              type="text"
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              placeholder="Optional exclusions"
              className="field-input !text-[13px]"
            />
          </div>

          {/* Aspect Ratio Presets */}
          <div className="space-y-2">
            <span className="block text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
              Frame size
            </span>
            <div className="grid grid-cols-3 gap-1.5">
              {SIZE_PRESETS.map((preset) => {
                const active = width === preset.width && height === preset.height;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setWidth(preset.width);
                      setHeight(preset.height);
                    }}
                    className="py-1.5 px-2 text-left cursor-pointer transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--surface-raised)' : 'var(--bg)',
                      border: `1px solid ${active ? 'var(--action)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
                      {preset.label}
                    </div>
                    <div className="text-[11px] font-mono-code tabular-nums" style={{ color: 'var(--muted)' }}>
                      {preset.desc}
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1">
                <label htmlFor="studio-width" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Width
                </label>
                <input
                  id="studio-width"
                  type="number"
                  min={256}
                  max={2048}
                  step={64}
                  value={width}
                  onChange={(e) => setWidth(parseInt(e.target.value, 10) || 1024)}
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="studio-height" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Height
                </label>
                <input
                  id="studio-height"
                  type="number"
                  min={256}
                  max={2048}
                  step={64}
                  value={height}
                  onChange={(e) => setHeight(parseInt(e.target.value, 10) || 1024)}
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
              </div>
            </div>
          </div>

          {/* 4-Step Turbo vs 35-Step Quality */}
          <div
            className="p-3 space-y-2.5"
            style={{
              backgroundColor: 'var(--bg)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                  4-step Turbo LoRA
                </div>
                <div className="text-[12px]" style={{ color: 'var(--muted)' }}>
                  {turbo ? 'Fast 4-step sampling' : 'Full 35-step quality pass'}
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={turbo}
                aria-label="Toggle 4-step Turbo mode"
                onClick={() => handleTurboChange(!turbo)}
                className="m-switch"
              >
                <span className="m-switch-knob" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <div className="space-y-1">
                <label htmlFor="studio-steps" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Steps
                </label>
                <input
                  id="studio-steps"
                  type="number"
                  min={1}
                  max={60}
                  value={steps}
                  onChange={(e) => setSteps(Math.max(1, parseInt(e.target.value, 10) || 4))}
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="studio-guidance" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Guidance
                </label>
                <input
                  id="studio-guidance"
                  type="number"
                  min={0}
                  max={15}
                  step={0.5}
                  value={guidanceScale}
                  onChange={(e) => setGuidanceScale(parseFloat(e.target.value) || 1.0)}
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label htmlFor="studio-seed" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Seed (blank for random)
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    id="studio-seed"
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
              <div className="space-y-1">
                <span className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Batch count
                </span>
                <div
                  role="group"
                  aria-label="Batch count"
                  className="grid grid-cols-4 gap-1 p-0.5"
                  style={{
                    backgroundColor: 'var(--surface)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                  }}
                >
                  {[1, 2, 3, 4].map((n) => {
                    const active = batchCount === n;
                    return (
                      <button
                        key={n}
                        type="button"
                        onClick={() => setBatchCount(n)}
                        className="py-1 text-[12px] font-mono-code tabular-nums cursor-pointer transition-colors"
                        style={{
                          backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                          color: active ? 'var(--action)' : 'var(--muted)',
                          borderRadius: '3px',
                        }}
                      >
                        {n}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>

          {error && (
            <div
              className="p-2.5 text-[12.5px]"
              style={{
                backgroundColor: 'var(--status-err-bg)',
                border: '1px solid color-mix(in oklab, var(--status-err) 35%, transparent)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--status-err)',
              }}
            >
              {error}
            </div>
          )}

          <button type="submit" disabled={busy} className="btn-primary w-full !py-2.5">
            {busy
              ? studioMode === 'edit'
                ? 'Editing image...'
                : 'Generating image...'
              : studioMode === 'edit'
                ? 'Edit image'
                : 'Generate image'}
          </button>
        </form>

        {/* Right Stage & Persistent Gallery */}
        <div className="flex-1 flex flex-col min-w-0 overflow-y-auto p-5 gap-6">
          {/* Active Stage */}
          <section aria-label="Active image stage" className="space-y-3">
            <div
              className="w-full min-h-[340px] flex items-center justify-center p-4"
              style={{
                backgroundColor: 'var(--surface-inset)',
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-md)',
              }}
            >
              {busy ? (
                <div className="text-center space-y-1.5">
                  <div className="text-[14px] font-medium" style={{ color: 'var(--ink)' }}>
                    Rendering on Colab GPU
                  </div>
                  <div className="text-[12.5px] font-mono-code" style={{ color: 'var(--muted)' }}>
                    {width}×{height} · {steps} steps {turbo ? '(Turbo)' : '(Quality)'}
                  </div>
                </div>
              ) : selectedImage ? (
                compareMode && studioMode === 'edit' && sourcePreviewUrl ? (
                  <div className="w-full max-w-[520px] space-y-2">
                    <div className="relative overflow-hidden select-none" style={{ borderRadius: 'var(--r-sm)' }}>
                      <img
                        src={selectedImage.url}
                        alt="Edited output"
                        className="w-full max-h-[460px] object-contain block"
                      />
                      <div
                        className="absolute inset-0 overflow-hidden"
                        style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                      >
                        <img
                          src={sourcePreviewUrl}
                          alt="Original source"
                          className="w-full max-h-[460px] object-contain block"
                        />
                      </div>
                      <div
                        className="absolute top-0 bottom-0 w-[2px]"
                        style={{ left: `${compareSplit}%`, backgroundColor: 'var(--action)' }}
                      />
                    </div>
                    <div className="flex items-center gap-3 text-[11.5px] font-mono-code" style={{ color: 'var(--muted)' }}>
                      <span>Before</span>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={compareSplit}
                        onChange={(e) => setCompareSplit(parseInt(e.target.value, 10))}
                        aria-label="Before and after split slider"
                        className="flex-1 accent-[var(--action)]"
                      />
                      <span>After</span>
                    </div>
                  </div>
                ) : (
                  <img
                    src={selectedImage.url}
                    alt={selectedImage.prompt || selectedImage.filename || 'Generated image'}
                    onClick={() => setLightboxOpen(true)}
                    className="max-h-[480px] max-w-full object-contain block cursor-zoom-in"
                  />
                )
              ) : (
                <div className="text-center space-y-1.5 py-12">
                  <ImageIcon size={24} className="mx-auto" style={{ color: 'var(--muted)' }} />
                  <p className="text-[14px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                    Canvas ready
                  </p>
                  <p className="text-[13px] m-0 max-w-[300px]" style={{ color: 'var(--muted)' }}>
                    Generate an image or pick one from the workspace gallery below.
                  </p>
                </div>
              )}
            </div>

            {selectedImage && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3 text-[12.5px] font-mono-code tabular-nums" style={{ color: 'var(--muted)' }}>
                  {selectedImage.filename && <span>{selectedImage.filename}</span>}
                  {selectedImage.width && selectedImage.height && (
                    <span>
                      {selectedImage.width}×{selectedImage.height}
                    </span>
                  )}
                  {selectedImage.seed !== undefined && selectedImage.seed !== null && (
                    <span>seed {selectedImage.seed}</span>
                  )}
                  {selectedImage.elapsed_s !== undefined && (
                    <span>{selectedImage.elapsed_s.toFixed(1)}s</span>
                  )}
                </div>

                <div className="flex items-center gap-2 flex-wrap">
                  {studioMode === 'edit' && sourcePreviewUrl && (
                    <button
                      type="button"
                      className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                      onClick={() => setCompareMode((v) => !v)}
                    >
                      {compareMode ? 'Single view' : 'Compare'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                    onClick={() => setLightboxOpen(true)}
                    aria-label="Open full resolution lightbox"
                  >
                    <Maximize2 size={13} />
                    Expand
                  </button>
                  <button
                    type="button"
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                    onClick={() => loadIntoEditor(selectedImage)}
                  >
                    <Pencil size={13} />
                    Re-edit
                  </button>
                  {onSendTo3D && (
                    <button
                      type="button"
                      className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                      onClick={() => onSendTo3D({ path: selectedImage.path, url: selectedImage.url })}
                    >
                      <Box size={13} />
                      To 3D
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                    onClick={() =>
                      onAttachToHarness({
                        path: selectedImage.path,
                        name: selectedImage.filename || selectedImage.path.split('/').pop() || 'image.png',
                        mime_type: 'image/png',
                        preview_url: selectedImage.url,
                      })
                    }
                  >
                    <MessageSquare size={13} />
                    Attach to harness
                  </button>
                  <a
                    href={selectedImage.url}
                    download={selectedImage.filename || 'qwen-image.png'}
                    className="btn-secondary !py-1.5 !px-2.5 !text-[12.5px]"
                  >
                    <Download size={13} />
                    Download
                  </a>
                </div>
              </div>
            )}
          </section>

          {/* Persistent Workspace Gallery */}
          <section aria-label="Workspace image gallery" className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                Workspace gallery ({gallery.length})
              </h2>
              <button
                type="button"
                className="btn-icon"
                onClick={onRefreshGallery}
                aria-label="Refresh image gallery"
                title="Refresh gallery"
              >
                <RefreshCw size={14} />
              </button>
            </div>

            {gallery.length === 0 ? (
              <p className="text-[13px] m-0" style={{ color: 'var(--muted)' }}>
                Images generated in Studio or through the agent loop are saved in .harness/images/ and appear here.
              </p>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-3">
                {gallery.map((img) => {
                  const isSelected = selectedImage?.path === img.path && selectedImage?.url === img.url;
                  return (
                    <div
                      key={img.path || img.url}
                      className="group relative"
                      style={{
                        border: `1px solid ${isSelected ? 'var(--action)' : 'var(--line)'}`,
                        borderRadius: 'var(--r-sm)',
                        backgroundColor: 'var(--surface)',
                        overflow: 'hidden',
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedImage(img)}
                        className="media-frame !border-0 !rounded-none w-full aspect-square block cursor-pointer"
                        aria-label={`Inspect ${img.filename || img.path}`}
                      >
                        <img
                          src={img.url}
                          alt={img.prompt || img.filename || 'Gallery image'}
                          className="w-full h-full object-cover block"
                        />
                      </button>

                      <div className="absolute top-1.5 right-1.5 flex items-center gap-1 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity">
                        {img.prompt && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setStudioMode('generate');
                              setPrompt(img.prompt || '');
                              if (img.negative_prompt) setNegativePrompt(img.negative_prompt);
                              if (img.width) setWidth(img.width);
                              if (img.height) setHeight(img.height);
                              if (typeof img.seed === 'number') setSeedText(String(img.seed));
                            }}
                            aria-label={`Reuse settings from ${img.filename || 'image'}`}
                            title="Reuse prompt & seed"
                            className="w-7 h-7 inline-flex items-center justify-center cursor-pointer"
                            style={{
                              backgroundColor: 'var(--bg)',
                              border: '1px solid var(--line-strong)',
                              borderRadius: '3px',
                              color: 'var(--ink)',
                            }}
                          >
                            <RotateCcw size={12} />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            loadIntoEditor(img);
                          }}
                          aria-label={`Re-edit ${img.filename || 'image'}`}
                          title="Edit in studio"
                          className="w-7 h-7 inline-flex items-center justify-center cursor-pointer"
                          style={{
                            backgroundColor: 'var(--bg)',
                            border: '1px solid var(--line-strong)',
                            borderRadius: '3px',
                            color: 'var(--ink)',
                          }}
                        >
                          <Pencil size={12} />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onAttachToHarness({
                              path: img.path,
                              name: img.filename || 'image.png',
                              mime_type: 'image/png',
                              preview_url: img.url,
                            });
                          }}
                          aria-label={`Attach ${img.filename || 'image'} to harness`}
                          title="Attach to harness chat"
                          className="w-7 h-7 inline-flex items-center justify-center cursor-pointer"
                          style={{
                            backgroundColor: 'var(--bg)',
                            border: '1px solid var(--line-strong)',
                            borderRadius: '3px',
                            color: 'var(--ink)',
                          }}
                        >
                          <MessageSquare size={12} />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Full-Resolution Lightbox Modal */}
      {lightboxOpen && selectedImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-6"
          style={{ backgroundColor: 'rgba(0, 0, 0, 0.86)' }}
          onClick={() => setLightboxOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Full resolution image preview"
        >
          <div
            className="relative max-w-[92vw] max-h-[90vh] flex flex-col gap-3 p-4"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line-strong)',
              borderRadius: 'var(--r-lg)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4">
              <span className="font-mono-code text-[12.5px] truncate" style={{ color: 'var(--ink)' }}>
                {selectedImage.filename || selectedImage.path}
              </span>
              <button
                type="button"
                className="btn-icon !w-7 !h-7"
                onClick={() => setLightboxOpen(false)}
                aria-label="Close lightbox"
              >
                <X size={14} />
              </button>
            </div>
            <img
              src={selectedImage.url}
              alt={selectedImage.prompt || 'Full resolution'}
              className="max-w-full max-h-[76vh] object-contain block"
            />
          </div>
        </div>
      )}
    </div>
  );
}
