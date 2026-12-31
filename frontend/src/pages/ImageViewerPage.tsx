import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Maximize2,
  Minimize2,
  Move,
  RotateCcw,
  Square,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { apiClient } from "../api/client";
import { BoundingBox, useApp } from "../context/AppContext";

type InteractionMode = "box" | "pan";

export const ImageViewerPage: React.FC = () => {
  const {
    backendOnline,
    activeImageMeta,
    setActiveImageMeta,
    activeSliceSrc,
    setActiveSliceSrc,
    activePhase,
    setActivePhase,
    activeSlice,
    setActiveSlice,
    activeBox,
    setActiveBox,
    addLog,
  } = useApp();

  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [mode, setMode] = useState<InteractionMode>("box");
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [windowLevel, setWindowLevel] = useState(50);
  const [windowWidth, setWindowWidth] = useState(100);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  // Canvas drag state
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<BoundingBox | null>(null);

  // Load image element whenever activeSliceSrc changes
  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      drawCanvas();
    };
    img.src = activeSliceSrc;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeSliceSrc]);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#05080f";
    ctx.fillRect(0, 0, cw, ch);

    // Base fit scale mapping original image -> canvas
    const baseScale = Math.min(cw / img.width, ch / img.height);
    const totalScale = baseScale * zoom;
    const drawW = img.width * totalScale;
    const drawH = img.height * totalScale;
    const offsetX = (cw - drawW) / 2 + pan.x;
    const offsetY = (ch - drawH) / 2 + pan.y;

    // Effective contrast & brightness incorporating windowing sliders
    const winContrast = Math.max(20, (contrast * 100) / Math.max(windowWidth, 10));
    const winBright = brightness + (50 - windowLevel) * 0.8;
    ctx.save();
    ctx.filter = `brightness(${winBright}%) contrast(${winContrast}%)`;
    ctx.drawImage(img, offsetX, offsetY, drawW, drawH);
    ctx.restore();

    const boxToDraw = draftBox || activeBox;
    if (boxToDraw) {
      const [x1, y1, x2, y2] = boxToDraw;
      const cx1 = offsetX + x1 * totalScale;
      const cy1 = offsetY + y1 * totalScale;
      const cx2 = offsetX + x2 * totalScale;
      const cy2 = offsetY + y2 * totalScale;

      ctx.strokeStyle = "#06b6d4";
      ctx.lineWidth = 2;
      ctx.strokeRect(cx1, cy1, cx2 - cx1, cy2 - cy1);
      ctx.fillStyle = "rgba(6, 182, 212, 0.12)";
      ctx.fillRect(cx1, cy1, cx2 - cx1, cy2 - cy1);

      // Corner handles
      ctx.fillStyle = "#22d3ee";
      for (const [hx, hy] of [
        [cx1, cy1],
        [cx2, cy1],
        [cx1, cy2],
        [cx2, cy2],
      ]) {
        ctx.fillRect(hx - 3, hy - 3, 6, 6);
      }
    }
  }, [activeBox, brightness, contrast, draftBox, pan, windowLevel, windowWidth, zoom]);

  useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  const canvasToImageCoords = (clientX: number, clientY: number): { x: number; y: number } => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const cx = ((clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((clientY - rect.top) / rect.height) * canvas.height;

    const baseScale = Math.min(canvas.width / img.width, canvas.height / img.height);
    const totalScale = baseScale * zoom;
    const drawW = img.width * totalScale;
    const drawH = img.height * totalScale;
    const offsetX = (canvas.width - drawW) / 2 + pan.x;
    const offsetY = (canvas.height - drawH) / 2 + pan.y;

    const ix = Math.max(0, Math.min(img.width - 1, Math.round((cx - offsetX) / totalScale)));
    const iy = Math.max(0, Math.min(img.height - 1, Math.round((cy - offsetY) / totalScale)));
    return { x: ix, y: iy };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    setDragging(true);
    if (mode === "pan") {
      setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    } else {
      const pt = canvasToImageCoords(e.clientX, e.clientY);
      setDragStart(pt);
      setDraftBox([pt.x, pt.y, pt.x + 1, pt.y + 1]);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragging || !dragStart) return;
    if (mode === "pan") {
      setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
    } else {
      const pt = canvasToImageCoords(e.clientX, e.clientY);
      const x1 = Math.min(dragStart.x, pt.x);
      const y1 = Math.min(dragStart.y, pt.y);
      const x2 = Math.max(dragStart.x, pt.x);
      const y2 = Math.max(dragStart.y, pt.y);
      setDraftBox([x1, y1, x2, y2]);
    }
  };

  const handleMouseUp = () => {
    if (dragging && mode === "box" && draftBox) {
      if (draftBox[2] - draftBox[0] >= 4 && draftBox[3] - draftBox[1] >= 4) {
        setActiveBox(draftBox);
      }
      setDraftBox(null);
    }
    setDragging(false);
    setDragStart(null);
  };

  const handleFileUpload = async (file: File) => {
    setUploadError(null);
    setUploading(true);
    try {
      if (backendOnline) {
        const meta = await apiClient.uploadImage(file);
        const midSlice = Math.floor(meta.num_slices / 2);
        const sl = await apiClient.getImageSlice(meta.image_id, 0, midSlice);
        setActiveImageMeta(meta);
        setActivePhase(0);
        setActiveSlice(midSlice);
        setActiveSliceSrc(`data:image/png;base64,${sl.image_base64_png}`);
        if (meta.default_box && meta.default_box.length === 4) {
          setActiveBox(meta.default_box as BoundingBox);
        }
        addLog("success", `Uploaded ${meta.filename} (${meta.width}x${meta.height}, ${meta.num_slices} slices).`);
      } else {
        if (file.name.endsWith(".nii") || file.name.endsWith(".nii.gz")) {
          throw new Error("NIfTI (.nii / .nii.gz) parsing requires FastAPI backend connection.");
        }
        const url = URL.createObjectURL(file);
        const im = new Image();
        im.onload = () => {
          setActiveImageMeta({
            image_id: "local_preview",
            filename: file.name,
            width: im.width,
            height: im.height,
            num_slices: 1,
            num_phases: 1,
            is_nifti: false,
            is_demo: false,
            voxel_spacing: null,
            orientation: null,
            default_box: [
              Math.floor(im.width / 4),
              Math.floor(im.height / 4),
              Math.floor((3 * im.width) / 4),
              Math.floor((3 * im.height) / 4),
            ],
            note: "Local client-side preview (backend offline).",
          });
          setActiveSliceSrc(url);
          setActiveBox([
            Math.floor(im.width / 4),
            Math.floor(im.height / 4),
            Math.floor((3 * im.width) / 4),
            Math.floor((3 * im.height) / 4),
          ]);
        };
        im.src = url;
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Upload failed";
      setUploadError(msg);
      addLog("error", `Upload error: ${msg}`);
    } finally {
      setUploading(false);
    }
  };

  const handleSliceOrPhaseChange = async (nextPhase: number, nextSlice: number) => {
    setActivePhase(nextPhase);
    setActiveSlice(nextSlice);
    if (backendOnline) {
      try {
        const sl = await apiClient.getImageSlice(
          activeImageMeta.image_id,
          nextPhase,
          nextSlice
        );
        setActiveSliceSrc(`data:image/png;base64,${sl.image_base64_png}`);
      } catch (err) {
        addLog("error", `Slice load failed: ${err instanceof Error ? err.message : "unknown"}`);
      }
    }
  };

  const loadDemoImage = async () => {
    setUploadError(null);
    if (backendOnline) {
      const meta = await apiClient.getImageMetadata("demo");
      const sl = await apiClient.getImageSlice("demo", 0, 0);
      setActiveImageMeta(meta);
      setActiveSliceSrc(`data:image/png;base64,${sl.image_base64_png}`);
    } else {
      setActiveSliceSrc("/img_demo.png");
    }
    setActivePhase(0);
    setActiveSlice(0);
    setActiveBox([95, 255, 190, 350]);
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      await containerRef.current.requestFullscreen();
      setIsFullscreen(true);
    } else {
      await document.exitFullscreen();
      setIsFullscreen(false);
    }
  };

  return (
    <div ref={containerRef} className="grid grid-cols-1 lg:grid-cols-12 gap-5 max-w-7xl mx-auto">
      {/* Left Controls */}
      <div className="lg:col-span-4 space-y-4">
        {/* Drag-and-drop Upload */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) void handleFileUpload(f);
          }}
          className={`p-4 rounded-lg border-2 border-dashed transition-colors ${
            dragOver
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-300 dark:border-[#223049] bg-white dark:bg-[#0f1623]"
          }`}
        >
          <div className="flex flex-col items-center text-center gap-2">
            <Upload className="w-6 h-6 text-cyan-400" />
            <div className="text-xs font-semibold">
              {uploading ? "Uploading & Parsing..." : "Drop PNG, JPG, or NIfTI (.nii / .nii.gz)"}
            </div>
            <label className="cursor-pointer px-3 py-1.5 rounded bg-cyan-600 text-white text-xs font-medium hover:bg-cyan-500">
              Choose File
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.nii,.nii.gz"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFileUpload(f);
                }}
              />
            </label>
            <button
              type="button"
              onClick={() => void loadDemoImage()}
              className="text-[11px] text-cyan-500 hover:underline"
            >
              Load MedSAM Demo Image + Box [95, 255, 190, 350]
            </button>
          </div>
          {uploadError && (
            <div className="mt-2 p-2 rounded bg-rose-500/15 text-rose-400 text-[11px]">
              {uploadError}
            </div>
          )}
        </div>

        {/* Metadata */}
        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2 text-xs">
          <div className="font-semibold">Image Metadata</div>
          <div className="grid grid-cols-2 gap-1.5 text-slate-600 dark:text-slate-300">
            <span>Filename:</span>
            <span className="font-mono truncate">{activeImageMeta.filename}</span>
            <span>Dimensions:</span>
            <span className="font-mono">
              {activeImageMeta.width} × {activeImageMeta.height}
            </span>
            <span>Slice / Phase:</span>
            <span className="font-mono">
              {activeSlice + 1}/{activeImageMeta.num_slices} · T={activePhase + 1}/
              {activeImageMeta.num_phases}
            </span>
            <span>Voxel Spacing:</span>
            <span className="font-mono">
              {activeImageMeta.voxel_spacing
                ? `${activeImageMeta.voxel_spacing.join(" × ")} mm`
                : "Not available"}
            </span>
            <span>Orientation:</span>
            <span className="font-mono">
              {activeImageMeta.orientation
                ? activeImageMeta.orientation.join("")
                : "Not available"}
            </span>
          </div>
          {activeImageMeta.is_demo && (
            <div className="p-2 rounded bg-teal-500/10 border border-teal-500/30 text-teal-600 dark:text-teal-300 text-[11px]">
              Demonstration image (CT liver slice from upstream MedSAM) — not a confirmed cardiac MRI scan.
            </div>
          )}
        </div>

        {/* Slice & Windowing Controls */}
        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3 text-xs">
          {activeImageMeta.num_slices > 1 && (
            <label className="block space-y-1">
              <div className="flex justify-between">
                <span>Slice Z</span>
                <span className="font-mono">
                  {activeSlice + 1} / {activeImageMeta.num_slices}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={activeImageMeta.num_slices - 1}
                value={activeSlice}
                onChange={(e) =>
                  void handleSliceOrPhaseChange(activePhase, Number(e.target.value))
                }
                className="w-full accent-cyan-500"
              />
            </label>
          )}
          {activeImageMeta.num_phases > 1 && (
            <label className="block space-y-1">
              <div className="flex justify-between">
                <span>Cardiac Phase T</span>
                <span className="font-mono">
                  {activePhase + 1} / {activeImageMeta.num_phases}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={activeImageMeta.num_phases - 1}
                value={activePhase}
                onChange={(e) =>
                  void handleSliceOrPhaseChange(Number(e.target.value), activeSlice)
                }
                className="w-full accent-cyan-500"
              />
            </label>
          )}

          <label className="block space-y-1">
            <div className="flex justify-between">
              <span>Brightness</span>
              <span className="font-mono">{brightness}%</span>
            </div>
            <input
              type="range"
              min={30}
              max={200}
              value={brightness}
              onChange={(e) => setBrightness(Number(e.target.value))}
              className="w-full accent-cyan-500"
            />
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between">
              <span>Contrast</span>
              <span className="font-mono">{contrast}%</span>
            </div>
            <input
              type="range"
              min={30}
              max={250}
              value={contrast}
              onChange={(e) => setContrast(Number(e.target.value))}
              className="w-full accent-cyan-500"
            />
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between">
              <span>Window Level / Width</span>
              <span className="font-mono">
                {windowLevel} / {windowWidth}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="range"
                min={0}
                max={100}
                value={windowLevel}
                onChange={(e) => setWindowLevel(Number(e.target.value))}
                className="w-full accent-teal-500"
              />
              <input
                type="range"
                min={20}
                max={200}
                value={windowWidth}
                onChange={(e) => setWindowWidth(Number(e.target.value))}
                className="w-full accent-teal-500"
              />
            </div>
          </label>
        </div>

        {/* Bounding Box Coordinates Editor */}
        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold">Bounding Box (Original Image Coords)</span>
            <button
              type="button"
              onClick={() => setActiveBox(null)}
              className="text-rose-400 hover:underline flex items-center gap-1"
            >
              <Trash2 className="w-3 h-3" /> Remove
            </button>
          </div>
          {activeBox ? (
            <div className="grid grid-cols-2 gap-2">
              {(["x1", "y1", "x2", "y2"] as const).map((lbl, idx) => (
                <label key={lbl} className="space-y-1">
                  <span className="text-slate-500 uppercase">{lbl}</span>
                  <input
                    type="number"
                    value={activeBox[idx]}
                    min={0}
                    max={idx % 2 === 0 ? activeImageMeta.width - 1 : activeImageMeta.height - 1}
                    onChange={(e) => {
                      const next = [...activeBox] as BoundingBox;
                      next[idx] = Number(e.target.value);
                      if (next[2] > next[0] && next[3] > next[1]) {
                        setActiveBox(next);
                      }
                    }}
                    className="w-full px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono"
                  />
                </label>
              ))}
            </div>
          ) : (
            <div className="text-slate-500">Drag on the canvas to draw a bounding box.</div>
          )}
        </div>
      </div>

      {/* Right Canvas Area */}
      <div className="lg:col-span-8 p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMode("box")}
              className={`px-2.5 py-1.5 rounded text-xs font-medium flex items-center gap-1 border ${
                mode === "box"
                  ? "bg-cyan-500/20 border-cyan-500 text-cyan-400"
                  : "border-slate-300 dark:border-[#223049]"
              }`}
            >
              <Square className="w-3.5 h-3.5" /> Draw Box
            </button>
            <button
              type="button"
              onClick={() => setMode("pan")}
              className={`px-2.5 py-1.5 rounded text-xs font-medium flex items-center gap-1 border ${
                mode === "pan"
                  ? "bg-cyan-500/20 border-cyan-500 text-cyan-400"
                  : "border-slate-300 dark:border-[#223049]"
              }`}
            >
              <Move className="w-3.5 h-3.5" /> Pan
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))}
              className="p-1.5 rounded border border-slate-300 dark:border-[#223049]"
              title="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
              className="p-1.5 rounded border border-slate-300 dark:border-[#223049]"
              title="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
                setBrightness(100);
                setContrast(100);
                setWindowLevel(50);
                setWindowWidth(100);
              }}
              className="px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] text-xs flex items-center gap-1"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset View
            </button>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span className="font-mono text-slate-400">Zoom: {(zoom * 100).toFixed(0)}%</span>
            <button
              type="button"
              onClick={() => void toggleFullscreen()}
              className="p-1.5 rounded border border-slate-300 dark:border-[#223049]"
              title="Fullscreen"
            >
              {isFullscreen ? (
                <Minimize2 className="w-3.5 h-3.5" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        </div>

        <div className="w-full flex justify-center bg-[#05080f] rounded border border-[#223049] overflow-hidden">
          <canvas
            ref={canvasRef}
            width={640}
            height={640}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            onWheel={(e) => {
              e.preventDefault();
              setZoom((z) =>
                Math.max(0.5, Math.min(4, +(z + (e.deltaY < 0 ? 0.15 : -0.15)).toFixed(2)))
              );
            }}
            className={`max-w-full h-auto ${
              mode === "pan" ? "cursor-grab active:cursor-grabbing" : "cursor-crosshair"
            }`}
          />
        </div>
      </div>
    </div>
  );
};
