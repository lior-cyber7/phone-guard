import React, { useEffect, useRef, useState } from 'react';
import { Camera, Hand, MonitorPlay, Smartphone, SquareActivity, VideoOff } from 'lucide-react';
import {
  boxesIntersect,
  evaluatePickupHeuristic,
  expandBox,
} from '../core/stateMachine';
import type { CopyBundle } from '../core/i18n';
import type {
  AppSettings,
  BoundingBox,
  CameraMode,
  DetectionFrameResult,
  StepResult,
} from '../core/types';

export type SimPhonePose = 'none' | 'desk' | 'hand';

interface CameraPreviewProps {
  mode: CameraMode;
  onModeChange: (mode: CameraMode) => void;
  settings: AppSettings;
  step: StepResult;
  showOverlay: boolean;
  muted: boolean;
  activeMemeName: string | null;
  copy: CopyBundle;
  resetSignal: number;
  onDetectionFrame: (result: DetectionFrameResult) => void;
  onInstantTrigger: () => void;
}

const CANVAS_W = 640;
const CANVAS_H = 360;

export const CameraPreview: React.FC<CameraPreviewProps> = ({
  mode,
  onModeChange,
  settings,
  step,
  showOverlay,
  muted,
  activeMemeName,
  copy,
  resetSignal,
  onDetectionFrame,
  onInstantTrigger,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [simPose, setSimPose] = useState<SimPhonePose>('none');
  const [simPhonePos, setSimPhonePos] = useState<{ x: number; y: number }>({ x: 470, y: 270 });
  const [draggingPhone, setDraggingPhone] = useState(false);

  const [webcamActive, setWebcamActive] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [lastReason, setLastReason] = useState('no phone');

  const sustainedRef = useRef(0);
  const frameCounterRef = useRef(0);
  const prevPhoneCenterRef = useRef<{ x: number; y: number } | null>(null);
  const stationaryFramesRef = useRef(0);
  const lastResultRef = useRef<DetectionFrameResult>({
    phoneDetected: false,
    phonePickedUp: false,
    maxConfidence: 0,
    reason: 'init',
    isFresh: true,
    phones: [],
    persons: [],
    handPoints: [],
  });
  const onDetectionRef = useRef(onDetectionFrame);
  onDetectionRef.current = onDetectionFrame;

  const stepRef = useRef(step);
  stepRef.current = step;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const showOverlayRef = useRef(showOverlay);
  showOverlayRef.current = showOverlay;
  const mutedRef = useRef(muted);
  mutedRef.current = muted;
  const activeMemeRef = useRef(activeMemeName);
  activeMemeRef.current = activeMemeName;
  const simPoseRef = useRef(simPose);
  simPoseRef.current = simPose;
  const simPhonePosRef = useRef(simPhonePos);
  simPhonePosRef.current = simPhonePos;

  const setPosePreset = (pose: SimPhonePose) => {
    setSimPose(pose);
    if (pose === 'hand') {
      setSimPhonePos({ x: 315, y: 185 });
    } else if (pose === 'desk') {
      setSimPhonePos({ x: 485, y: 282 });
    }
  };

  useEffect(() => {
    if (resetSignal > 0 && simPoseRef.current === 'hand') {
      setSimPose('desk');
      setSimPhonePos({ x: 485, y: 282 });
    }
  }, [resetSignal]);

  // Simulator loop (20 FPS deterministic frame evaluation)
  useEffect(() => {
    if (mode !== 'simulator') return;

    let lastTick = performance.now();
    let smoothedFps = 20;

    const timer = window.setInterval(() => {
      const now = performance.now();
      const dt = Math.max(1, now - lastTick);
      lastTick = now;
      smoothedFps = smoothedFps * 0.85 + (1000 / dt) * 0.15;
      setFps(smoothedFps);

      const cfg = settingsRef.current;
      const curStep = stepRef.current;
      const pose = simPoseRef.current;
      const pPos = simPhonePosRef.current;

      const personBox: BoundingBox = { x1: 210, y1: 72, x2: 410, y2: 335 };
      // Face/upper-chest zone (top 45%) prevents desk-level phones near torso from false-triggering
      const personUpperZone: BoundingBox = {
        x1: personBox.x1,
        y1: personBox.y1,
        x2: personBox.x2,
        y2: personBox.y1 + Math.round((personBox.y2 - personBox.y1) * 0.45),
      };
      const handPoints = [
        { x: 278, y: 205 },
        { x: 325, y: 192 },
        { x: 350, y: 215 },
      ];

      let detResult: DetectionFrameResult;

      if (curStep.paused) {
        detResult = {
          phoneDetected: false,
          phonePickedUp: false,
          maxConfidence: 0,
          reason: 'paused',
          isFresh: true,
          phones: [],
          persons: [],
          handPoints: [],
        };
      } else {
        frameCounterRef.current += 1;
        const shouldAnalyze = frameCounterRef.current % cfg.processEveryNFrames === 0;
        if (!shouldAnalyze) {
          detResult = { ...lastResultRef.current, isFresh: false };
        } else {
          const phoneBox: BoundingBox | null =
            pose === 'none'
              ? null
              : {
                  x1: Math.round(pPos.x - 22),
                  y1: Math.round(pPos.y - 38),
                  x2: Math.round(pPos.x + 22),
                  y2: Math.round(pPos.y + 38),
                };

          const roiBox: BoundingBox | null = cfg.useRoi
            ? {
                x1: Math.round(cfg.roi[0] * CANVAS_W),
                y1: Math.round(cfg.roi[1] * CANVAS_H),
                x2: Math.round(cfg.roi[2] * CANVAS_W),
                y2: Math.round(cfg.roi[3] * CANVAS_H),
              }
            : null;

          const phoneInRoi = phoneBox !== null && (roiBox === null || boxesIntersect(phoneBox, roiBox));
          const conf = pose === 'hand' ? 0.89 : pose === 'desk' ? 0.62 : 0;

          if (phoneInRoi && phoneBox && conf >= cfg.confidenceThreshold) {
            const expanded = expandBox(phoneBox, 42, CANVAS_W, CANVAS_H);
            const nearHandCount = handPoints.filter(
              (pt) =>
                pt.x >= expanded.x1 &&
                pt.x <= expanded.x2 &&
                pt.y >= expanded.y1 &&
                pt.y <= expanded.y2
            ).length;
            const nearHand = nearHandCount >= 2;
            const nearFaceOrChest = boxesIntersect(expanded, personUpperZone);
            const isNear = nearHand || nearFaceOrChest;

            const prevCenter = prevPhoneCenterRef.current;
            const movedDist = prevCenter
              ? Math.hypot(pPos.x - prevCenter.x, pPos.y - prevCenter.y)
              : 0;
            prevPhoneCenterRef.current = { x: pPos.x, y: pPos.y };

            if (movedDist < 4 && pPos.y >= 245) {
              stationaryFramesRef.current += 1;
            } else {
              stationaryFramesRef.current = 0;
            }
            const stationaryOnDesk = stationaryFramesRef.current >= 2 && !nearHand;

            if (conf >= cfg.highConfidenceThreshold) {
              sustainedRef.current += 1;
            } else {
              sustainedRef.current = 0;
            }
            const sustainedOk = sustainedRef.current >= cfg.sustainedFrames;
            const { pickedUp, reason } = evaluatePickupHeuristic({
              strategy: cfg.strategy,
              anyProximity: isNear,
              phoneDetected: true,
              sustainedOk,
              stationaryOnDesk,
              deskRejection: cfg.deskRejection,
            });

            detResult = {
              phoneDetected: true,
              phonePickedUp: pickedUp,
              maxConfidence: conf,
              reason,
              isFresh: true,
              phones: [{ bbox: phoneBox, confidence: conf, nearHandOrPerson: isNear && !stationaryOnDesk }],
              persons: [personBox],
              handPoints,
            };
          } else {
            sustainedRef.current = 0;
            prevPhoneCenterRef.current = null;
            stationaryFramesRef.current = 0;
            detResult = {
              phoneDetected: false,
              phonePickedUp: false,
              maxConfidence: 0,
              reason: pose !== 'none' && !phoneInRoi ? 'outside ROI' : 'no phone',
              isFresh: true,
              phones: [],
              persons: [personBox],
              handPoints,
            };
          }
        }
      }

      lastResultRef.current = detResult;
      setLastReason(detResult.reason);
      onDetectionRef.current(detResult);

      // Draw Simulator Scene + Debug Overlay
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Room background
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

      // Subtle desk surface
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(0, 265, CANVAS_W, 95);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, 265);
      ctx.lineTo(CANVAS_W, 265);
      ctx.stroke();

      // Person silhouette (head + shoulders + arms)
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.arc(310, 118, 34, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.roundRect(245, 160, 130, 120, 24);
      ctx.fill();

      // Raised hand zone visual cue
      ctx.fillStyle = '#475569';
      ctx.beginPath();
      ctx.arc(316, 200, 18, 0, Math.PI * 2);
      ctx.fill();

      // Phone graphic
      if (pose !== 'none') {
        const px = pPos.x - 18;
        const py = pPos.y - 32;
        ctx.fillStyle = '#020617';
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(px, py, 36, 64, 6);
        ctx.fill();
        ctx.stroke();

        // Phone screen glow
        ctx.fillStyle = pose === 'hand' ? '#38bdf8' : '#1e293b';
        ctx.fillRect(px + 4, py + 7, 28, 48);
      }

      drawDebugHudOnCanvas(
        ctx,
        detResult,
        curStep,
        cfg,
        smoothedFps,
        showOverlayRef.current,
        mutedRef.current,
        activeMemeRef.current
      );
    }, 50);

    return () => window.clearInterval(timer);
  }, [mode]);

  // Real Webcam + TensorFlow COCO-SSD mode
  useEffect(() => {
    if (mode !== 'webcam' || !webcamActive) return;

    let cancelled = false;
    let stream: MediaStream | null = null;
    let rafId = 0;

    async function startWebcamAndModel() {
      setWebcamError(null);
      setModelLoading(true);
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('Webcam API unavailable in this browser.');
        }
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: 'user' },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();

        const tf = await import('@tensorflow/tfjs');
        await tf.ready();
        const cocoSsd = await import('@tensorflow-models/coco-ssd');
        const model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
        if (cancelled) return;
        setModelLoading(false);

        let lastTime = performance.now();
        let smoothedFps = 15;

        const loop = async () => {
          if (cancelled) return;
          const now = performance.now();
          const dt = Math.max(1, now - lastTime);
          lastTime = now;
          smoothedFps = smoothedFps * 0.8 + (1000 / dt) * 0.2;
          setFps(smoothedFps);

          const canvas = canvasRef.current;
          const vid = videoRef.current;
          if (canvas && vid && vid.readyState >= 2) {
            const ctx = canvas.getContext('2d');
            if (ctx) {
              ctx.drawImage(vid, 0, 0, CANVAS_W, CANVAS_H);
              const cfg = settingsRef.current;
              const curStep = stepRef.current;

              frameCounterRef.current += 1;
              let detResult = lastResultRef.current;

              if (curStep.paused) {
                detResult = {
                  phoneDetected: false,
                  phonePickedUp: false,
                  maxConfidence: 0,
                  reason: 'paused',
                  isFresh: true,
                  phones: [],
                  persons: [],
                  handPoints: [],
                };
              } else if (frameCounterRef.current % cfg.processEveryNFrames !== 0) {
                detResult = { ...lastResultRef.current, isFresh: false };
              } else {
                const predictions = await model.detect(vid, 12, cfg.confidenceThreshold);
                const persons: BoundingBox[] = [];
                const rawPhones: Array<{ bbox: BoundingBox; score: number }> = [];

                const scaleX = CANVAS_W / (vid.videoWidth || CANVAS_W);
                const scaleY = CANVAS_H / (vid.videoHeight || CANVAS_H);

                for (const pred of predictions) {
                  const [bx, by, bw, bh] = pred.bbox;
                  const bbox: BoundingBox = {
                    x1: Math.round(bx * scaleX),
                    y1: Math.round(by * scaleY),
                    x2: Math.round((bx + bw) * scaleX),
                    y2: Math.round((by + bh) * scaleY),
                  };
                  if (pred.class === 'person') {
                    persons.push(bbox);
                  } else if (pred.class === 'cell phone') {
                    rawPhones.push({ bbox, score: pred.score });
                  }
                }

                const roiBox: BoundingBox | null = cfg.useRoi
                  ? {
                      x1: Math.round(cfg.roi[0] * CANVAS_W),
                      y1: Math.round(cfg.roi[1] * CANVAS_H),
                      x2: Math.round(cfg.roi[2] * CANVAS_W),
                      y2: Math.round(cfg.roi[3] * CANVAS_H),
                    }
                  : null;

                let maxConf = 0;
                let anyProximity = false;
                const phones = rawPhones
                  .filter((p) => roiBox === null || boxesIntersect(p.bbox, roiBox))
                  .map((p) => {
                    maxConf = Math.max(maxConf, p.score);
                    const expanded = expandBox(p.bbox, 45, CANVAS_W, CANVAS_H);
                    const nearPerson = persons.some((person) => {
                      const zone: BoundingBox = {
                        x1: person.x1,
                        y1: person.y1,
                        x2: person.x2,
                        y2: person.y1 + Math.round((person.y2 - person.y1) * 0.45),
                      };
                      return boxesIntersect(expanded, zone);
                    });
                    anyProximity = anyProximity || nearPerson;
                    return { bbox: p.bbox, confidence: p.score, nearHandOrPerson: nearPerson };
                  });

                const phoneDetected = phones.length > 0;
                let stationaryOnDesk = false;
                if (phones.length > 0) {
                  const first = phones[0].bbox;
                  const primaryCenter = {
                    x: (first.x1 + first.x2) / 2,
                    y: (first.y1 + first.y2) / 2,
                  };
                  const prev = prevPhoneCenterRef.current;
                  const dist = prev ? Math.hypot(primaryCenter.x - prev.x, primaryCenter.y - prev.y) : 0;
                  prevPhoneCenterRef.current = primaryCenter;
                  if (dist < 6 && primaryCenter.y > CANVAS_H * 0.65) {
                    stationaryFramesRef.current += 1;
                  } else {
                    stationaryFramesRef.current = 0;
                  }
                  stationaryOnDesk = stationaryFramesRef.current >= 4 && !anyProximity;
                } else {
                  prevPhoneCenterRef.current = null;
                  stationaryFramesRef.current = 0;
                }

                if (phoneDetected && maxConf >= cfg.highConfidenceThreshold) {
                  sustainedRef.current += 1;
                } else {
                  sustainedRef.current = 0;
                }
                const sustainedOk = sustainedRef.current >= cfg.sustainedFrames;
                const { pickedUp, reason } = evaluatePickupHeuristic({
                  strategy: cfg.strategy,
                  anyProximity,
                  phoneDetected,
                  sustainedOk,
                  stationaryOnDesk,
                  deskRejection: cfg.deskRejection,
                });

                detResult = {
                  phoneDetected,
                  phonePickedUp: pickedUp,
                  maxConfidence: maxConf,
                  reason,
                  isFresh: true,
                  phones,
                  persons,
                  handPoints: [],
                };
              }

              lastResultRef.current = detResult;
              setLastReason(detResult.reason);
              onDetectionRef.current(detResult);

              drawDebugHudOnCanvas(
                ctx,
                detResult,
                curStep,
                cfg,
                smoothedFps,
                showOverlayRef.current,
                mutedRef.current,
                activeMemeRef.current
              );
            }
          }
          rafId = window.requestAnimationFrame(loop);
        };
        rafId = window.requestAnimationFrame(loop);
      } catch (err) {
        if (!cancelled) {
          setModelLoading(false);
          setWebcamActive(false);
          setWebcamError(err instanceof Error ? err.message : copy.webcamErrorHint);
        }
      }
    }

    startWebcamAndModel();

    return () => {
      cancelled = true;
      if (rafId) window.cancelAnimationFrame(rafId);
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
    };
  }, [mode, webcamActive, copy.webcamErrorHint]);

  const handleCanvasPointer = (e: React.PointerEvent<HTMLCanvasElement>, isDown: boolean) => {
    if (mode !== 'simulator') return;
    if (isDown) setDraggingPhone(true);
    if (!isDown && !draggingPhone) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(30, Math.min(CANVAS_W - 30, ((e.clientX - rect.left) / rect.width) * CANVAS_W));
    const y = Math.max(85, Math.min(CANVAS_H - 38, ((e.clientY - rect.top) / rect.height) * CANVAS_H));
    setSimPhonePos({ x, y });
    setSimPose(y < 245 && x > 190 && x < 430 ? 'hand' : 'desk');
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
      {/* Mode switcher & simulator actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800 bg-slate-900/80">
        <div className="flex items-center gap-1 p-1 bg-slate-950 border border-slate-800 rounded-lg">
          <button
            type="button"
            onClick={() => {
              setWebcamActive(false);
              onModeChange('simulator');
            }}
            className={`flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              mode === 'simulator'
                ? 'bg-emerald-600 text-white'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            <SquareActivity className="w-3.5 h-3.5" />
            <span>{copy.modeSimulator}</span>
          </button>
          <button
            type="button"
            onClick={() => onModeChange('webcam')}
            className={`flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              mode === 'webcam'
                ? 'bg-emerald-600 text-white'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            <span>{copy.modeWebcam}</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {mode === 'simulator' ? (
            <>
              <button
                type="button"
                onClick={() => setPosePreset('hand')}
                className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                  simPose === 'hand'
                    ? 'bg-amber-500/20 border-amber-500 text-amber-300'
                    : 'bg-slate-950 border-slate-700 text-slate-200 hover:border-slate-500'
                }`}
              >
                <Hand className="w-3.5 h-3.5" />
                <span>{copy.simPickup}</span>
              </button>
              <button
                type="button"
                onClick={() => setPosePreset('desk')}
                className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                  simPose === 'desk'
                    ? 'bg-sky-500/20 border-sky-500 text-sky-300'
                    : 'bg-slate-950 border-slate-700 text-slate-200 hover:border-slate-500'
                }`}
              >
                <Smartphone className="w-3.5 h-3.5" />
                <span>{copy.simPutDown}</span>
              </button>
              <button
                type="button"
                onClick={() => setPosePreset('none')}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                  simPose === 'none'
                    ? 'bg-slate-800 border-slate-600 text-slate-100'
                    : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {copy.simNoPhone}
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => setWebcamActive((prev) => !prev)}
              className={`flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
                webcamActive
                  ? 'bg-rose-600 hover:bg-rose-500 text-white'
                  : 'bg-emerald-600 hover:bg-emerald-500 text-white'
              }`}
            >
              <Camera className="w-3.5 h-3.5" />
              <span>{webcamActive ? copy.webcamStop : copy.webcamStart}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onInstantTrigger}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
          >
            <MonitorPlay className="w-3.5 h-3.5" />
            <span>{copy.simTriggerNow}</span>
          </button>
        </div>
      </div>

      {/* Viewport */}
      <div className="relative bg-slate-950 aspect-video w-full flex items-center justify-center">
        <video ref={videoRef} className="hidden" playsInline muted />
        <canvas
          ref={canvasRef}
          dir="ltr"
          width={CANVAS_W}
          height={CANVAS_H}
          data-testid="detection-canvas"
          data-state={step.state}
          onPointerDown={(e) => handleCanvasPointer(e, true)}
          onPointerMove={(e) => handleCanvasPointer(e, false)}
          onPointerUp={() => setDraggingPhone(false)}
          onPointerLeave={() => setDraggingPhone(false)}
          className={`w-full h-full object-contain ${
            mode === 'simulator' ? 'cursor-crosshair' : ''
          }`}
        />

        {mode === 'webcam' && !webcamActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-slate-950/90 p-6 text-center">
            <VideoOff className="w-10 h-10 text-slate-500" />
            <p className="text-sm text-slate-300 max-w-md">
              {webcamError ? copy.webcamErrorHint : copy.webcamReady}
            </p>
            {webcamError && (
              <p className="text-xs font-mono text-rose-400 max-w-md">{webcamError}</p>
            )}
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setWebcamActive(true)}
                className="px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white transition-colors"
              >
                {copy.webcamStart}
              </button>
              <button
                type="button"
                onClick={() => onModeChange('simulator')}
                className="px-4 py-2 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors"
              >
                {copy.modeSimulator}
              </button>
            </div>
          </div>
        )}

        {mode === 'webcam' && modelLoading && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-950/80">
            <p className="text-sm font-medium text-emerald-400">{copy.webcamLoadingModel}</p>
          </div>
        )}
      </div>

      {/* Clean unboxed telemetry strip */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-2.5 border-t border-slate-800 text-xs text-slate-400 tabular-nums">
        <div className="flex items-center gap-2">
          <span className="font-mono text-slate-200">{fps.toFixed(1)} FPS</span>
          <span aria-hidden="true">·</span>
          <span>{lastReason}</span>
        </div>
        <div className="flex items-center gap-2">
          <span>
            {simPose === 'hand'
              ? copy.simPhoneHeld
              : simPose === 'desk'
                ? copy.simPhoneOnDesk
                : copy.simNoPhone}
          </span>
        </div>
      </div>
    </div>
  );
};

function drawDebugHudOnCanvas(
  ctx: CanvasRenderingContext2D,
  det: DetectionFrameResult,
  step: StepResult,
  cfg: AppSettings,
  fps: number,
  showOverlay: boolean,
  muted: boolean,
  activeMemeName: string | null
) {
  if (!showOverlay) return;

  ctx.save();
  ctx.direction = 'ltr';
  ctx.textAlign = 'left';

  if (cfg.useRoi) {
    const rx1 = Math.round(cfg.roi[0] * CANVAS_W);
    const ry1 = Math.round(cfg.roi[1] * CANVAS_H);
    const rx2 = Math.round(cfg.roi[2] * CANVAS_W);
    const ry2 = Math.round(cfg.roi[3] * CANVAS_H);
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 2;
    ctx.strokeRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
    ctx.fillStyle = '#facc15';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillText('ROI', rx1 + 6, Math.max(76, ry1 + 16));
  }

  for (const person of det.persons) {
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.strokeRect(person.x1, person.y1, person.x2 - person.x1, person.y2 - person.y1);
  }

  for (const pt of det.handPoints) {
    ctx.fillStyle = '#fde047';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  for (const phone of det.phones) {
    const color = phone.nearHandOrPerson ? '#22c55e' : '#f59e0b';
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(
      phone.bbox.x1,
      phone.bbox.y1,
      phone.bbox.x2 - phone.bbox.x1,
      phone.bbox.y2 - phone.bbox.y1
    );
    ctx.fillStyle = color;
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const label = `PHONE ${phone.confidence.toFixed(2)}${phone.nearHandOrPerson ? ' [HELD]' : ''}`;
    ctx.fillText(label, phone.bbox.x1, Math.max(66, phone.bbox.y1 - 6));
  }

  // Top HUD bar matching Python OpenCV overlay
  ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
  ctx.fillRect(0, 0, CANVAS_W, 54);

  const stateColors: Record<string, string> = {
    IDLE: '#94a3b8',
    DETECTING: '#facc15',
    PLAYING: '#ef4444',
    COOLDOWN: '#fb923c',
  };
  const label = step.paused ? 'PAUSED' : step.state;
  ctx.fillStyle = step.paused ? '#94a3b8' : stateColors[step.state];
  ctx.font = '700 13px "JetBrains Mono", monospace';

  let statusLine = `STATE: ${label} | FPS: ${fps.toFixed(1)} | ${det.reason}`;
  if (step.state === 'DETECTING') {
    statusLine += ` | Confirm: ${step.confirmHits}/${step.confirmTotal}`;
  } else if (step.state === 'PLAYING' && step.absenceRemainingSec > 0) {
    statusLine += ` | Stop in: ${step.absenceRemainingSec.toFixed(1)}s`;
  } else if (step.state === 'COOLDOWN') {
    statusLine += ` | Cooldown: ${step.cooldownRemainingSec.toFixed(1)}s`;
  }
  ctx.fillText(statusLine, 12, 22);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '400 11px "JetBrains Mono", monospace';
  const baseControls = `[P] Pause  [M] Mute (${muted ? 'ON' : 'OFF'})  [N] Next  [D] Overlay`;
  const controlLine =
    activeMemeName && step.state === 'PLAYING'
      ? `Meme: ${activeMemeName.slice(0, 22)} | ${baseControls}`
      : baseControls;
  ctx.fillText(controlLine, 12, 42);
  ctx.restore();
}
