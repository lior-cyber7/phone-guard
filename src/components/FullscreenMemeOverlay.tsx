import React, { useEffect, useRef } from 'react';
import { SkipForward, Volume2, VolumeX, X } from 'lucide-react';
import type { CopyBundle } from '../core/i18n';
import type { MemeItem, PlaybackMode } from '../core/types';

interface FullscreenMemeOverlayProps {
  meme: MemeItem | null;
  muted: boolean;
  volume: number;
  playbackMode: PlaybackMode;
  absenceRemainingSec: number;
  copy: CopyBundle;
  onToggleMute: () => void;
  onNextMeme: () => void;
  onStop: () => void;
  onPlaybackFinished: () => void;
}

export const FullscreenMemeOverlay: React.FC<FullscreenMemeOverlayProps> = ({
  meme,
  muted,
  volume,
  playbackMode,
  absenceRemainingSec,
  copy,
  onToggleMute,
  onNextMeme,
  onStop,
  onPlaybackFinished,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const finishedRef = useRef(onPlaybackFinished);
  finishedRef.current = onPlaybackFinished;

  // Sync HTML5 video volume/mute
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.muted = muted;
      videoRef.current.volume = Math.max(0, Math.min(1, volume / 100));
    }
  }, [muted, volume, meme]);

  // Animated canvas + WebAudio synthesizer for built-in memes
  useEffect(() => {
    if (!meme || meme.kind !== 'builtin') return;

    let rafId = 0;
    let audioCtx: AudioContext | null = null;
    let soundTimer = 0;
    let finishTimer = 0;
    const startedAt = performance.now();

    if (!muted) {
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) {
          audioCtx = new AudioCtx();
          const playTone = (freq: number, duration: number, type: OscillatorType = 'square') => {
            if (!audioCtx) return;
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = type;
            osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
            gain.gain.setValueAtTime((volume / 100) * 0.12, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + duration);
          };

          const beat = () => {
            if (meme.builtinVariant === 'siren') {
              playTone(880, 0.22, 'sawtooth');
              window.setTimeout(() => playTone(620, 0.22, 'sawtooth'), 240);
            } else if (meme.builtinVariant === 'jackpot_crown') {
              [523, 659, 784, 1046].forEach((f, idx) =>
                window.setTimeout(() => playTone(f, 0.16, 'triangle'), idx * 110)
              );
            } else {
              playTone(320, 0.12, 'square');
              window.setTimeout(() => playTone(190, 0.18, 'sawtooth'), 130);
            }
          };
          beat();
          soundTimer = window.setInterval(beat, 1100);
        }
      } catch {
        // Ignore audio context autoplay restrictions cleanly
      }
    }

    if (playbackMode === 'play_once') {
      finishTimer = window.setTimeout(() => {
        finishedRef.current();
      }, 4500);
    }

    const render = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const t = (performance.now() - startedAt) / 1000;
      const w = canvas.width;
      const h = canvas.height;

      // Dynamic meme backdrop
      if (meme.builtinVariant === 'siren') {
        ctx.fillStyle = Math.floor(t * 5) % 2 === 0 ? '#7f1d1d' : '#1e3a8a';
      } else if (meme.builtinVariant === 'jackpot_crown') {
        ctx.fillStyle = '#422006';
      } else if (meme.builtinVariant === 'bonk') {
        ctx.fillStyle = '#312e81';
      } else if (meme.builtinVariant === 'focus') {
        ctx.fillStyle = '#064e3b';
      } else {
        ctx.fillStyle = '#18181b';
      }
      ctx.fillRect(0, 0, w, h);

      // Kinetic diagonal stripes
      ctx.save();
      ctx.globalAlpha = 0.15;
      ctx.fillStyle = '#ffffff';
      const offset = (t * 90) % 80;
      for (let x = -h; x < w + h; x += 80) {
        ctx.beginPath();
        ctx.moveTo(x + offset, 0);
        ctx.lineTo(x + 30 + offset, 0);
        ctx.lineTo(x - h + 30 + offset, h);
        ctx.lineTo(x - h + offset, h);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();

      // Bouncing phone character
      const bounceY = Math.abs(Math.sin(t * 6)) * 28;
      const wobble = Math.sin(t * 8) * 0.08;
      ctx.save();
      ctx.translate(w / 2, h / 2 - 35 - bounceY);
      ctx.rotate(wobble);

      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = meme.isJackpot ? '#facc15' : '#f8fafc';
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.roundRect(-56, -92, 112, 184, 16);
      ctx.fill();
      ctx.stroke();

      // Googly eyes + shocked mouth on phone screen
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(-20, -25, 16, 0, Math.PI * 2);
      ctx.arc(20, -25, 16, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#020617';
      const pupilShift = Math.sin(t * 7) * 5;
      ctx.beginPath();
      ctx.arc(-20 + pupilShift, -25, 7, 0, Math.PI * 2);
      ctx.arc(20 + pupilShift, -25, 7, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.ellipse(0, 26, 18, 22 + Math.sin(t * 10) * 5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Bold meme caption
      const scale = 1 + Math.sin(t * 8) * 0.03;
      ctx.save();
      ctx.translate(w / 2, h - 105);
      ctx.scale(scale, scale);
      ctx.textAlign = 'center';
      ctx.font = '700 44px "Outfit", "IBM Plex Sans Arabic", sans-serif';
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 8;
      ctx.strokeText(meme.headline, 0, 0);
      ctx.fillStyle = meme.isJackpot ? '#fde047' : '#ffffff';
      ctx.fillText(meme.headline, 0, 0);

      ctx.font = '600 22px "IBM Plex Sans Arabic", sans-serif';
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(meme.subtitle, 0, 42);
      ctx.restore();

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);

    return () => {
      window.cancelAnimationFrame(rafId);
      if (soundTimer) window.clearInterval(soundTimer);
      if (finishTimer) window.clearTimeout(finishTimer);
      if (audioCtx) {
        audioCtx.close().catch(() => undefined);
      }
    };
  }, [meme, muted, volume, playbackMode]);

  // Handle uploaded GIF finish in play_once mode
  useEffect(() => {
    if (!meme || meme.kind !== 'uploaded' || playbackMode !== 'play_once') return;
    if (meme.name.toLowerCase().endsWith('.gif')) {
      const id = window.setTimeout(() => finishedRef.current(), 4000);
      return () => window.clearTimeout(id);
    }
    return undefined;
  }, [meme, playbackMode]);

  if (!meme) return null;

  const isGif = meme.name.toLowerCase().endsWith('.gif');

  return (
    <div
      data-testid="fullscreen-meme-overlay"
      role="dialog"
      aria-modal="true"
      aria-label={meme.name}
      className="fixed inset-0 z-50 bg-black flex flex-col items-center justify-center"
    >
      {/* Top control bar */}
      <div className="absolute top-0 inset-x-0 z-10 flex items-center justify-between gap-4 px-6 py-4 bg-gradient-to-b from-black/80 to-transparent">
        <div className="flex items-center gap-3 text-sm text-slate-200">
          {meme.isJackpot && (
            <span className="font-semibold text-amber-300">{copy.overlay.jackpotBanner}</span>
          )}
          <span className="font-mono text-xs text-slate-300">{meme.name}</span>
          {absenceRemainingSec > 0 && (
            <span className="font-mono text-xs text-amber-300 tabular-nums">
              · {copy.overlay.stoppingIn} {absenceRemainingSec.toFixed(1)}s
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleMute}
            className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-900/90 hover:bg-slate-800 text-slate-100 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
          >
            {muted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
            <span>{muted ? copy.overlay.unmuteBtn : copy.overlay.muteBtn}</span>
          </button>
          <button
            type="button"
            onClick={onNextMeme}
            className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-900/90 hover:bg-slate-800 text-slate-100 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
          >
            <SkipForward className="w-4 h-4" />
            <span>{copy.overlay.nextBtn}</span>
          </button>
          <button
            type="button"
            onClick={onStop}
            className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-rose-600 hover:bg-rose-500 text-white transition-colors whitespace-nowrap shrink-0"
          >
            <X className="w-4 h-4" />
            <span>{copy.overlay.stopBtn}</span>
          </button>
        </div>
      </div>

      {/* Media viewport */}
      {meme.kind === 'builtin' ? (
        <canvas
          ref={canvasRef}
          width={1280}
          height={720}
          className="w-full h-full object-contain"
        />
      ) : isGif ? (
        <img
          src={meme.objectUrl}
          alt={meme.name}
          className="w-full h-full object-contain"
        />
      ) : (
        <video
          ref={videoRef}
          src={meme.objectUrl}
          autoPlay
          playsInline
          loop={playbackMode === 'until_gone'}
          muted={muted}
          onEnded={() => {
            if (playbackMode === 'play_once') {
              onPlaybackFinished();
            }
          }}
          className="w-full h-full object-contain"
        />
      )}
    </div>
  );
};
