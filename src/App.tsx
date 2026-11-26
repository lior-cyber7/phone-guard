import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  Eye,
  EyeOff,
  Globe,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { CameraPreview } from './components/CameraPreview';
import { FullscreenMemeOverlay } from './components/FullscreenMemeOverlay';
import { MemeDeckPanel } from './components/MemeDeckPanel';
import { PythonExportPanel } from './components/PythonExportPanel';
import { WindowsSetupPanel } from './components/WindowsSetupPanel';
import { COPY } from './core/i18n';
import { downloadPythonProjectZip } from './core/pythonProject';
import { MemeShuffleSelector, PhoneGuardStateMachine } from './core/stateMachine';
import type {
  ActiveTab,
  AppSettings,
  CameraMode,
  DetectionFrameResult,
  GuardState,
  Lang,
  MemeItem,
  StepResult,
} from './core/types';

const DEFAULT_SETTINGS: AppSettings = {
  cameraSource: '0',
  modelPath: 'yolov8n.pt',
  device: 'auto',
  strategy: 'hybrid',
  confidenceThreshold: 0.45,
  highConfidenceThreshold: 0.72,
  sustainedFrames: 6,
  confirmFrames: 8,
  absenceTimeoutSec: 3.0,
  cooldownSec: 10.0,
  playbackMode: 'until_gone',
  monitorIndex: 0,
  volume: 85,
  jackpotChance: 0.08,
  useRoi: false,
  roi: [0.15, 0.1, 0.85, 0.9],
  processEveryNFrames: 1,
  deskRejection: true,
};

function createBuiltinMemes(lang: Lang): MemeItem[] {
  if (lang === 'ar') {
    return [
      {
        id: 'builtin-busted',
        name: 'ميم_تم_القبض_عليك.mp4',
        kind: 'builtin',
        isJackpot: false,
        builtinVariant: 'busted',
        headline: 'انكشفت! اترك الجوال',
        subtitle: 'الكاميرا رصدتك ترفع الهاتف — عُد للعمل فوراً',
      },
      {
        id: 'builtin-bonk',
        name: 'بونك_التركيز.webm',
        kind: 'builtin',
        isJackpot: false,
        builtinVariant: 'bonk',
        headline: 'BONK! لا للمماطلة',
        subtitle: 'ضغطة خفيفة لإعادتك إلى التركيز',
      },
      {
        id: 'builtin-siren',
        name: 'انذار_الموبايل.mp4',
        kind: 'builtin',
        isJackpot: false,
        builtinVariant: 'siren',
        headline: 'حالة طوارئ: جوال باليد',
        subtitle: 'سيختفي الإنذار بعد وضع الهاتف على المكتب',
      },
      {
        id: 'builtin-focus',
        name: 'تحذير_الانتاجية.gif',
        kind: 'builtin',
        isJackpot: false,
        builtinVariant: 'focus',
        headline: 'ارجع للشغل الآن',
        subtitle: 'الإشعارات ستنتظر، لكن الميم لن ينتظر',
      },
      {
        id: 'builtin-jackpot',
        name: 'جائزة_الجاكبوت_النادرة.mp4',
        kind: 'builtin',
        isJackpot: true,
        builtinVariant: 'jackpot_crown',
        headline: 'JACKPOT! ميم نادر',
        subtitle: 'احتمال 8% — لقد فزت بأقوى تنبيه مضحك',
      },
    ];
  }

  return [
    {
      id: 'builtin-busted',
      name: 'busted_put_phone_down.mp4',
      kind: 'builtin',
      isJackpot: false,
      builtinVariant: 'busted',
      headline: 'BUSTED! DROP THE PHONE',
      subtitle: 'PhoneGuard caught you scrolling — back to work!',
    },
    {
      id: 'builtin-bonk',
      name: 'focus_bonk.webm',
      kind: 'builtin',
      isJackpot: false,
      builtinVariant: 'bonk',
      headline: 'BONK! NO DISTRACTIONS',
      subtitle: 'Friendly reminder to stay locked in',
    },
    {
      id: 'builtin-siren',
      name: 'phone_alarm_siren.mp4',
      kind: 'builtin',
      isJackpot: false,
      builtinVariant: 'siren',
      headline: 'RED ALERT: PHONE DETECTED',
      subtitle: 'Put the phone down to silence the meme',
    },
    {
      id: 'builtin-focus',
      name: 'ميم_ارجع_للشغل.gif',
      kind: 'builtin',
      isJackpot: false,
      builtinVariant: 'focus',
      headline: 'EYES BACK ON SCREEN',
      subtitle: 'Unicode & Arabic meme filenames work out of the box',
    },
    {
      id: 'builtin-jackpot',
      name: 'rare_jackpot_crown.mp4',
      kind: 'builtin',
      isJackpot: true,
      builtinVariant: 'jackpot_crown',
      headline: 'RARE JACKPOT TRIGGERED!',
      subtitle: 'Ultra-rare bonus meme activated',
    },
  ];
}

export default function App() {
  const [lang, setLang] = useState<Lang>('ar');
  const [activeTab, setActiveTab] = useState<ActiveTab>('preview');
  const [cameraMode, setCameraMode] = useState<CameraMode>('simulator');
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);

  const [memes, setMemes] = useState<MemeItem[]>(() => createBuiltinMemes('ar'));
  const [activeMeme, setActiveMeme] = useState<MemeItem | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [muted, setMuted] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [simResetSignal, setSimResetSignal] = useState(0);

  const [step, setStep] = useState<StepResult>({
    state: 'IDLE',
    action: 'NONE',
    paused: false,
    confirmHits: 0,
    confirmTotal: DEFAULT_SETTINGS.confirmFrames,
    absenceRemainingSec: 0,
    cooldownRemainingSec: 0,
  });

  const copy = COPY[lang];

  const fsmRef = useRef(
    new PhoneGuardStateMachine({
      confirmFrames: settings.confirmFrames,
      absenceTimeoutSec: settings.absenceTimeoutSec,
      cooldownSec: settings.cooldownSec,
      playbackMode: settings.playbackMode,
    })
  );
  const selectorRef = useRef(new MemeShuffleSelector());
  const playbackFinishedFlagRef = useRef(false);
  const memesRef = useRef(memes);
  memesRef.current = memes;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  // Sync FSM config whenever sliders change
  useEffect(() => {
    fsmRef.current.updateConfig({
      confirmFrames: settings.confirmFrames,
      absenceTimeoutSec: settings.absenceTimeoutSec,
      cooldownSec: settings.cooldownSec,
      playbackMode: settings.playbackMode,
    });
  }, [
    settings.confirmFrames,
    settings.absenceTimeoutSec,
    settings.cooldownSec,
    settings.playbackMode,
  ]);

  // Update built-in meme copy when switching language while keeping user uploads
  useEffect(() => {
    const localizedBuiltins = createBuiltinMemes(lang);
    setMemes((prev) => {
      const uploaded = prev.filter((m) => m.kind === 'uploaded');
      const existingBuiltins = prev.filter((m) => m.kind === 'builtin');
      if (existingBuiltins.length === 0 && uploaded.length > 0) return prev;
      const keptIds = new Set(existingBuiltins.map((m) => m.id));
      const updatedBuiltins =
        existingBuiltins.length > 0
          ? localizedBuiltins.filter((b) => keptIds.has(b.id))
          : localizedBuiltins;
      return [...updatedBuiltins, ...uploaded];
    });
  }, [lang]);

  const triggerNextMeme = useCallback(() => {
    const next = selectorRef.current.next(memesRef.current, settingsRef.current.jackpotChance);
    setActiveMeme(next);
  }, []);

  const handleDetectionFrame = useCallback(
    (result: DetectionFrameResult) => {
      const finished = playbackFinishedFlagRef.current;
      playbackFinishedFlagRef.current = false;

      const nextStep = fsmRef.current.update(result.phonePickedUp, finished, result.isFresh);
      setStep(nextStep);

      if (nextStep.action === 'START_PLAYBACK') {
        triggerNextMeme();
      } else if (nextStep.action === 'STOP_PLAYBACK') {
        setActiveMeme(null);
      }
    },
    [triggerNextMeme]
  );

  // Cooldown ticker even if webcam is off
  useEffect(() => {
    if (cameraMode === 'webcam' && step.state === 'COOLDOWN') {
      const id = window.setInterval(() => {
        const nextStep = fsmRef.current.update(false, false);
        setStep(nextStep);
      }, 200);
      return () => window.clearInterval(id);
    }
    return undefined;
  }, [cameraMode, step.state]);

  const handleTogglePause = useCallback(() => {
    const paused = fsmRef.current.togglePause();
    const nextStep = fsmRef.current.update(false, false);
    setStep(nextStep);
    if (paused) {
      setActiveMeme(null);
    }
  }, []);

  const handleResetFsm = useCallback(() => {
    fsmRef.current.reset();
    playbackFinishedFlagRef.current = false;
    setActiveMeme(null);
    setSimResetSignal((n) => n + 1);
    setStep(fsmRef.current.update(false, false));
  }, []);

  const handleStopOverlay = useCallback(() => {
    setActiveMeme(null);
    fsmRef.current.forceCooldown();
    setSimResetSignal((n) => n + 1);
    setStep(fsmRef.current.update(false, false));
  }, []);

  const handleInstantTrigger = useCallback(() => {
    triggerNextMeme();
  }, [triggerNextMeme]);

  // Global hotkeys matching Python version (P, M, N, D, Escape)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) {
        return;
      }
      const key = e.key.toLowerCase();
      if (key === 'p') {
        handleTogglePause();
      } else if (key === 'm') {
        setMuted((prev) => !prev);
      } else if (key === 'n') {
        if (activeMeme || step.state === 'PLAYING') {
          triggerNextMeme();
        }
      } else if (key === 'd') {
        setShowOverlay((prev) => !prev);
      } else if (e.key === 'Escape' && activeMeme) {
        handleStopOverlay();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeMeme, step.state, handleTogglePause, triggerNextMeme, handleStopOverlay]);

  const handleUploadFiles = (files: FileList) => {
    const added: MemeItem[] = Array.from(files).map((file, idx) => ({
      id: `upload-${Date.now()}-${idx}`,
      name: file.name,
      kind: 'uploaded',
      isJackpot: false,
      objectUrl: URL.createObjectURL(file),
      mimeType: file.type,
      headline: file.name,
      subtitle: `${(file.size / (1024 * 1024)).toFixed(2)} MB`,
    }));
    setMemes((prev) => [...prev, ...added]);
  };

  const handleRemoveMeme = (id: string) => {
    setMemes((prev) => {
      const target = prev.find((m) => m.id === id);
      if (target?.objectUrl) {
        URL.revokeObjectURL(target.objectUrl);
      }
      return prev.filter((m) => m.id !== id);
    });
  };

  const handleDownloadZip = async () => {
    setDownloading(true);
    try {
      await downloadPythonProjectZip(settings);
    } finally {
      setDownloading(false);
    }
  };

  const stateColorMap: Record<GuardState | 'PAUSED', string> = {
    IDLE: 'text-slate-300 border-slate-700 bg-slate-900',
    DETECTING: 'text-amber-300 border-amber-500/50 bg-amber-500/10',
    PLAYING: 'text-rose-300 border-rose-500/50 bg-rose-500/10',
    COOLDOWN: 'text-sky-300 border-sky-500/50 bg-sky-500/10',
    PAUSED: 'text-slate-400 border-slate-700 bg-slate-900',
  };

  const displayStateKey: GuardState | 'PAUSED' = step.paused ? 'PAUSED' : step.state;

  const tabs: Array<{ id: ActiveTab; label: string }> = useMemo(
    () => [
      { id: 'preview', label: copy.nav.preview },
      { id: 'memes', label: copy.nav.memes },
      { id: 'code', label: copy.nav.code },
      { id: 'setup', label: copy.nav.setup },
    ],
    [copy]
  );

  return (
    <div dir={lang === 'ar' ? 'rtl' : 'ltr'} className="min-h-screen bg-slate-950 text-slate-100">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="border-b border-slate-800 bg-slate-950/95 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('preview');
            }}
            className="font-display text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0"
          >
            {copy.brand}
          </a>

          <nav aria-label="Primary Navigation" className="hidden md:flex items-center gap-6">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`text-sm font-medium transition-colors whitespace-nowrap shrink-0 pb-0.5 border-b-2 ${
                  activeTab === tab.id
                    ? 'text-emerald-400 border-emerald-400'
                    : 'text-slate-400 hover:text-slate-100 border-transparent'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              data-testid="download-zip-btn"
              onClick={handleDownloadZip}
              disabled={downloading}
              className="flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-4 h-4" />
              <span>{downloading ? copy.downloading : copy.downloadZip}</span>
            </button>
          </div>
        </div>

        {/* Mobile navigation strip */}
        <div className="md:hidden border-t border-slate-800 px-4 py-2 flex items-center gap-4 overflow-x-auto">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`text-xs font-medium whitespace-nowrap shrink-0 px-2 py-1 rounded ${
                activeTab === tab.id ? 'text-emerald-400 bg-slate-900' : 'text-slate-400'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8 space-y-8">
        {/* Hero & Language Toolbar */}
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div className="space-y-2 max-w-3xl">
            <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-100 text-balance">
              {copy.heroTitle}
            </h1>
            <p className="text-sm text-slate-400 leading-relaxed">{copy.heroSubtitle}</p>
          </div>

          <button
            type="button"
            onClick={() => setLang((prev) => (prev === 'ar' ? 'en' : 'ar'))}
            className="flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Globe className="w-3.5 h-3.5 text-slate-400" />
            <span>{copy.langToggle}</span>
          </button>
        </div>

        {activeTab === 'preview' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left/Main Column: Live Detection Canvas + Hotkey Bar */}
            <div className="lg:col-span-8 space-y-4">
              <CameraPreview
                mode={cameraMode}
                onModeChange={setCameraMode}
                settings={settings}
                step={step}
                showOverlay={showOverlay}
                muted={muted}
                activeMemeName={activeMeme?.name ?? null}
                copy={copy}
                resetSignal={simResetSignal}
                onDetectionFrame={handleDetectionFrame}
                onInstantTrigger={handleInstantTrigger}
              />

              {/* Hotkey Action Bar */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-3 flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleTogglePause}
                  className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
                >
                  {step.paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                  <span>{step.paused ? copy.hotkeys.resume : copy.hotkeys.pause}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setMuted((prev) => !prev)}
                  className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
                >
                  {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                  <span>{muted ? copy.hotkeys.unmute : copy.hotkeys.mute}</span>
                </button>
                <button
                  type="button"
                  onClick={triggerNextMeme}
                  className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>{copy.hotkeys.nextMeme}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setShowOverlay((prev) => !prev)}
                  className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
                >
                  {showOverlay ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                  <span>{showOverlay ? copy.hotkeys.overlayOn : copy.hotkeys.overlayOff}</span>
                </button>
                <button
                  type="button"
                  onClick={handleResetFsm}
                  className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-950 hover:bg-slate-800 text-slate-200 border border-slate-800 transition-colors whitespace-nowrap shrink-0"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>{copy.hotkeys.reset}</span>
                </button>
              </div>
            </div>

            {/* Right Column: Live FSM Telemetry + Synced Config Controls */}
            <aside className="lg:col-span-4 space-y-6">
              {/* FSM State Panel */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex items-center justify-between gap-3">
                  <h2 className="text-sm font-semibold text-slate-100">{copy.fsm.title}</h2>
                  <span
                    data-testid="state-badge"
                    className={`px-2.5 py-1 text-xs font-mono font-semibold rounded border ${stateColorMap[displayStateKey]}`}
                  >
                    {copy.fsm.states[displayStateKey]}
                  </span>
                </div>

                <div className="space-y-3 text-xs tabular-nums">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-slate-400">
                      <span>{copy.fsm.confirmProgress}</span>
                      <span className="font-mono text-slate-200">
                        {step.confirmHits} / {step.confirmTotal}
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-950 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-emerald-500 transition-all duration-100"
                        style={{
                          width: `${Math.min(100, (step.confirmHits / Math.max(1, step.confirmTotal)) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-slate-400">
                    <span>{copy.fsm.absenceTimer}</span>
                    <span className="font-mono text-slate-200">
                      {step.absenceRemainingSec.toFixed(1)}s
                    </span>
                  </div>

                  <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-slate-400">
                    <span>{copy.fsm.cooldownTimer}</span>
                    <span className="font-mono text-slate-200">
                      {step.cooldownRemainingSec.toFixed(1)}s
                    </span>
                  </div>
                </div>
              </div>

              {/* Synced Config Panel */}
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <h2 className="text-sm font-semibold text-slate-100">{copy.settings.title}</h2>

                <div className="space-y-3.5 text-xs">
                  <div className="space-y-1">
                    <label htmlFor="cfg-strategy" className="block text-slate-300 font-medium">
                      {copy.settings.strategy}
                    </label>
                    <select
                      id="cfg-strategy"
                      value={settings.strategy}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          strategy: e.target.value as AppSettings['strategy'],
                        }))
                      }
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                    >
                      <option value="hybrid">{copy.settings.strategyOptions.hybrid}</option>
                      <option value="proximity">{copy.settings.strategyOptions.proximity}</option>
                      <option value="sustained">{copy.settings.strategyOptions.sustained}</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label htmlFor="cfg-mode" className="block text-slate-300 font-medium">
                      {copy.settings.playbackMode}
                    </label>
                    <select
                      id="cfg-mode"
                      value={settings.playbackMode}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          playbackMode: e.target.value as AppSettings['playbackMode'],
                        }))
                      }
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-slate-100"
                    >
                      <option value="until_gone">{copy.settings.modeUntilGone}</option>
                      <option value="play_once">{copy.settings.modePlayOnce}</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-slate-300 tabular-nums">
                      <label htmlFor="cfg-confirm">{copy.settings.confirmFrames}</label>
                      <span className="font-mono">{settings.confirmFrames}</span>
                    </div>
                    <input
                      id="cfg-confirm"
                      type="range"
                      min={1}
                      max={20}
                      step={1}
                      value={settings.confirmFrames}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, confirmFrames: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-500"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-slate-300 tabular-nums">
                      <label htmlFor="cfg-absence">{copy.settings.absenceSec}</label>
                      <span className="font-mono">{settings.absenceTimeoutSec.toFixed(1)}s</span>
                    </div>
                    <input
                      id="cfg-absence"
                      type="range"
                      min={0.5}
                      max={10}
                      step={0.5}
                      value={settings.absenceTimeoutSec}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, absenceTimeoutSec: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-500"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-slate-300 tabular-nums">
                      <label htmlFor="cfg-cooldown">{copy.settings.cooldownSec}</label>
                      <span className="font-mono">{settings.cooldownSec.toFixed(0)}s</span>
                    </div>
                    <input
                      id="cfg-cooldown"
                      type="range"
                      min={0}
                      max={30}
                      step={1}
                      value={settings.cooldownSec}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, cooldownSec: Number(e.target.value) }))
                      }
                      className="w-full accent-emerald-500"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-slate-300 tabular-nums">
                      <label htmlFor="cfg-conf">{copy.settings.confidence}</label>
                      <span className="font-mono">{settings.confidenceThreshold.toFixed(2)}</span>
                    </div>
                    <input
                      id="cfg-conf"
                      type="range"
                      min={0.2}
                      max={0.9}
                      step={0.05}
                      value={settings.confidenceThreshold}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          confidenceThreshold: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-emerald-500"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-3 pt-1">
                    <div className="space-y-1">
                      <label htmlFor="cfg-monitor" className="block text-slate-300">
                        {copy.settings.monitorIndex}
                      </label>
                      <input
                        id="cfg-monitor"
                        type="number"
                        min={0}
                        max={5}
                        value={settings.monitorIndex}
                        onChange={(e) =>
                          setSettings((s) => ({
                            ...s,
                            monitorIndex: Math.max(0, Number(e.target.value) || 0),
                          }))
                        }
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>
                    <div className="space-y-1">
                      <label htmlFor="cfg-source" className="block text-slate-300">
                        {copy.settings.cameraSource}
                      </label>
                      <input
                        id="cfg-source"
                        type="text"
                        dir="ltr"
                        value={settings.cameraSource}
                        onChange={(e) =>
                          setSettings((s) => ({ ...s, cameraSource: e.target.value }))
                        }
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 font-mono text-slate-100"
                      />
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-slate-300 tabular-nums">
                      <label htmlFor="cfg-every-n">{copy.settings.processEveryN}</label>
                      <span className="font-mono">{settings.processEveryNFrames}</span>
                    </div>
                    <input
                      id="cfg-every-n"
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={settings.processEveryNFrames}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          processEveryNFrames: Number(e.target.value),
                        }))
                      }
                      className="w-full accent-emerald-500"
                    />
                  </div>

                  <div className="space-y-2 pt-2">
                    <label className="flex items-center gap-2 text-slate-200 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={settings.deskRejection}
                        onChange={(e) =>
                          setSettings((s) => ({ ...s, deskRejection: e.target.checked }))
                        }
                        className="rounded border-slate-700 accent-emerald-500"
                      />
                      <span>{copy.settings.deskRejection}</span>
                    </label>
                    <label className="flex items-center gap-2 text-slate-200 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={settings.useRoi}
                        onChange={(e) => setSettings((s) => ({ ...s, useRoi: e.target.checked }))}
                        className="rounded border-slate-700 accent-emerald-500"
                      />
                      <span>{copy.settings.useRoi}</span>
                    </label>
                  </div>
                </div>
              </div>
            </aside>
          </div>
        )}

        {activeTab === 'memes' && (
          <MemeDeckPanel
            memes={memes}
            copy={copy}
            onUploadFiles={handleUploadFiles}
            onTestPlay={(meme) => setActiveMeme(meme)}
            onToggleJackpot={(id) =>
              setMemes((prev) =>
                prev.map((m) => (m.id === id ? { ...m, isJackpot: !m.isJackpot } : m))
              )
            }
            onRemoveMeme={handleRemoveMeme}
            onRestoreDefaults={() => setMemes(createBuiltinMemes(lang))}
          />
        )}

        {activeTab === 'code' && <PythonExportPanel settings={settings} copy={copy} />}

        {activeTab === 'setup' && <WindowsSetupPanel copy={copy} />}
      </main>

      <FullscreenMemeOverlay
        meme={activeMeme}
        muted={muted}
        volume={settings.volume}
        playbackMode={settings.playbackMode}
        absenceRemainingSec={step.absenceRemainingSec}
        copy={copy}
        onToggleMute={() => setMuted((prev) => !prev)}
        onNextMeme={triggerNextMeme}
        onStop={handleStopOverlay}
        onPlaybackFinished={() => {
          playbackFinishedFlagRef.current = true;
          if (cameraMode === 'webcam') {
            const nextStep = fsmRef.current.update(false, true);
            setStep(nextStep);
            if (nextStep.action === 'STOP_PLAYBACK') {
              setActiveMeme(null);
            }
          }
        }}
      />
    </div>
  );
}
