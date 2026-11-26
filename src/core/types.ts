export type GuardState = 'IDLE' | 'DETECTING' | 'PLAYING' | 'COOLDOWN';

export type TransitionAction = 'NONE' | 'START_PLAYBACK' | 'STOP_PLAYBACK';

export type DetectionStrategy = 'proximity' | 'sustained' | 'hybrid';

export type PlaybackMode = 'until_gone' | 'play_once';

export type CameraMode = 'simulator' | 'webcam';

export type Lang = 'ar' | 'en';

export type ActiveTab = 'preview' | 'memes' | 'code' | 'setup';

export interface AppSettings {
  cameraSource: string;
  modelPath: string;
  device: 'auto' | 'cpu' | 'cuda';
  strategy: DetectionStrategy;
  confidenceThreshold: number;
  highConfidenceThreshold: number;
  sustainedFrames: number;
  confirmFrames: number;
  absenceTimeoutSec: number;
  cooldownSec: number;
  playbackMode: PlaybackMode;
  monitorIndex: number;
  volume: number;
  jackpotChance: number;
  useRoi: boolean;
  roi: [number, number, number, number];
  processEveryNFrames: number;
  deskRejection: boolean;
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DetectedPhone {
  bbox: BoundingBox;
  confidence: number;
  nearHandOrPerson: boolean;
}

export interface DetectionFrameResult {
  phoneDetected: boolean;
  phonePickedUp: boolean;
  maxConfidence: number;
  reason: string;
  isFresh: boolean;
  phones: DetectedPhone[];
  persons: BoundingBox[];
  handPoints: Array<{ x: number; y: number }>;
}

export interface StepResult {
  state: GuardState;
  action: TransitionAction;
  paused: boolean;
  confirmHits: number;
  confirmTotal: number;
  absenceRemainingSec: number;
  cooldownRemainingSec: number;
}

export interface MemeItem {
  id: string;
  name: string;
  kind: 'builtin' | 'uploaded';
  isJackpot: boolean;
  builtinVariant?: 'busted' | 'bonk' | 'siren' | 'focus' | 'jackpot_crown';
  objectUrl?: string;
  mimeType?: string;
  headline: string;
  subtitle: string;
}
