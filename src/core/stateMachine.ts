import type {
  BoundingBox,
  DetectionStrategy,
  GuardState,
  MemeItem,
  PlaybackMode,
  StepResult,
  TransitionAction,
} from './types';

export interface StateMachineOptions {
  confirmFrames: number;
  absenceTimeoutSec: number;
  cooldownSec: number;
  playbackMode: PlaybackMode;
  timeFn?: () => number;
}

export class PhoneGuardStateMachine {
  private confirmFrames: number;
  private absenceTimeoutSec: number;
  private cooldownSec: number;
  private playbackMode: PlaybackMode;
  private readonly timeFn: () => number;

  private _state: GuardState = 'IDLE';
  private _paused = false;
  private consecutiveHits = 0;
  private absenceStartedAt: number | null = null;
  private cooldownStartedAt: number | null = null;

  constructor(options: StateMachineOptions) {
    this.confirmFrames = Math.max(1, options.confirmFrames);
    this.absenceTimeoutSec = Math.max(0, options.absenceTimeoutSec);
    this.cooldownSec = Math.max(0, options.cooldownSec);
    this.playbackMode = options.playbackMode;
    this.timeFn = options.timeFn ?? (() => performance.now() / 1000);
  }

  get state(): GuardState {
    return this._state;
  }

  get paused(): boolean {
    return this._paused;
  }

  updateConfig(options: Partial<Omit<StateMachineOptions, 'timeFn'>>): void {
    if (options.confirmFrames !== undefined) {
      this.confirmFrames = Math.max(1, options.confirmFrames);
    }
    if (options.absenceTimeoutSec !== undefined) {
      this.absenceTimeoutSec = Math.max(0, options.absenceTimeoutSec);
    }
    if (options.cooldownSec !== undefined) {
      this.cooldownSec = Math.max(0, options.cooldownSec);
    }
    if (options.playbackMode !== undefined) {
      this.playbackMode = options.playbackMode;
    }
  }

  togglePause(): boolean {
    this._paused = !this._paused;
    this.consecutiveHits = 0;
    this.absenceStartedAt = null;
    return this._paused;
  }

  reset(): void {
    this._state = 'IDLE';
    this.consecutiveHits = 0;
    this.absenceStartedAt = null;
    this.cooldownStartedAt = null;
  }

  forceCooldown(): TransitionAction {
    if (this._state === 'PLAYING') {
      this.enterCooldown(this.timeFn());
      return 'STOP_PLAYBACK';
    }
    if (this._state === 'DETECTING') {
      this._state = 'IDLE';
      this.consecutiveHits = 0;
    }
    return 'NONE';
  }

  private enterCooldown(now: number): void {
    this.consecutiveHits = 0;
    this.absenceStartedAt = null;
    if (this.cooldownSec <= 0) {
      this._state = 'IDLE';
      this.cooldownStartedAt = null;
    } else {
      this._state = 'COOLDOWN';
      this.cooldownStartedAt = now;
    }
  }

  update(phonePickedUp: boolean, playbackFinished = false, isFresh = true): StepResult {
    const now = this.timeFn();
    let action: TransitionAction = 'NONE';

    if (this._paused) {
      if (this._state === 'PLAYING') {
        this.enterCooldown(now);
        action = 'STOP_PLAYBACK';
      } else if (this._state === 'DETECTING') {
        this._state = 'IDLE';
        this.consecutiveHits = 0;
      }
      return this.buildResult(now, action);
    }

    if (this._state === 'IDLE') {
      if (isFresh && phonePickedUp) {
        this.consecutiveHits = 1;
        if (this.consecutiveHits >= this.confirmFrames) {
          this._state = 'PLAYING';
          this.absenceStartedAt = null;
          action = 'START_PLAYBACK';
        } else {
          this._state = 'DETECTING';
        }
      }
    } else if (this._state === 'DETECTING') {
      if (isFresh) {
        if (phonePickedUp) {
          this.consecutiveHits += 1;
          if (this.consecutiveHits >= this.confirmFrames) {
            this._state = 'PLAYING';
            this.absenceStartedAt = null;
            action = 'START_PLAYBACK';
          }
        } else {
          this.consecutiveHits = 0;
          this._state = 'IDLE';
        }
      }
    } else if (this._state === 'PLAYING') {
      if (this.playbackMode === 'play_once' && playbackFinished) {
        this.enterCooldown(now);
        action = 'STOP_PLAYBACK';
      } else if (isFresh && phonePickedUp) {
        this.absenceStartedAt = null;
      } else if (isFresh && !phonePickedUp) {
        if (this.absenceStartedAt === null) {
          this.absenceStartedAt = now;
        }
        if (now - this.absenceStartedAt >= this.absenceTimeoutSec) {
          this.enterCooldown(now);
          action = 'STOP_PLAYBACK';
        }
      } else if (
        this.absenceStartedAt !== null &&
        now - this.absenceStartedAt >= this.absenceTimeoutSec
      ) {
        this.enterCooldown(now);
        action = 'STOP_PLAYBACK';
      }
    } else if (this._state === 'COOLDOWN') {
      if (this.cooldownStartedAt !== null && now - this.cooldownStartedAt >= this.cooldownSec) {
        this._state = 'IDLE';
        this.cooldownStartedAt = null;
        this.consecutiveHits = 0;
      }
    }

    return this.buildResult(now, action);
  }

  private buildResult(now: number, action: TransitionAction): StepResult {
    const absenceRemainingSec =
      this._state === 'PLAYING' && this.absenceStartedAt !== null
        ? Math.max(0, this.absenceTimeoutSec - (now - this.absenceStartedAt))
        : 0;

    const cooldownRemainingSec =
      this._state === 'COOLDOWN' && this.cooldownStartedAt !== null
        ? Math.max(0, this.cooldownSec - (now - this.cooldownStartedAt))
        : 0;

    return {
      state: this._state,
      action,
      paused: this._paused,
      confirmHits: this.consecutiveHits,
      confirmTotal: this.confirmFrames,
      absenceRemainingSec,
      cooldownRemainingSec,
    };
  }
}

export class MemeShuffleSelector {
  private bag: MemeItem[] = [];
  private lastPlayedId: string | null = null;
  private readonly rng: () => number;

  constructor(rng: () => number = Math.random) {
    this.rng = rng;
  }

  reset(): void {
    this.bag = [];
  }

  next(memes: MemeItem[], jackpotChance: number): MemeItem | null {
    if (memes.length === 0) return null;

    const regular = memes.filter((m) => !m.isJackpot);
    const jackpots = memes.filter((m) => m.isJackpot);

    if (jackpots.length > 0 && this.rng() < jackpotChance) {
      const candidates = jackpots.filter((m) => m.id !== this.lastPlayedId);
      const pool = candidates.length > 0 ? candidates : jackpots;
      const picked = pool[Math.floor(this.rng() * pool.length)];
      this.lastPlayedId = picked.id;
      return picked;
    }

    const activePool = regular.length > 0 ? regular : jackpots;
    const validIds = new Set(activePool.map((m) => m.id));
    this.bag = this.bag.filter((m) => validIds.has(m.id));

    if (this.bag.length === 0) {
      this.bag = [...activePool];
      for (let i = this.bag.length - 1; i > 0; i -= 1) {
        const j = Math.floor(this.rng() * (i + 1));
        [this.bag[i], this.bag[j]] = [this.bag[j], this.bag[i]];
      }
      if (this.bag.length > 1 && this.bag[this.bag.length - 1].id === this.lastPlayedId) {
        const swapIdx = Math.floor(this.rng() * (this.bag.length - 1));
        const lastIdx = this.bag.length - 1;
        [this.bag[lastIdx], this.bag[swapIdx]] = [this.bag[swapIdx], this.bag[lastIdx]];
      }
    }

    const picked = this.bag.pop() ?? null;
    if (picked) {
      this.lastPlayedId = picked.id;
    }
    return picked;
  }
}

export function boxesIntersect(a: BoundingBox, b: BoundingBox): boolean {
  return !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);
}

export function expandBox(box: BoundingBox, margin: number, maxW: number, maxH: number): BoundingBox {
  return {
    x1: Math.max(0, box.x1 - margin),
    y1: Math.max(0, box.y1 - margin),
    x2: Math.min(maxW, box.x2 + margin),
    y2: Math.min(maxH, box.y2 + margin),
  };
}

export function evaluatePickupHeuristic(params: {
  strategy: DetectionStrategy;
  anyProximity: boolean;
  phoneDetected: boolean;
  sustainedOk: boolean;
  stationaryOnDesk?: boolean;
  deskRejection?: boolean;
}): { pickedUp: boolean; reason: string } {
  const {
    strategy,
    anyProximity,
    phoneDetected,
    sustainedOk,
    stationaryOnDesk = false,
    deskRejection = true,
  } = params;

  if (deskRejection && stationaryOnDesk && !anyProximity) {
    return {
      pickedUp: false,
      reason: 'stationary on desk (rejected)',
    };
  }

  if (strategy === 'proximity') {
    return {
      pickedUp: anyProximity,
      reason: anyProximity ? 'hand/face proximity' : phoneDetected ? 'no hand/face proximity' : 'no phone',
    };
  }
  if (strategy === 'sustained') {
    return {
      pickedUp: sustainedOk,
      reason: sustainedOk ? 'sustained high conf' : phoneDetected ? 'warming up' : 'no phone',
    };
  }
  const pickedUp = anyProximity || sustainedOk;
  if (anyProximity) return { pickedUp, reason: 'hand/face proximity' };
  if (sustainedOk) return { pickedUp, reason: 'sustained high conf' };
  if (phoneDetected) return { pickedUp, reason: 'phone on desk/unheld' };
  return { pickedUp, reason: 'no phone' };
}
