import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MemeShuffleSelector,
  PhoneGuardStateMachine,
  boxesIntersect,
  evaluatePickupHeuristic,
} from './stateMachine';
import type { MemeItem } from './types';

function makeClock(start = 100) {
  let now = start;
  return {
    now: () => now,
    advance: (sec: number) => {
      now += sec;
    },
  };
}

test('FSM follows IDLE -> DETECTING -> PLAYING -> COOLDOWN -> IDLE', () => {
  const clock = makeClock();
  const fsm = new PhoneGuardStateMachine({
    confirmFrames: 3,
    absenceTimeoutSec: 2,
    cooldownSec: 5,
    playbackMode: 'until_gone',
    timeFn: clock.now,
  });

  assert.equal(fsm.state, 'IDLE');
  assert.equal(fsm.update(true).state, 'DETECTING');
  assert.equal(fsm.update(true).state, 'DETECTING');

  const trigger = fsm.update(true);
  assert.equal(trigger.state, 'PLAYING');
  assert.equal(trigger.action, 'START_PLAYBACK');

  // Absent 1.5s (< 2s) stays PLAYING
  fsm.update(false);
  clock.advance(1.5);
  assert.equal(fsm.update(false).state, 'PLAYING');

  // Absent past 2s stops playback and enters COOLDOWN
  clock.advance(0.6);
  const stop = fsm.update(false);
  assert.equal(stop.state, 'COOLDOWN');
  assert.equal(stop.action, 'STOP_PLAYBACK');

  // Cooldown ignores pickup until timeout
  clock.advance(3);
  assert.equal(fsm.update(true).state, 'COOLDOWN');

  clock.advance(2.1);
  assert.equal(fsm.update(false).state, 'IDLE');
});

test('Anti-flicker resets confirmation count on single missed frame', () => {
  const clock = makeClock();
  const fsm = new PhoneGuardStateMachine({
    confirmFrames: 8,
    absenceTimeoutSec: 3,
    cooldownSec: 10,
    playbackMode: 'until_gone',
    timeFn: clock.now,
  });

  for (let i = 0; i < 7; i += 1) {
    const r = fsm.update(true);
    assert.equal(r.state, 'DETECTING');
    assert.equal(r.action, 'NONE');
  }

  const miss = fsm.update(false);
  assert.equal(miss.state, 'IDLE');
  assert.equal(miss.confirmHits, 0);

  for (let i = 1; i <= 7; i += 1) {
    assert.equal(fsm.update(true).state, 'DETECTING');
  }
  const confirmed = fsm.update(true);
  assert.equal(confirmed.state, 'PLAYING');
  assert.equal(confirmed.action, 'START_PLAYBACK');
});

test('Re-appearing phone resets absence timeout during playback', () => {
  const clock = makeClock();
  const fsm = new PhoneGuardStateMachine({
    confirmFrames: 1,
    absenceTimeoutSec: 3,
    cooldownSec: 5,
    playbackMode: 'until_gone',
    timeFn: clock.now,
  });

  assert.equal(fsm.update(true).state, 'PLAYING');
  fsm.update(false);
  clock.advance(2.5);
  assert.equal(fsm.update(false).state, 'PLAYING');

  // Re-appears for 1 frame -> resets absence timer
  const reseen = fsm.update(true);
  assert.equal(reseen.absenceRemainingSec, 0);

  fsm.update(false);
  clock.advance(2.5);
  assert.equal(fsm.update(false).state, 'PLAYING');
});

test('play_once stops when playbackFinished is signaled', () => {
  const clock = makeClock();
  const fsm = new PhoneGuardStateMachine({
    confirmFrames: 1,
    absenceTimeoutSec: 3,
    cooldownSec: 4,
    playbackMode: 'play_once',
    timeFn: clock.now,
  });

  assert.equal(fsm.update(true).action, 'START_PLAYBACK');
  const finished = fsm.update(true, true);
  assert.equal(finished.state, 'COOLDOWN');
  assert.equal(finished.action, 'STOP_PLAYBACK');
});

test('MemeShuffleSelector cycles all items without consecutive repeats', () => {
  const memes: MemeItem[] = [
    { id: '1', name: 'ميم_عربي.mp4', kind: 'builtin', isJackpot: false, headline: 'A', subtitle: 'A' },
    { id: '2', name: 'bonk.mp4', kind: 'builtin', isJackpot: false, headline: 'B', subtitle: 'B' },
    { id: '3', name: 'siren.webm', kind: 'builtin', isJackpot: false, headline: 'C', subtitle: 'C' },
  ];
  const selector = new MemeShuffleSelector(() => 0.5);

  const cycle1 = [
    selector.next(memes, 0)?.id,
    selector.next(memes, 0)?.id,
    selector.next(memes, 0)?.id,
  ];
  assert.equal(new Set(cycle1).size, 3);

  const firstOfCycle2 = selector.next(memes, 0)?.id;
  assert.notEqual(firstOfCycle2, cycle1[2]);
});

test('boxesIntersect and pickup heuristic behave accurately', () => {
  assert.equal(
    boxesIntersect({ x1: 0, y1: 0, x2: 50, y2: 50 }, { x1: 40, y1: 40, x2: 80, y2: 80 }),
    true
  );
  assert.equal(
    boxesIntersect({ x1: 0, y1: 0, x2: 20, y2: 20 }, { x1: 30, y1: 30, x2: 50, y2: 50 }),
    false
  );
  assert.equal(
    evaluatePickupHeuristic({
      strategy: 'proximity',
      anyProximity: false,
      phoneDetected: true,
      sustainedOk: true,
    }).pickedUp,
    false
  );
  assert.equal(
    evaluatePickupHeuristic({
      strategy: 'hybrid',
      anyProximity: false,
      phoneDetected: true,
      sustainedOk: true,
    }).pickedUp,
    true
  );
  assert.equal(
    evaluatePickupHeuristic({
      strategy: 'hybrid',
      anyProximity: false,
      phoneDetected: true,
      sustainedOk: true,
      stationaryOnDesk: true,
      deskRejection: true,
    }).pickedUp,
    false
  );
});

test('Skipped frames (isFresh=false) do not inflate confirmHits', () => {
  const clock = makeClock();
  const fsm = new PhoneGuardStateMachine({
    confirmFrames: 3,
    absenceTimeoutSec: 3,
    cooldownSec: 5,
    playbackMode: 'until_gone',
    timeFn: clock.now,
  });

  // 1st fresh inference -> 1/3
  assert.equal(fsm.update(true, false, true).confirmHits, 1);
  // 2 skipped frames -> still 1/3
  assert.equal(fsm.update(true, false, false).confirmHits, 1);
  assert.equal(fsm.update(true, false, false).confirmHits, 1);
  assert.equal(fsm.state, 'DETECTING');

  // 2nd fresh inference -> 2/3
  assert.equal(fsm.update(true, false, true).confirmHits, 2);
  // Skipped frame with stale false must NOT reset DETECTING
  assert.equal(fsm.update(false, false, false).state, 'DETECTING');
  assert.equal(fsm.update(false, false, false).confirmHits, 2);

  // 3rd fresh inference -> PLAYING
  const triggered = fsm.update(true, false, true);
  assert.equal(triggered.state, 'PLAYING');
  assert.equal(triggered.action, 'START_PLAYBACK');
});
