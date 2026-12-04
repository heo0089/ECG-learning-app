import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Alert, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import AsyncStorage from "@react-native-async-storage/async-storage";
import Svg, { Circle, Line, Path, Polygon, Rect, Text as SvgText } from "react-native-svg";

// 신호처리, 분석, 퀴즈, 저장, 실시간 수신

class Biquad {
  constructor(type, f0, fs, Q = Math.SQRT1_2) {
    const w = 2 * Math.PI * f0 / fs, c = Math.cos(w), a = Math.sin(w) / (2 * Q);
    let b0, b1, b2;
    if (type === "lowpass") { b0 = (1 - c) / 2; b1 = 1 - c; b2 = (1 - c) / 2; }
    else if (type === "highpass") { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = (1 + c) / 2; }
    else { b0 = 1; b1 = -2 * c; b2 = 1; }                       // notch
    const a0 = 1 + a;
    this.b = [b0 / a0, b1 / a0, b2 / a0];
    this.a = [-2 * c / a0, (1 - a) / a0];
    this.x1 = this.x2 = this.y1 = this.y2 = 0;
  }
  step(x) {
    const y = this.b[0] * x + this.b[1] * this.x1 + this.b[2] * this.x2
            - this.a[0] * this.y1 - this.a[1] * this.y2;
    this.x2 = this.x1; this.x1 = x; this.y2 = this.y1; this.y1 = y;
    return y;
  }
}

class EcgProcessor {
  constructor(fs = 250) {
    this.fs = fs;
    this.filters = [
      new Biquad("highpass", 0.5, fs),
      new Biquad("lowpass", 40, fs),
      new Biquad("notch", 60, fs, 30),
    ];
    this.n = 0;
    this.prev = 0;
    this.win = new Float32Array(Math.round(0.15 * fs));   // 150ms 이동평균 창
    this.winSum = 0; this.winI = 0;
    this.thr = 0;                                          // 적응형 임계값
    this.peakE = 0;                                        // 최근 에너지 최대치
    this.lastBeat = -1e9;
    this.searching = false; this.candI = 0; this.candV = -1e9;
    this.rr = [];                                          // 최근 RR 간격(ms)
    this.warmup = 2 * fs;                                  // 처음 2초는 필터 안정화
    this.hist = new Float32Array(fs);                      // 최근 1초 필터 출력
  }

  push(raw) {
    let y = raw;
    for (const f of this.filters) y = f.step(y);

    const d = y - this.prev; this.prev = y;
    const e2 = d * d;
    this.winSum += e2 - this.win[this.winI];
    this.win[this.winI] = e2; this.winI = (this.winI + 1) % this.win.length;
    const e = this.winSum / this.win.length;

    const i = this.n++;
    this.hist[i % this.hist.length] = y;
    let beat = null;
    if (i < this.warmup) { this.peakE = Math.max(this.peakE * 0.999, e); this.thr = 0.35 * this.peakE; return { y, beat }; }

    this.peakE = Math.max(this.peakE * (1 - 1 / (3 * this.fs)), e); 
    this.thr = 0.35 * this.peakE;

    const refractory = i - this.lastBeat < 0.3 * this.fs;       
    if (!this.searching && e > this.thr && !refractory) {
      this.searching = true; this.candStart = i; this.candEnd = i + Math.round(0.12 * this.fs);
    }
    if (this.searching) {
      if (i >= this.candEnd) {
        this.searching = false;
        const from = Math.max(this.candStart - Math.round(0.15 * this.fs), this.lastBeat + 1, i - this.hist.length + 1);
        this.candI = from; this.candV = -Infinity;
        for (let k = from; k <= i; k++) { const v = this.hist[k % this.hist.length]; if (v > this.candV) { this.candV = v; this.candI = k; } }
        const rrMs = (this.candI - this.lastBeat) * 1000 / this.fs;
        this.lastBeat = this.candI;
        let hr = null;
        this.beatCount = (this.beatCount || 0) + 1;
        if (this.beatCount > 2 && rrMs > 300 && rrMs < 2000) {
          this.rr.push(rrMs); if (this.rr.length > 8) this.rr.shift();
          const avg = this.rr.reduce((a, b) => a + b, 0) / this.rr.length;
          hr = 60000 / avg;
        }
        beat = { index: this.candI, rrMs, hr };
      }
    }
    return { y, beat };
  }
}

const BEAT_PRE = 0.30;   // R 앞 0.30초
const BEAT_POST = 0.50;  // R 뒤 0.50초

const NORMAL_RANGES = {
  hr:  { min: 60,  max: 100, unit: "bpm", label: "심박수" },
  rr:  { min: 600, max: 1000, unit: "ms", label: "RR 간격" },
  pr:  { min: 120, max: 200, unit: "ms", label: "PR 간격" },
  qrs: { min: 60,  max: 100, unit: "ms", label: "QRS 폭" },
  qtc: { min: 350, max: 450, unit: "ms", label: "QTc" },
};

function averageBeat(signal, rIdx, fs) {
  const pre = Math.round(BEAT_PRE * fs), post = Math.round(BEAT_POST * fs), len = pre + post + 1;
  const rr = [];
  for (let k = 1; k < rIdx.length; k++) rr.push(rIdx[k] - rIdx[k - 1]);
  if (rr.length < 3) return null;
  const sorted = [...rr].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];

  const acc = new Float64Array(len);
  let used = 0;
  for (let k = 1; k < rIdx.length - 1; k++) {
    const r = rIdx[k];
    // RR이 중앙값에서 20% 넘게 벗어나는 박동 제외
    if (Math.abs(r - rIdx[k - 1] - med) > 0.2 * med || Math.abs(rIdx[k + 1] - r - med) > 0.2 * med) continue;
    if (r - pre < 0 || r + post >= signal.length) continue;
    for (let j = 0; j < len; j++) acc[j] += signal[r - pre + j];
    used++;
  }
  if (used < 3) return null;
  const beat = new Float32Array(len);
  for (let j = 0; j < len; j++) beat[j] = acc[j] / used;
  return { beat, fs, rAt: pre, beatsUsed: used, rrMs: med * 1000 / fs };
}

function analyzeBeat(beat, fs, rAt, rrMs) {
  const ms = (n) => Math.round(n * 1000 / fs);
  const s = (sec) => Math.round(sec * fs);
  const argBy = (a, b, cmp) => { let best = a; for (let i = a; i <= b; i++) if (cmp(beat[i], beat[best])) best = i; return best; };
  const clampI = (i) => Math.max(0, Math.min(beat.length - 1, i));

  const R = rAt;
  const slope = (i) => Math.abs(beat[clampI(i + 1)] - beat[clampI(i - 1)]) / 2;
  let maxSlope = 0;
  for (let i = R - s(0.05); i <= R + s(0.05); i++) maxSlope = Math.max(maxSlope, slope(i));
  const thr = 0.1 * maxSlope;
  // QRS 시작/끝: R에서 바깥으로 가다가 기울기가 12ms 이상 계속 작게 유지되는 첫 지점
  const flat = (i, dir) => slope(i) < thr && slope(i + dir) < thr && slope(i + 2 * dir) < thr;
  let qrsOn = R;  while (qrsOn > R - s(0.14) && !flat(qrsOn, -1)) qrsOn--;
  let qrsOff = R; while (qrsOff < R + s(0.16) && !flat(qrsOff, +1)) qrsOff++;
  const Q = argBy(qrsOn, R, (x, y) => x < y);
  const S = argBy(R, qrsOff, (x, y) => x < y);

  // 기준선: PR 분절 (QRS 시작 10~40ms 전 구간의 중앙값)
  const seg = Array.from(beat.slice(clampI(qrsOn - s(0.04)), clampI(qrsOn - s(0.01)) + 1)).sort((a, b) => a - b);
  const base = seg[Math.floor(seg.length / 2)];
  const amp = beat[R] - base;

  // P파: QRS 시작 전 0.30초 안의 최댓값, 시작점은 진폭 20% 지점
  const P = argBy(clampI(R - s(0.30)), clampI(qrsOn - s(0.03)), (x, y) => x > y);
  const pAmp = beat[P] - base;
  let pOn = P; while (pOn > 0 && beat[pOn] - base > 0.2 * pAmp) pOn--;

  // T파: QRS 끝 60ms 뒤부터 R 뒤 0.45초 사이에서 기준선과 가장 먼 점
  const tFrom = clampI(qrsOff + s(0.06)), tTo = clampI(Math.min(R + s(0.45), R + Math.round(0.75 * rrMs * fs / 1000)));
  const T = argBy(tFrom, tTo, (x, y) => Math.abs(x - base) > Math.abs(y - base));
  const tAmp = beat[T] - base;
  let tEnd = T; while (tEnd < beat.length - 1 && Math.abs(beat[tEnd] - base) > 0.15 * Math.abs(tAmp)) tEnd++;

  const pr = ms(qrsOn - pOn), qrs = ms(qrsOff - qrsOn), qt = ms(tEnd - qrsOn);
  const qtc = Math.round(qt / Math.sqrt(rrMs / 1000));   // Bazett 보정
  return {
    base, amp,
    points: { P, Q, R, S, T, pOn, qrsOn, qrsOff, tEnd },
    values: { hr: Math.round(60000 / rrMs), rr: Math.round(rrMs), pr, qrs, qt, qtc },
    pValid: pAmp > 0.03 * amp,
    tValid: Math.abs(tAmp) > 0.05 * amp,
  };
}

function makeStandardBeat(fs) {
  const waves = [
    [0.13, -0.170, 0.022],   // P
    [-0.10, -0.028, 0.008],  // Q
    [1.00, 0.000, 0.010],    // R
    [-0.22, 0.028, 0.009],   // S
    [0.30, 0.250, 0.042],    // T
  ];
  const pre = Math.round(BEAT_PRE * fs), post = Math.round(BEAT_POST * fs), len = pre + post + 1;
  const beat = new Float32Array(len);
  for (let j = 0; j < len; j++) {
    const t = (j - pre) / fs;
    let v = 0;
    for (const [a, mu, sd] of waves) v += a * Math.exp(-((t - mu) ** 2) / (2 * sd * sd));
    beat[j] = v;
  }
  const at = (sec) => pre + Math.round(sec * fs);
  const points = {
    P: at(-0.170), Q: at(-0.028), R: pre, S: at(0.028), T: at(0.250),
    pOn: at(-0.170 - 2.5 * 0.022), qrsOn: at(-0.028 - 2 * 0.008),
    qrsOff: at(0.028 + 2 * 0.009), tEnd: at(0.250 + 2.5 * 0.042),
  };
  const ms = (n) => Math.round(n * 1000 / fs);
  const qt = ms(points.tEnd - points.qrsOn);
  const analysis = {
    base: 0, amp: 1, points, pValid: true, tValid: true,
    values: { hr: 60, rr: 1000, pr: ms(points.qrsOn - points.pOn), qrs: ms(points.qrsOff - points.qrsOn), qt, qtc: qt },
  };
  return { beat, fs, rAt: pre, rrMs: 1000, analysis };
}

const FS = 250;
const DEFAULT_URL = "ws://192.168.4.1:8080";

function parseMessage(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  const seq = dv.getUint16(0, true);
  const samples = [];
  for (let o = 2; o + 1 < dv.byteLength; o += 2) samples.push(dv.getUint16(o, true));
  return { seq, samples };
}

function seqGap(lastSeq, seq) {
  if (lastSeq === null) return 0;
  const gap = (seq - lastSeq - 1) & 0xffff;
  return gap < 1000 ? gap : 0;
}

function normalizeUrl(input) {
  let s = (input || "").trim();
  if (!s) return DEFAULT_URL;
  if (!/^wss?:\/\//.test(s)) s = "ws://" + s;
  if (!/:\d+$/.test(s.replace(/\/$/, ""))) s = s.replace(/\/$/, "") + ":8080";
  return s;
}

// 그래프 좌표 계산
function scopeModel({ trace, beats, pos, N }, W, H, fs) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < N; i++) { const v = trace[i]; if (v === v) { if (v < mn) mn = v; if (v > mx) mx = v; } }
  if (!(mx > mn) || W <= 0) return { path: "", markers: [] };
  const pad = (mx - mn) * 0.15, lo = mn - pad, hi = mx + pad;
  const yOf = (v) => H - ((v - lo) / (hi - lo)) * H;
  const xOf = (i) => (i / (N - 1)) * W;
  const gap = Math.round(0.08 * fs);
  const step = W < N / 2 ? 2 : 1;          
  let d = "", pen = false;
  for (let i = 0; i < N; i++) {
    const v = trace[i];
    if ((i - pos + N) % N < gap || v !== v) { pen = false; continue; }
    if (step === 2 && i % 2 && pen && !beats[i]) continue;
    d += (pen ? "L" : "M") + xOf(i).toFixed(1) + " " + yOf(v).toFixed(1);
    pen = true;
  }
  const markers = [];
  for (let i = 0; i < N; i++) if (beats[i] && (i - pos + N) % N >= gap && trace[i] === trace[i]) markers.push({ x: xOf(i), y: yOf(trace[i]) });
  return { path: d, markers };
}

// 평균 박동 그래프
const X0 = -BEAT_PRE * 1000;
const X1 = BEAT_POST * 1000;
const msOf = (b, idx) => ((idx - b.rAt) * 1000) / b.fs;
const msFromX = (x, W) => X0 + (x / W) * (X1 - X0);
const norm = (b) => Array.from(b.beat, (v) => (v - b.analysis.base) / b.analysis.amp);

// 파형 구간
function regions(b) {
  const p = b.analysis.points, m = (i) => msOf(b, i);
  return {
    P: [m(p.pOn), m(p.P) + (m(p.P) - m(p.pOn))],
    QRS: [m(p.qrsOn), m(p.qrsOff)],
    T: [m(p.T) - (m(p.tEnd) - m(p.T)), m(p.tEnd)],
    PR: [m(p.pOn), m(p.qrsOn)],
    QT: [m(p.qrsOn), m(p.tEnd)],
  };
}

function beatModel({ mine, std, labels }, W, H) {
  const xOf = (ms) => ((ms - X0) / (X1 - X0)) * W;
  const vlines = [];
  for (let ms = X0; ms <= X1 + 1e-6; ms += 40) vlines.push({ x: xOf(ms), major: Math.round(ms) % 200 === 0 });
  const hlines = [];
  for (let k = 0; k <= 10; k++) hlines.push({ y: (k * H) / 10, major: k % 5 === 0 });

  const series = [];
  if (std) series.push({ key: "std", b: std, y: norm(std) });
  if (mine) series.push({ key: "mine", b: mine, y: norm(mine) });
  let mn = Infinity, mx = -Infinity;
  for (const s of series) for (const v of s.y) { if (v < mn) mn = v; if (v > mx) mx = v; }
  if (!series.length) return { xOf, vlines, hlines, series: [], labels: [] };
  const pad = (mx - mn) * 0.12, lo = mn - pad, hi = mx + pad * 1.6;
  const yOf = (v) => H - ((v - lo) / (hi - lo)) * H;
  for (const s of series) {
    s.path = s.y.map((v, i) => (i ? "L" : "M") + xOf(msOf(s.b, i)).toFixed(1) + " " + yOf(v).toFixed(1)).join("");
  }
  const out = [];
  const ls = series.find((s) => s.key === labels);
  if (ls) {
    const a = ls.b.analysis, p = a.points;
    for (const k of ["P", "Q", "R", "S", "T"]) {
      if ((k === "P" && !a.pValid) || (k === "T" && !a.tValid)) continue;
      const v = ls.y[p[k]];
      out.push({ k, x: xOf(msOf(ls.b, p[k])), y: yOf(v), below: k === "Q" || k === "S" || v < 0, key: ls.key });
    }
  }
  return { xOf, vlines, hlines, series, labels: out };
}

// 퀴즈 문항과 문제 세트

const WAVE_INFO = {
  P:   { name: "P파", what: "심방 탈분극", text: "동방결절에서 시작된 전기 신호가 좌우 심방으로 퍼지며 심방이 수축할 준비를 하는 과정이에요. 작고 둥근 모양이 정상이에요." },
  QRS: { name: "QRS군", what: "심실 탈분극", text: "신호가 심실 근육 전체로 빠르게 퍼지는 과정이에요. 심실 근육이 두껍기 때문에 가장 크고 뾰족하게 나타나요. 정상 폭은 0.12초 미만이에요." },
  T:   { name: "T파", what: "심실 재분극", text: "수축한 심실이 다음 박동을 위해 전기적으로 회복하는 과정이에요. 보통 QRS와 같은 방향(위쪽)으로 완만하게 나타나요." },
  PR:  { name: "PR 간격", what: "심방 → 심실 전도 시간", text: "P파 시작부터 QRS 시작까지예요. 방실결절에서 신호가 잠깐 지연되는 시간이 포함돼요. 정상은 0.12~0.20초예요." },
  QT:  { name: "QT 간격", what: "심실 탈분극 + 재분극 시간", text: "QRS 시작부터 T파 끝까지예요. 심박수가 빠를수록 짧아지기 때문에 심박수로 보정한 QTc(Bazett 공식)로 비교해요." },
};

const BANK = [
  { q: "P파는 심장의 어떤 전기적 활동을 나타낼까요?", a: "심방 탈분극", w: ["심실 탈분극", "심실 재분극", "심방 재분극"], e: "P파는 동방결절에서 시작된 신호가 심방으로 퍼지는 심방 탈분극이에요." },
  { q: "QRS군은 무엇을 나타낼까요?", a: "심실 탈분극", w: ["심방 탈분극", "심실 재분극", "방실결절 지연"], e: "QRS군은 신호가 심실 근육 전체로 퍼지는 심실 탈분극이에요. 근육량이 많아 가장 크게 보여요." },
  { q: "T파는 무엇을 나타낼까요?", a: "심실 재분극", w: ["심실 탈분극", "심방 탈분극", "심방 재분극"], e: "T파는 심실이 전기적으로 회복하는 심실 재분극이에요." },
  { q: "심방 재분극이 심전도에서 잘 보이지 않는 이유는?", a: "QRS군에 가려지기 때문", w: ["심방 재분극이 일어나지 않기 때문", "T파와 합쳐지기 때문", "P파 안에 포함되기 때문"], e: "심방 재분극은 심실 탈분극과 거의 같은 시기에 일어나 훨씬 큰 QRS군에 묻혀요." },
  { q: "정상 PR 간격은?", a: "0.12 ~ 0.20초", w: ["0.04 ~ 0.10초", "0.20 ~ 0.30초", "0.35 ~ 0.45초"], e: "정상 PR 간격은 0.12~0.20초(작은 칸 3~5칸)예요. 길어지면 방실 전도 지연을 의심해요." },
  { q: "정상 QRS 폭은 보통 몇 초 미만일까요?", a: "0.12초", w: ["0.04초", "0.20초", "0.40초"], e: "정상 QRS 폭은 0.12초(작은 칸 3칸) 미만, 보통 0.06~0.10초예요." },
  { q: "기록 속도 25mm/s에서 심전도 용지의 작은 칸(1mm)은 몇 초일까요?", a: "0.04초", w: ["0.02초", "0.10초", "0.20초"], e: "1초에 25mm를 기록하므로 1mm는 1/25 = 0.04초예요." },
  { q: "기록 속도 25mm/s에서 큰 칸(5mm)은 몇 초일까요?", a: "0.20초", w: ["0.04초", "0.10초", "1.00초"], e: "큰 칸은 작은 칸 5개이므로 0.04 × 5 = 0.20초예요." },
  { q: "성인의 정상 동리듬 심박수 범위는?", a: "60 ~ 100회/분", w: ["40 ~ 60회/분", "100 ~ 150회/분", "50 ~ 120회/분"], e: "60회 미만은 서맥, 100회 초과는 빈맥이라고 해요." },
  { q: "RR 간격이 0.75초라면 심박수는?", a: "80회/분", w: ["75회/분", "60회/분", "100회/분"], e: "심박수 = 60 ÷ RR(초) = 60 ÷ 0.75 = 80회/분이에요." },
  { q: "R파와 다음 R파 사이에 큰 칸이 4개라면 심박수는? (300 법칙)", a: "75회/분", w: ["60회/분", "100회/분", "150회/분"], e: "300 ÷ 큰 칸 수 = 300 ÷ 4 = 75회/분이에요." },
  { q: "정상 심장 박동을 시작하는 자연 박동 조율기는?", a: "동방결절 (SA node)", w: ["방실결절 (AV node)", "히스속", "푸르키네 섬유"], e: "동방결절이 가장 빠르게 자발적으로 흥분해 심장 리듬을 결정해요." },
  { q: "PR 간격에 포함되는 생리적 지연은 주로 어디서 일어날까요?", a: "방실결절", w: ["동방결절", "푸르키네 섬유", "심실 근육"], e: "방실결절에서 신호가 잠깐 지연되어 심방이 다 수축한 뒤 심실이 수축할 수 있어요." },
  { q: "병원에서 쓰는 표준 심전도는 몇 개의 유도로 기록할까요?", a: "12개", w: ["1개", "3개", "6개"], e: "표준 심전도는 사지 유도 6개와 흉부 유도 6개, 총 12유도예요. 이 실습 기기는 1개 유도만 측정해요." },
];

const shuffle = (arr) => {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
};

const PR_TEXT = {
  short: ["정상 범위보다 짧다", "정상 범위보다 짧아요"],
  ok: ["정상 범위 안이다", "정상 범위 안이에요"],
  long: ["정상 범위보다 길다", "정상 범위보다 길어요"],
};

function buildQuiz(session, count = 10) {
  const qs = [];
  for (const k of shuffle(["P", "QRS", "T"]).slice(0, 2)) {
    const info = WAVE_INFO[k];
    qs.push({ kind: "tap", beat: "std", region: k, q: `표준 파형에서 ${info.name}를 터치하세요.`, e: `${info.name}: ${info.what}. ${info.text}` });
  }
  if (session) {
    const v = session.analysis.values;
    const hr = Math.round(60000 / v.rr);
    const opts = new Set([hr]);
    for (const d of shuffle([-20, -12, 12, 20, 30])) if (opts.size < 4 && hr + d > 30) opts.add(hr + d);
    qs.push({
      kind: "mc", mine: true, q: `방금 측정한 내 평균 RR 간격은 ${v.rr} ms예요. 내 심박수는 약 몇 회/분일까요?`,
      a: `${hr}회/분`, w: [...opts].filter((x) => x !== hr).map((x) => `${x}회/분`),
      e: `심박수 = 60000 ÷ RR(ms) = 60000 ÷ ${v.rr} ≈ ${hr}회/분이에요.`,
    });
    qs.push({ kind: "tap", beat: "mine", region: "QRS", q: "내 평균 박동에서 QRS군을 터치하세요.", e: "가장 크고 뾰족한 부분이 QRS군(심실 탈분극)이에요." });
    const r = NORMAL_RANGES.pr;
    const key = v.pr < r.min ? "short" : v.pr > r.max ? "long" : "ok";
    qs.push({
      kind: "mc", mine: true, q: `내 PR 간격은 약 ${v.pr} ms로 측정됐어요. 정상 범위(120~200 ms)와 비교하면?`,
      a: PR_TEXT[key][0], w: Object.values(PR_TEXT).map((x) => x[0]).filter((x) => x !== PR_TEXT[key][0]),
      e: `${v.pr} ms는 ${PR_TEXT[key][1]}. 단일 유도 측정의 근사값이라 학습용으로만 봐주세요.`,
    });
  }
  for (const b of shuffle(BANK)) { if (qs.length >= count) break; qs.push({ kind: "mc", ...b }); }
  return shuffle(qs).map((x) => (x.kind === "mc" ? { ...x, opts: shuffle([x.a, ...x.w]) } : x));
}

// 저장소: 측정 기록과 퀴즈 결과를 저장

const K_SESSIONS = "ecg.sessions";
const K_QUIZ = "ecg.quiz";

async function getList(key) {
  try { return JSON.parse(await AsyncStorage.getItem(key)) || []; } catch { return []; }
}
async function setList(key, list) {
  try { await AsyncStorage.setItem(key, JSON.stringify(list)); return true; } catch { return false; }
}

const Store = {
  async saveSession(s) { const a = await getList(K_SESSIONS); a.unshift(s); return setList(K_SESSIONS, a.slice(0, 30)); },
  listSessions: () => getList(K_SESSIONS),
  async saveQuiz(q) { const a = await getList(K_QUIZ); a.unshift(q); return setList(K_QUIZ, a.slice(0, 50)); },
  listQuiz: () => getList(K_QUIZ),
  async clear() { try { await AsyncStorage.multiRemove([K_SESSIONS, K_QUIZ]); } catch (e) { /* 실패해도 무시 */ } },
};

const WINDOW_SEC = 5;
const REC_SEC = 30;
const N = FS * WINDOW_SEC;

function freshState() {
  return {
    proc: new EcgProcessor(FS),
    trace: new Float32Array(N).fill(NaN),
    beats: new Uint8Array(N),
    pos: 0, received: 0, lost: 0, lastSeq: null,
    hr: null, rr: null, lastBeatAt: 0, startedAt: Date.now(),
    rec: null,
  };
}

function useEcgStream({ onRecorded }) {
  const s = useRef(freshState());
  const ws = useRef(null);
  const onRecordedRef = useRef(onRecorded);
  onRecordedRef.current = onRecorded;

  const [status, setStatus] = useState("idle");
  const [source, setSource] = useState(null);
  const [message, setMessage] = useState("");
  const [recording, setRecording] = useState(false);
  const [, setFrame] = useState(0);

  // 화면 갱신 부분
  useEffect(() => {
    if (status !== "live") return undefined;
    const id = setInterval(() => setFrame((f) => (f + 1) % 1e6), 66);
    return () => clearInterval(id);
  }, [status]);

  const finishRecording = useCallback(() => {
    const st = s.current, rec = st.rec;
    st.rec = null;
    setRecording(false);
    const avg = averageBeat(rec.sig, rec.r, FS);
    if (!avg) {
      setMessage("박동을 충분히 찾지 못했어요. 전극을 확인하고 움직이지 않은 상태로 다시 측정해주세요.");
      return;
    }
    const analysis = analyzeBeat(avg.beat, FS, avg.rAt, avg.rrMs);
    const session = {
      id: String(Date.now()), date: new Date().toISOString(), source: rec.source,
      durationSec: REC_SEC, beatsUsed: avg.beatsUsed, rAt: avg.rAt, fs: FS,
      beat: Array.from(avg.beat, (v) => Math.round(v * 10) / 10),
      analysis,
    };
    setMessage("");
    onRecordedRef.current && onRecordedRef.current(session);
  }, []);

  const ingest = useCallback((raw) => {
    const st = s.current;
    const { y, beat } = st.proc.push(raw);
    st.trace[st.pos] = y; st.beats[st.pos] = 0;
    if (beat) {
      const back = (st.proc.n - 1) - beat.index;
      st.beats[(st.pos - back + N) % N] = 1;
      st.lastBeatAt = Date.now();
      if (beat.hr) { st.hr = Math.round(beat.hr); st.rr = Math.round(beat.rrMs); }
    }
    st.pos = (st.pos + 1) % N;
    st.received++;
    const rec = st.rec;
    if (rec) {
      rec.sig.push(y);
      if (beat && beat.index >= rec.start) rec.r.push(beat.index - rec.start);
      if (rec.sig.length >= REC_SEC * FS) finishRecording();
    }
  }, [finishRecording]);

  const cleanup = useCallback(() => {
    if (ws.current) {
      const w = ws.current; ws.current = null;
      w.onopen = w.onmessage = w.onclose = w.onerror = null;
      try { w.close(); } catch (e) { /* 실패해도 무시 */ }
    }
    s.current.rec = null;
    setRecording(false);
  }, []);

  const begin = useCallback((kind) => {
    s.current = freshState();
    setSource(kind); setStatus("live");
    setMessage("파형이 안정되면 측정을 시작하세요. 측정 중에는 움직이지 마세요.");
  }, []);

  const stop = useCallback((why) => {
    cleanup();
    setStatus("idle"); setSource(null);
    setMessage(why || "");
  }, [cleanup]);

  const connect = useCallback((url) => {
    cleanup();
    setStatus("connecting"); setMessage(`${url} 에 연결하는 중…`);
    let opened = false;
    const w = new WebSocket(url);
    w.binaryType = "arraybuffer";
    ws.current = w;
    const timeout = setTimeout(() => {
      if (!opened && ws.current === w) stop("연결 시간이 초과됐어요. 주소, ECG-Pico 와이파이 연결, 피코 실행 상태를 확인하세요.");
    }, 7000);
    w.onopen = () => { opened = true; clearTimeout(timeout); begin("device"); };
    w.onmessage = (e) => {
      if (typeof e.data === "string") return;
      const st = s.current;
      const { seq, samples } = parseMessage(e.data);
      st.lost += seqGap(st.lastSeq, seq);
      st.lastSeq = seq;
      for (const v of samples) ingest(v);
    };
    w.onerror = () => {};
    w.onclose = () => {
      clearTimeout(timeout);
      if (ws.current === w) stop(opened ? "기기 연결이 끊겼어요." : "연결하지 못했어요. 주소와 ECG-Pico 와이파이 연결을 확인하세요.");
    };
  }, [begin, cleanup, ingest, stop]);

  const startRecording = useCallback(() => {
    const st = s.current;
    st.rec = { sig: [], r: [], start: st.proc.n, source };
    setRecording(true);
    setMessage("측정 중이에요. 움직이지 마세요.");
  }, [source]);

  useEffect(() => cleanup, [cleanup]);

  const st = s.current;
  return {
    status, source, message, recording,
    hr: st.hr, rr: st.rr, received: st.received, lost: st.lost,
    elapsedSec: status === "live" ? Math.floor((Date.now() - st.startedAt) / 1000) : 0,
    recProgress: st.rec ? st.rec.sig.length / (REC_SEC * FS) : 0,
    beatFlash: Date.now() - st.lastBeatAt < 150,
    buffers: { trace: st.trace, beats: st.beats, pos: st.pos, N },
    connect, stop, startRecording,
  };
}

// 공통 UI, 실시간 파형, 평균 박동 그래프

const C = {
  bg: "#0b0f0e", panel: "#131917", panel2: "#18201d", line: "#1f2a26",
  text: "#e7efe9", muted: "#8a9a92", accent: "#3ef08a", accentDark: "#04130b",
  std: "#c9d4ce", beat: "#ff5a6e", warn: "#ffb86b",
  gridMinor: "#0d1f16", gridMajor: "#173a28",
};

function Button({ title, onPress, kind = "primary", disabled, style }) {
  const primary = kind === "primary";
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.button,
        primary ? styles.buttonPrimary : styles.buttonSecondary,
        { opacity: disabled ? 0.4 : pressed ? 0.8 : 1 },
        style,
      ]}
    >
      <Text style={[styles.buttonText, { color: primary ? C.accentDark : C.text }]}>{title}</Text>
    </Pressable>
  );
}

function Chip({ title, on, onPress }) {
  return (
    <Pressable onPress={onPress} style={[styles.chip, on && styles.chipOn]}>
      <Text style={[styles.chipText, on && { color: C.accent }]}>{title}</Text>
    </Pressable>
  );
}

function Stat({ label, value }) {
  return (
    <View style={styles.stat}>
      <Text style={styles.statLabel}>{label}</Text>
      <Text style={styles.statValue}>{value}</Text>
    </View>
  );
}

function Segmented({ options, value, onChange }) {
  return (
    <View style={styles.segment}>
      {options.map(([k, label]) => (
        <Pressable key={k} onPress={() => onChange(k)} style={[styles.segmentItem, value === k && styles.segmentItemOn]}>
          <Text style={[styles.segmentText, value === k && { color: C.text }]}>{label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

// 실시간 파형

function ScopeView({ buffers, windowSec, height = 220 }) {
  const [W, setW] = useState(0);
  const H = height;
  const m = W ? scopeModel(buffers, W, H, FS) : { path: "", markers: [] };
  const grid = [];
  if (W) {
    for (let s = 0; s <= windowSec + 1e-6; s += 0.2) grid.push(<Line key={"v" + s} x1={(s / windowSec) * W} x2={(s / windowSec) * W} y1={0} y2={H} stroke={C.gridMinor} strokeWidth={1} />);
    for (let k = 1; k < 6; k++) grid.push(<Line key={"h" + k} x1={0} x2={W} y1={(k * H) / 6} y2={(k * H) / 6} stroke={C.gridMinor} strokeWidth={1} />);
  }
  return (
    <View
      onLayout={(e) => setW(e.nativeEvent.layout.width)}
      style={[styles.chartBox, { height: H }]}
    >
      {W > 0 && (
        <Svg width={W} height={H}>
          <Rect x={0} y={0} width={W} height={H} fill="#000" />
          {grid}
          <Path d={m.path} stroke={C.accent} strokeWidth={2} fill="none" strokeLinejoin="round" />
          {m.markers.map((p, i) => (
            <Polygon key={i} points={`${p.x},${p.y - 8} ${p.x - 5},${p.y - 16} ${p.x + 5},${p.y - 16}`} fill={C.beat} />
          ))}
        </Svg>
      )}
    </View>
  );
}

// 평균 박동 그래프: 내 파형(초록 실선) + 표준 파형(회색 점선), 구간 강조, 터치 퀴즈

function BeatChart({ mine, std, labels, highlight, hlLabel, answer, tap, tapOk, onPressMs, height = 250 }) {
  const [W, setW] = useState(0);
  const H = height;
  const m = W ? beatModel({ mine, std, labels }, W, H) : null;
  const color = (key) => (key === "mine" ? C.accent : C.std);

  const chart = m && (
    <Svg width={W} height={H}>
      <Rect x={0} y={0} width={W} height={H} fill="#000" />
      {m.vlines.map((l, i) => <Line key={"v" + i} x1={l.x} x2={l.x} y1={0} y2={H} stroke={l.major ? C.gridMajor : C.gridMinor} strokeWidth={1} />)}
      {m.hlines.map((l, i) => <Line key={"h" + i} x1={0} x2={W} y1={l.y} y2={l.y} stroke={l.major ? C.gridMajor : C.gridMinor} strokeWidth={1} />)}
      {highlight && (
        <>
          <Rect x={m.xOf(highlight[0])} y={0} width={m.xOf(highlight[1]) - m.xOf(highlight[0])} height={H} fill="rgba(62,240,138,0.14)" />
          {hlLabel ? <SvgText x={(m.xOf(highlight[0]) + m.xOf(highlight[1])) / 2} y={H - 8} fill={C.accent} fontSize={12} textAnchor="middle">{hlLabel}</SvgText> : null}
        </>
      )}
      {answer && (
        <Rect x={m.xOf(answer[0])} y={2} width={m.xOf(answer[1]) - m.xOf(answer[0])} height={H - 4} fill="none" stroke={C.accent} strokeWidth={2} strokeDasharray="4,4" />
      )}
      {m.series.map((s) => (
        <Path key={s.key} d={s.path} fill="none" stroke={color(s.key)} strokeWidth={s.key === "mine" ? 2.4 : 1.6}
          strokeDasharray={s.key === "std" ? "6,5" : undefined} strokeLinejoin="round" />
      ))}
      {m.labels.map((l) => (
        <React.Fragment key={l.k}>
          <Circle cx={l.x} cy={l.y} r={3.5} fill={color(l.key)} />
          <SvgText x={l.x} y={l.below ? l.y + 18 : l.y - 9} fill={color(l.key)} fontSize={13} fontWeight="700" textAnchor="middle">{l.k}</SvgText>
        </React.Fragment>
      ))}
      {tap != null && <Line x1={m.xOf(tap)} x2={m.xOf(tap)} y1={0} y2={H} stroke={tapOk ? C.accent : C.beat} strokeWidth={2.5} />}
    </Svg>
  );

  return (
    <View
      onLayout={(e) => setW(e.nativeEvent.layout.width)}
      style={[styles.chartBox, { height: H }]}
    >
      {onPressMs ? (
        <Pressable onPress={(e) => W && onPressMs(msFromX(e.nativeEvent.locationX, W))} style={styles.flex1}>
          <View pointerEvents="none">{chart}</View>
        </Pressable>
      ) : chart}
    </View>
  );
}


// 측정, 비교, 퀴즈, 기록 화면

function MeasureScreen({ stream, lastResult, onGoCompare }) {
  const [url, setUrl] = useState(DEFAULT_URL);
  useEffect(() => { AsyncStorage.getItem("ecg.url").then((v) => v && setUrl(v)).catch(() => {}); }, []);

  const live = stream.status === "live";
  const connecting = stream.status === "connecting";
  const mm = Math.floor(stream.elapsedSec / 60), ss = String(stream.elapsedSec % 60).padStart(2, "0");

  const onConnect = () => {
    const u = normalizeUrl(url);
    setUrl(u);
    AsyncStorage.setItem("ecg.url", u).catch(() => {});
    stream.connect(u);
  };

  return (
    <View>
      <View style={styles.hrRow}>
        <Text style={[styles.heart, { transform: [{ scale: stream.beatFlash ? 1.3 : 1 }] }]}>♥</Text>
        <Text style={styles.hrValue}>{stream.hr ?? "--"}</Text>
        <Text style={styles.hrUnit}>bpm</Text>
      </View>

      <ScopeView buffers={stream.buffers} windowSec={WINDOW_SEC} />

      <View style={[styles.row, { marginTop: 12 }]}>
        <Stat label="최근 RR 간격" value={stream.rr ? `${stream.rr} ms` : "-- ms"} />
        <Stat label="연결 시간" value={`${mm}:${ss}`} />
      </View>
      <View style={[styles.row, { marginTop: 8, marginBottom: 14 }]}>
        <Stat label="수신 샘플" value={stream.received.toLocaleString()} />
        <Stat label="패킷 손실" value={String(stream.lost)} />
      </View>

      {!live ? (
        <View>
          <Text style={[styles.small, { marginBottom: 6 }]}>피코 주소 (Thonny 셸에 찍힌 주소)</Text>
          <TextInput
            value={url} onChangeText={setUrl} autoCapitalize="none" autoCorrect={false}
            keyboardType="url" placeholder="ws://192.168.4.1:8080" placeholderTextColor={C.muted}
            style={styles.input}
          />
          <Button title={connecting ? "연결 중…" : "기기 연결"} onPress={onConnect} disabled={connecting} />
        </View>
      ) : (
        <View>
          <Button
            title={stream.recording ? "측정 중… 움직이지 마세요" : lastResult ? "다시 측정하기" : `${REC_SEC}초 측정 시작`}
            onPress={stream.startRecording} disabled={stream.recording}
          />
          {stream.recording && (
            <View style={styles.progressTrack}>
              <View style={[styles.progressBar, { width: `${Math.round(stream.recProgress * 100)}%` }]} />
            </View>
          )}
          <Button title="연결 끊기" kind="secondary" onPress={() => stream.stop()} style={styles.mt8} />
        </View>
      )}

      {!!stream.message && <Text style={[styles.small, { marginTop: 10, color: /못|끊|초과/.test(stream.message) ? C.warn : C.muted }]}>{stream.message}</Text>}

      {lastResult && !stream.recording && (
        <View style={[styles.card, { marginTop: 12 }]}>
          <Text style={styles.cardTitle}>최근 측정 결과</Text>
          <Text style={styles.small}>
            평균 심박수 {lastResult.analysis.values.hr} bpm · PR {lastResult.analysis.values.pr} ms · QRS {lastResult.analysis.values.qrs} ms · QTc {lastResult.analysis.values.qtc} ms (박동 {lastResult.beatsUsed}개 평균)
          </Text>
          <Button title="표준 파형과 비교하기" onPress={onGoCompare} style={styles.mt10} />
        </View>
      )}
    </View>
  );
}

const STD = makeStandardBeat(FS);
const ROWS = [["hr", "심박수"], ["rr", "RR 간격"], ["pr", "PR 간격"], ["qrs", "QRS 폭"], ["qtc", "QTc"]];

function CompareScreen({ session }) {
  const [labels, setLabels] = useState("mine");
  const [wave, setWave] = useState("QRS");
  const ref = labels === "mine" ? session : STD;
  const hl = useMemo(() => (session ? regions(ref)[wave] : null), [session, ref, wave]);

  if (!session) {
    return <Text style={[styles.small, { textAlign: "center", paddingVertical: 40 }]}>아직 측정 기록이 없어요.{"\n"}측정 탭에서 30초 측정을 먼저 해주세요.</Text>;
  }
  const v = session.analysis.values, sv = STD.analysis.values;
  const info = WAVE_INFO[wave];
  const d = new Date(session.date);

  return (
    <View>
      <Text style={[styles.small, { marginBottom: 8 }]}>
        {d.toLocaleString("ko-KR")} · 기기 측정 · 박동 {session.beatsUsed}개 평균
      </Text>
      <BeatChart mine={session} std={STD} labels={labels} highlight={hl} hlLabel={info.name} />
      <View style={[styles.row, { gap: 14, marginTop: 8 }]}>
        <Text style={styles.small}><Text style={styles.legendMine}>━</Text> 내 평균 박동</Text>
        <Text style={styles.small}><Text style={styles.legendStd}>┅</Text> 표준 정상 파형</Text>
      </View>
      <Segmented options={[["mine", "내 파형 라벨"], ["std", "표준 파형 라벨"]]} value={labels} onChange={setLabels} />
      <View style={styles.chipRow}>
        {Object.keys(WAVE_INFO).map((k) => <Chip key={k} title={WAVE_INFO[k].name} on={k === wave} onPress={() => setWave(k)} />)}
      </View>
      <View style={[styles.card, { marginTop: 6 }]}>
        <Text style={styles.cardTitle}>{info.name} · {info.what}</Text>
        <Text style={styles.small}>{info.text}</Text>
      </View>

      <Text style={styles.h2}>간격 비교</Text>
      <View style={styles.tableHead}>
        {["항목", "내 값", "표준", "정상 범위", ""].map((h, i) => <Text key={i} style={[styles.small, { flex: [1.2, 0.9, 0.8, 1.5, 1][i], fontSize: 12 }]}>{h}</Text>)}
      </View>
      {ROWS.map(([k, name]) => {
        const r = NORMAL_RANGES[k], ok = v[k] >= r.min && v[k] <= r.max;
        return (
          <View key={k} style={styles.tableRow}>
            <Text style={[styles.cell, { flex: 1.2 }]}>{name}</Text>
            <Text style={[styles.cell, styles.bold, { flex: 0.9 }]}>{v[k]}</Text>
            <Text style={[styles.cell, styles.muted, { flex: 0.8 }]}>{sv[k]}</Text>
            <Text style={[styles.cellSmall, { flex: 1.5 }]}>{r.min}–{r.max} {r.unit}</Text>
            <View style={styles.tagCell}>
              <Text style={[styles.tag, ok ? styles.tagOk : styles.tagOut]}>
                {ok ? "범위 안" : "범위 밖"}
              </Text>
            </View>
          </View>
        );
      })}
      <Text style={[styles.small, { marginTop: 10 }]}>단일 유도(1채널) 측정의 평균 박동에서 자동으로 추정한 근사값이에요. 학습용이며 진단 목적이 아닙니다.</Text>
    </View>
  );
}

function QuizScreen({ session, onScrollTop }) {
  const [quiz, setQuiz] = useState(null);
  const [ans, setAns] = useState(null);

  const start = () => { setQuiz({ qs: buildQuiz(session), i: 0, score: 0, wrong: [], done: false }); setAns(null); onScrollTop && onScrollTop(); };

  if (!quiz) {
    return (
      <View>
        <View style={styles.card}>
          <Text style={styles.cardTitle}>심전도 퀴즈 10문제</Text>
          <Text style={styles.small}>
            개념 문제와 파형 터치 문제가 섞여 나와요.{"\n"}
            {session ? "내 측정 결과를 활용한 문제도 3개 포함돼요." : "측정을 먼저 하면 내 파형으로 푸는 문제가 추가돼요."}
          </Text>
        </View>
        <Button title="퀴즈 시작" onPress={start} style={styles.mt12} />
      </View>
    );
  }

  if (quiz.done) {
    const total = quiz.qs.length;
    return (
      <View>
        <Text style={styles.score}>{quiz.score} / {total}</Text>
        <Text style={[styles.small, { textAlign: "center" }]}>{quiz.score === total ? "모두 맞혔어요!" : `${total - quiz.score}문제를 다시 확인해 보세요.`}</Text>
        {quiz.wrong.length > 0 && <Text style={styles.h2}>틀린 문제</Text>}
        {quiz.wrong.map((q, i) => (
          <View key={i} style={[styles.card, { marginBottom: 10 }]}>
            <Text style={styles.cardTitle}>{q.q}</Text>
            <Text style={styles.small}>{q.kind === "mc" ? `정답: ${q.a}\n` : ""}{q.e}</Text>
          </View>
        ))}
        <Button title="다시 풀기" onPress={start} style={styles.mt14} />
      </View>
    );
  }

  const q = quiz.qs[quiz.i];
  const answer = (ok, extra) => {
    if (ans) return;
    setAns({ ok, ...extra });
    setQuiz((z) => ({ ...z, score: z.score + (ok ? 1 : 0), wrong: ok ? z.wrong : [...z.wrong, q] }));
  };
  const next = () => {
    if (quiz.i + 1 < quiz.qs.length) { setQuiz({ ...quiz, i: quiz.i + 1 }); setAns(null); onScrollTop && onScrollTop(); return; }
    Store.saveQuiz({ date: new Date().toISOString(), score: quiz.score, total: quiz.qs.length, wrong: quiz.wrong.map((x) => x.q) });
    setQuiz({ ...quiz, done: true });
    onScrollTop && onScrollTop();
  };

  const beat = q.kind === "tap" ? (q.beat === "std" ? STD : session) : null;
  const target = beat ? regions(beat)[q.region] : null;

  return (
    <View>
      <View style={styles.quizHead}>
        <Text style={styles.small}>{quiz.i + 1} / {quiz.qs.length}</Text>
        <Text style={styles.small}>{q.kind === "tap" ? "파형 터치" : q.mine ? "내 파형 문제" : "개념"}</Text>
      </View>
      <Text style={styles.question}>{q.q}</Text>

      {q.kind === "tap" ? (
        <BeatChart
          {...(q.beat === "std" ? { std: beat } : { mine: beat })}
          labels={ans ? q.beat : null}
          answer={ans ? target : null}
          tap={ans ? ans.tap : null} tapOk={ans && ans.ok}
          onPressMs={(ms) => answer(ms >= target[0] - 20 && ms <= target[1] + 20, { tap: ms })}
        />
      ) : (
        q.opts.map((o) => {
          const isA = o === q.a, picked = ans && ans.pick === o;
          return (
            <Pressable key={o} onPress={() => answer(isA, { pick: o })} style={[styles.option, ans && isA && styles.optionCorrect, picked && !isA && styles.optionWrong]}>
              <Text style={styles.optionText}>{o}</Text>
            </Pressable>
          );
        })
      )}

      {ans && (
        <View style={styles.feedback}>
          <Text style={styles.body}>
            <Text style={[styles.bold, { color: ans.ok ? C.accent : C.beat }]}>{ans.ok ? "정답이에요! " : "아쉬워요. "}</Text>
            {q.e}
          </Text>
          {!ans.ok && <Text style={[styles.small, { marginTop: 4 }]}>{q.kind === "mc" ? `정답: ${q.a}` : "점선 상자가 정답 구간이에요."}</Text>}
        </View>
      )}
      {ans && <Button title={quiz.i + 1 < quiz.qs.length ? "다음" : "결과 보기"} onPress={next} style={styles.mt12} />}
    </View>
  );
}

const fmt = (iso) => {
  const d = new Date(iso);
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
};

function HistoryScreen({ active, onOpenSession, onCleared }) {
  const [sessions, setSessions] = useState([]);
  const [quizzes, setQuizzes] = useState([]);

  const load = async () => { setSessions(await Store.listSessions()); setQuizzes(await Store.listQuiz()); };
  useEffect(() => { if (active) load(); }, [active]);

  const clearAll = () => Alert.alert("기록 지우기", "측정 기록과 퀴즈 기록을 모두 지울까요?", [
    { text: "취소", style: "cancel" },
    { text: "지우기", style: "destructive", onPress: async () => { await Store.clear(); await load(); onCleared && onCleared(); } },
  ]);

  return (
    <View>
      <Text style={[styles.h2, { marginTop: 4 }]}>측정 기록</Text>
      {sessions.length === 0 && <Text style={styles.small}>아직 측정 기록이 없어요.</Text>}
      {sessions.map((x) => {
        const v = x.analysis.values;
        return (
          <View key={x.id} style={styles.listRow}>
            <View style={styles.flex1}>
              <Text style={styles.listTitle}>{fmt(x.date)} · {v.hr} bpm</Text>
              <Text style={styles.small}>PR {v.pr} · QRS {v.qrs} · QTc {v.qtc} ms</Text>
            </View>
            <Button title="비교 보기" kind="secondary" onPress={() => onOpenSession(x)} style={styles.smallButton} />
          </View>
        );
      })}

      <Text style={styles.h2}>퀴즈 기록</Text>
      {quizzes.length === 0 && <Text style={styles.small}>아직 퀴즈 기록이 없어요.</Text>}
      {quizzes.map((x, i) => (
        <View key={i} style={styles.listRow}>
          <View>
            <Text style={styles.listTitle}>{fmt(x.date)}</Text>
            <Text style={styles.small}>틀린 문제 {x.total - x.score}개</Text>
          </View>
          <Text style={[styles.optionText, styles.bold]}>{x.score} / {x.total}</Text>
        </View>
      ))}

      <Button title="기록 모두 지우기" kind="secondary" onPress={clearAll} style={styles.mt8} />
    </View>
  );
}

const TABS = [
  ["measure", "♥", "측정", "실시간 측정"],
  ["compare", "≋", "비교", "표준 파형 비교"],
  ["quiz", "?", "퀴즈", "심전도 퀴즈"],
  ["history", "☰", "기록", "기록"],
];

function Main() {
  const [tab, setTab] = useState("measure");
  const [session, setSession] = useState(null);
  const [lastResult, setLastResult] = useState(null);
  const scroll = useRef(null);

  useEffect(() => { Store.listSessions().then((s) => s.length && setSession((cur) => cur || s[0])); }, []);

  const onRecorded = useCallback(async (s) => {
    setSession(s); setLastResult(s);
    await Store.saveSession(s);
  }, []);
  const stream = useEcgStream({ onRecorded });

  const go = (t) => { setTab(t); scroll.current && scroll.current.scrollTo({ y: 0, animated: false }); };
  const statusText = stream.status === "live" ? "연결됨"
    : stream.status === "connecting" ? "연결 중…" : "연결 안 됨";

  return (
    <SafeAreaView style={styles.app} edges={["top"]}>
      <View style={styles.header}>
        <Text style={styles.headerTitle}>{TABS.find((t) => t[0] === tab)[3]}</Text>
        <Text style={[styles.statusPill, stream.status === "live" && styles.statusPillOn]}>{statusText}</Text>
      </View>

      <ScrollView ref={scroll} contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
        <View style={tab === "measure" ? styles.show : styles.hide}>
          <MeasureScreen stream={stream} lastResult={lastResult} onGoCompare={() => go("compare")} />
        </View>
        {tab === "compare" && <CompareScreen session={session} />}
        <View style={tab === "quiz" ? styles.show : styles.hide}>
          <QuizScreen session={session} onScrollTop={() => scroll.current && scroll.current.scrollTo({ y: 0, animated: false })} />
        </View>
        {tab === "history" && (
          <HistoryScreen active onOpenSession={(s) => { setSession(s); go("compare"); }} onCleared={() => { setSession(null); setLastResult(null); }} />
        )}
      </ScrollView>

      <SafeAreaView edges={["bottom"]} style={styles.tabBar}>
        <View style={styles.rowPlain}>
          {TABS.map(([k, icon, label]) => (
            <Pressable key={k} onPress={() => go(k)} style={styles.tabItem}>
              <Text style={[styles.tabIcon, tab === k && styles.tabOn]}>{icon}</Text>
              <Text style={[styles.tabLabel, tab === k && styles.tabOn]}>{label}</Text>
            </Pressable>
          ))}
        </View>
      </SafeAreaView>
    </SafeAreaView>
  );
}

export default function App() {
  return (
    <SafeAreaProvider>
      <Main />
    </SafeAreaProvider>
  );
}

// stylesheet
const styles = StyleSheet.create({
  app: { flex: 1, backgroundColor: C.bg },
  header: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingHorizontal: 16, paddingVertical: 10 },
  headerTitle: { color: C.text, fontSize: 20, fontWeight: "800" },
  statusPill: { fontSize: 13, paddingHorizontal: 10, paddingVertical: 5, borderRadius: 99, borderWidth: 1, overflow: "hidden", color: C.muted, borderColor: C.line, backgroundColor: C.panel },
  statusPillOn: { color: C.accent, borderColor: "#1f5a3a" },
  content: { padding: 16, paddingBottom: 40 },
  tabBar: { backgroundColor: "rgba(11,15,14,0.98)", borderTopWidth: 1, borderColor: C.line },
  tabItem: { flex: 1, alignItems: "center", paddingTop: 8, paddingBottom: 6 },
  tabIcon: { fontSize: 20, color: C.muted },
  tabLabel: { fontSize: 12, color: C.muted, marginTop: 2 },
  tabOn: { color: C.accent },

  // 공통 글자, 카드
  card: { backgroundColor: C.panel, borderColor: C.line, borderWidth: 1, borderRadius: 14, padding: 14 },
  cardTitle: { color: C.text, fontWeight: "700", marginBottom: 4 },
  h2: { color: C.text, fontSize: 17, fontWeight: "700", marginTop: 18, marginBottom: 10 },
  small: { color: C.muted, fontSize: 13, lineHeight: 19 },
  body: { color: C.text, fontSize: 15, lineHeight: 22 },
  bold: { fontWeight: "700" },
  muted: { color: C.muted },
  flex1: { flex: 1 },
  row: { flexDirection: "row", gap: 8 },
  rowPlain: { flexDirection: "row" },

  // 버튼, 칩, 통계 카드, 선택 버튼
  button: { borderWidth: 1, borderRadius: 14, paddingVertical: 14, alignItems: "center" },
  buttonPrimary: { backgroundColor: C.accent, borderColor: C.accent },
  buttonSecondary: { backgroundColor: C.panel, borderColor: C.line },
  buttonText: { fontSize: 16, fontWeight: "700" },
  chip: { paddingVertical: 8, paddingHorizontal: 12, borderRadius: 99, borderWidth: 1, borderColor: C.line, backgroundColor: C.panel, marginRight: 6, marginBottom: 6 },
  chipOn: { borderColor: C.accent },
  chipText: { color: C.text, fontSize: 14 },
  chipRow: { flexDirection: "row", flexWrap: "wrap", marginTop: 12 },
  stat: { flex: 1, backgroundColor: C.panel, borderColor: C.line, borderWidth: 1, borderRadius: 12, padding: 12 },
  statLabel: { color: C.muted, fontSize: 12 },
  statValue: { color: C.text, fontSize: 18, fontWeight: "700", marginTop: 2, fontVariant: ["tabular-nums"] },
  segment: { flexDirection: "row", backgroundColor: C.panel, borderColor: C.line, borderWidth: 1, borderRadius: 10, padding: 3, marginTop: 10 },
  segmentItem: { flex: 1, paddingVertical: 8, borderRadius: 8, alignItems: "center" },
  segmentItemOn: { backgroundColor: C.panel2 },
  segmentText: { color: C.muted, fontSize: 14 },
  chartBox: { borderRadius: 14, overflow: "hidden", borderWidth: 1, borderColor: C.line, backgroundColor: "#000" },

  // 측정 화면
  hrRow: { flexDirection: "row", alignItems: "baseline", marginBottom: 12 },
  heart: { color: C.beat, fontSize: 26 },
  hrValue: { color: C.text, fontSize: 60, fontWeight: "800", marginLeft: 10, fontVariant: ["tabular-nums"] },
  hrUnit: { color: C.muted, fontSize: 16, marginLeft: 8 },
  input: { color: C.text, backgroundColor: C.panel, borderColor: C.line, borderWidth: 1, borderRadius: 12, padding: 12, fontSize: 16, marginBottom: 8 },
  progressTrack: { height: 6, backgroundColor: C.panel, borderRadius: 99, overflow: "hidden", marginTop: 10 },
  progressBar: { height: 6, backgroundColor: C.accent },

  // 비교 화면
  legendMine: { color: C.accent },
  legendStd: { color: C.std },
  tableHead: { flexDirection: "row", paddingVertical: 8, borderBottomWidth: 1, borderColor: C.line },
  tableRow: { flexDirection: "row", alignItems: "center", paddingVertical: 10, borderBottomWidth: 1, borderColor: C.line },
  cell: { color: C.text, fontSize: 14 },
  cellSmall: { color: C.muted, fontSize: 12 },
  tagCell: { flex: 1, alignItems: "flex-start" },
  tag: { fontSize: 12, paddingHorizontal: 7, paddingVertical: 2, borderRadius: 99, overflow: "hidden" },
  tagOk: { color: C.accent, backgroundColor: "rgba(62,240,138,0.12)" },
  tagOut: { color: C.warn, backgroundColor: "rgba(255,184,107,0.14)" },

  // 퀴즈 화면
  score: { color: C.text, fontSize: 56, fontWeight: "800", textAlign: "center", marginTop: 18 },
  quizHead: { flexDirection: "row", justifyContent: "space-between", marginBottom: 8 },
  question: { color: C.text, fontSize: 18, fontWeight: "700", lineHeight: 26, marginBottom: 12 },
  option: { marginTop: 8, padding: 14, borderRadius: 14, borderWidth: 1, borderColor: C.line, backgroundColor: C.panel },
  optionCorrect: { borderColor: C.accent, backgroundColor: "rgba(62,240,138,0.10)" },
  optionWrong: { borderColor: C.beat, backgroundColor: "rgba(255,90,110,0.10)" },
  optionText: { color: C.text, fontSize: 16 },
  feedback: { marginTop: 12, padding: 12, borderRadius: 12, backgroundColor: C.panel2 },

  // 기록 화면
  listRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", paddingVertical: 12, borderBottomWidth: 1, borderColor: C.line },
  listTitle: { color: C.text, fontSize: 15 },
  smallButton: { paddingVertical: 8, paddingHorizontal: 12 },

  // 간격, 화면 표시
  mt8: { marginTop: 8 }, mt10: { marginTop: 10 }, mt12: { marginTop: 12 }, mt14: { marginTop: 14 },
  show: { display: "flex" }, hide: { display: "none" },
});
