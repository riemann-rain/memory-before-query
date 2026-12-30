"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const world = require("../examples/world.js");

test("fresh rows, neutral column names, safe inputs", () => {
  assert.equal(world, globalThis.SignalWorld);
  const w = world.make(42);
  assert.equal(new Set(w.names).size, 12);
  assert.throws(() => world.make(NaN), TypeError);
  assert.throws(() => w.row("constructor"), RangeError);
  const a = w.row("source");
  assert.equal(a.length, 12);
  assert.ok(a.every(x => x === 0 || x === 1));
  assert.deepEqual(a, world.make(42).row("near"));
  assert.notDeepEqual(w.row("near"), a);
});

test("choices of earlier environments do not affect paired rows", () => {
  const a = world.make(109), b = world.make(109);
  for (let i=0; i<100; i++) {
    a.row("noise");
    b.row("other");
    const x = a.row("near");
    x[8] ^= 1;
    x[9] ^= 1;
    assert.deepEqual(x, b.row("changed"));
    assert.deepEqual(a.row("source"), b.row("source"));
  }
});

test("selectors, parity, copy and independent rewiring", () => {
  for (let seed=0; seed<50; seed++) {
    const {source, other} = world.make(seed).truth;
    assert.deepEqual(Object.values(source).map(r => r.op), ["select","xor","copy","select"]);
    for (const i of [8,9,10,11]) {
      const x = source[i].inputs;
      assert.ok(x.every(k => k >= 0 && k < 8));
      assert.equal(new Set(x).size, x.length);
      assert.ok(x.some(k => !other[i].inputs.includes(k)));
    }
  }
});

test("noise and bit frequencies agree with the stated model", () => {
  const w = world.make(108);
  for (const kind of ["source","near","changed","other","noise"]) {
    const counts = Array(12).fill(0);
    const errors = Array(4).fill(0);
    const n = 16000;
    for (let j=0; j<n; j++) {
      const x = w.row(kind);
      x.forEach((bit,i) => { counts[i] += bit; });
      for (const i of [8,9,10,11]) {
        const r = w.truth[kind][i];
        const a = r.inputs.map(k => x[k]);
        const y = r.op === "select" ? a[1+a[0]] : r.op === "xor" ? a[0]^a[1] : a[0];
        errors[i-8] += x[i] ^ r.flip ^ (kind === "noise" ? x[0] : y);
      }
    }
    for (const p of counts) assert.ok(Math.abs(p/n-0.5) < 0.025);
    for (const p of errors) assert.ok(Math.abs(p/n - (kind === "noise" ? 0.5 : 0.04)) < 0.016);
  }
});
