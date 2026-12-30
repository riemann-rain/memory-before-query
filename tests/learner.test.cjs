"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {Learner} = require("../active_memory/learner.js");

// A deterministic, balanced table independent of the demo's world generator.
// Targets come after all inputs. None of the training rows specifies an action.
const table = Array.from({length:16}, (_, n) => {
  const [a,b,c,d] = [0,1,2,3].map(i => (n >> i) & 1);
  return [a,b,c,d, a ? b : c, b ^ d];
});

function trained() {
  const model = new Learner(4, 2);
  for (let pass = 0; pass < 16; pass++) {
    for (const row of table) model.observe(row);
  }
  return model;
}

function ask(model, target, x, context) {
  const transcript = [];
  const read = i => {
    assert.ok(Number.isInteger(i) && i >= 0 && i < 4, "target or invalid address queried");
    assert.ok(transcript.length < 2, "reading budget exceeded");
    assert.ok(!transcript.some(([j]) => i === j), "duplicate read");
    transcript.push([i,x[i]]);
    return x[i];
  };
  const result = context === undefined
    ? model.ask(target, read)
    : model.ask(target, read, {context});
  assert.equal(transcript.length, 2);
  assert.deepEqual(result.reads, transcript);
  assert.ok(Number.isFinite(result.p) && result.p >= 0 && result.p <= 1);
  return result;
}

test("learns an adaptive second address from raw rows", () => {
  const model = trained();
  const plan = model.plan(0);
  assert.equal(plan.first, 0);
  assert.deepEqual(Array.from(plan.next), [2,1]);
  assert.ok(Number.isFinite(plan.risk) && plan.risk >= 0);
  for (const row of table) {
    const answer = ask(model, 0, row);
    const [[i,a],[j,b]] = answer.reads;
    assert.equal(i, 0);
    assert.equal(j, a ? 1 : 2);
    assert.equal(answer.p, plan.probs[2*a + b]);
    assert.ok(row[4] ? answer.p > 0.5 : answer.p < 0.5);
  }
});

test("the requested output can arrive after writing, even when one read has no signal", () => {
  const model = Learner.load(trained().dump());
  for (const row of table) {
    const answer = ask(model, 1, row);
    const addresses = answer.reads.map(([i]) => i).sort();
    assert.deepEqual(addresses, [1,3]);
    assert.ok(row[5] ? answer.p > 0.5 : answer.p < 0.5);
    const other = ask(model, 0, row);
    assert.ok(row[4] ? other.p > 0.5 : other.p < 0.5);
  }
});

test("plain inference is read only, and feedback applies at most once", () => {
  const model = trained();
  const before = model.dump();
  const plain = ask(model, 0, table[3]);
  assert.equal(model.dump(), before);
  assert.throws(() => model.feedback(plain, 0));
  assert.equal(model.dump(), before);

  const pending = ask(model, 0, table[3], "A");
  model.feedback(pending, 0);
  const learned = model.dump();
  assert.throws(() => model.feedback(pending, 1));
  assert.equal(model.dump(), learned);
});

test("correcting A changes A without changing B or the read-only base", () => {
  const model = trained();
  const independent = Learner.load(model.dump());
  const x = table[0];
  const initial = ask(model, 0, x).p;
  const first = ask(model, 0, x, "A");
  const firstP = first.p;
  model.feedback(first, 1);
  for (let step = 0; step < 64; step++) {
    const r = ask(model, 0, x, "A");
    model.feedback(r, 1);
  }
  assert.ok(ask(model, 0, x, "A").p > firstP, "repeated contrary feedback had no effect");
  const b = ask(model, 0, x, "B");
  const control = ask(independent, 0, x, "B");
  assert.deepEqual(b.reads, control.reads);
  assert.equal(b.p, control.p);
  assert.equal(ask(model, 0, x).p, initial);
});

test("JSON round trip preserves further learning, including contextual updates", () => {
  const original = trained();
  for (const row of table) {
    original.feedback(ask(original, 1, row, "A"), 1 - row[5]);
  }
  const snapshot = original.dump();
  assert.equal(typeof snapshot, "string");
  assert.doesNotThrow(() => JSON.parse(snapshot));
  const copy = Learner.load(snapshot);
  for (const [step, row] of table.entries()) {
    const context = step % 3 ? "A" : "B";
    const target = step % 2;
    const a = ask(original, target, row, context);
    const b = ask(copy, target, row, context);
    assert.deepEqual(a.reads, b.reads);
    assert.equal(a.p, b.p);
    const bit = row[4 + target] ^ 1;
    original.feedback(a, bit);
    copy.feedback(b, bit);
    const newRow = row.slice(0, 4).concat([1-row[4], row[5]]);
    original.observe(newRow);
    copy.observe(newRow);
  }
  assert.deepEqual(JSON.parse(original.dump()), JSON.parse(copy.dump()));
  for (const target of [0,1]) assert.deepEqual(original.plan(target), copy.plan(target));
});

test("rejects malformed data and out-of-bounds operations", () => {
  const model = trained();
  assert.throws(() => model.observe([1,0,1,0,1]));
  assert.throws(() => model.observe([0,0,1,0,1,2]));
  assert.throws(() => model.plan(-1));
  assert.throws(() => model.plan(2));
  assert.throws(() => model.ask(0, () => 2));
  assert.throws(() => model.feedback(ask(model, 0, table[1], "A"), -1));
  assert.throws(() => Learner.load("not JSON"));
});
