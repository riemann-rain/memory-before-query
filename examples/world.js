// The simulator owns the complete row. Give the learner readings only via its budgeted interface.
(function () {
  "use strict";
  const names = Object.freeze(Array.from({length: 12}, (_, i) => "信号" + (i + 1)));
  const targets = [8, 9, 10, 11];

  // Mulberry32. Keep rule construction independent of the stream of observations.
  function random(seed) {
    let state = seed >>> 0;
    return function () {
      state = (state + 0x6d2b79f5) >>> 0;
      let x = Math.imul(state ^ (state >>> 15), state | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  function rule(op, inputs, flip) {
    return Object.freeze({op, inputs: Object.freeze(inputs), flip});
  }

  function rules(draw, exclude = {}) {
    const result = {};
    for (const [i, op, count] of [[8,"select",3], [9,"xor",2], [10,"copy",1], [11,"select",3]]) {
      let inputs;
      do {
        const pool = [0,1,2,3,4,5,6,7];
        inputs = Array.from({length: count}, () => pool.splice(Math.floor(draw() * pool.length), 1)[0]);
      } while ([exclude[i], result[8]].some(r => r && r.op === op &&
        inputs.every(x => r.inputs.includes(x))));
      result[i] = rule(op, inputs, Number(draw() < 0.5));
    }
    return Object.freeze(result);
  }

  function output(x, r) {
    const [a,b,c] = r.inputs;
    if (r.op === "select") return x[x[a] ? c : b] ^ r.flip;
    if (r.op === "xor") return x[a] ^ x[b] ^ r.flip;
    return x[a] ^ r.flip;
  }

  function make(seed) {
    if (!Number.isSafeInteger(seed)) throw new TypeError("Expected an integer seed");
    const draw = random(seed ^ 0xa511e9b3);
    const samples = random(seed);
    const source = rules(draw);
    const changed = {...source};
    for (const i of [8,9]) {
      const r = source[i];
      changed[i] = rule(r.op, r.inputs, 1 - r.flip);
    }
    // For display and verification only. truth[kind][8..11] uses zero-based indices.
    // select reads the gate first, then inputs[1 + gate]. Flip precedes label noise.
    const truth = Object.freeze({
      source, near: source, changed: Object.freeze(changed), other: rules(draw, source),
      noise: Object.freeze(Object.fromEntries(targets.map(i => [i, rule("noise", [], 0)])))
    });

    function row(kind) {
      if (!Object.prototype.hasOwnProperty.call(truth, kind)) throw new RangeError("Unknown environment");
      // A new row on every call. Matching seeds and call indices give paired counterfactuals.
      const bit = () => Number(samples() < 0.5);
      const x = Array.from({length: 8}, bit);
      for (const i of targets) {
        const independent = bit();
        const error = Number(samples() < 0.04);
        x.push(kind === "noise" ? independent : output(x, truth[kind][i]) ^ error);
      }
      return x;
    }
    return {row, truth, names};
  }

  const SignalWorld = Object.freeze({make});
  globalThis.SignalWorld = SignalWorld;
  if (typeof module !== "undefined" && module.exports) module.exports = SignalWorld;
})();
