"use strict";
// Local binary CSV. The first D columns are inputs, all remaining columns
// are targets. Keep column order unchanged between training and evaluation.
const fs = require("node:fs");
const {Learner} = require("../active_memory/learner.js");

const usage = [
  "node examples/table.cjs train D TRAIN.csv MODEL.json",
  "node examples/table.cjs extend OLD.json MORE.csv NEW.json",
  "node examples/table.cjs evaluate MODEL.json CHECK.csv",
  "Use headerless CSV with 0/1 fields, 2-64 inputs and 1-32 targets.",
  "Training reads full rows. Evaluation reads two inputs per target and never updates.",
  "Use fresh output paths. Existing files are never overwritten."
].join("\n");

function table(file, expected) {
  const lines = fs.readFileSync(file, "utf8").replace(/^\uFEFF/, "").split(/\r\n?|\n/);
  if (lines.at(-1) === "") lines.pop();
  if (!lines.length) throw new Error("Empty CSV");
  return lines.map((line, i) => {
    const fields = line.split(",").map(s => s.trim());
    if (fields.some(s => s !== "0" && s !== "1")) {
      throw new Error("Row " + (i+1) + " requires 0 or 1 in every field");
    }
    expected ??= fields.length;
    if (fields.length !== expected) {
      throw new Error("Row " + (i+1) + " requires " + expected + " columns");
    }
    return fields.map(Number);
  });
}

function score(model, rows) {
  const sums = Array(model.t).fill(0);
  for (const row of rows) {
    for (let y = 0; y < model.t; y++) {
      const seen = new Set();
      const {p, reads} = model.ask(y, i => {
        if (!Number.isInteger(i) || i < 0 || i >= model.d || seen.has(i) || seen.size >= 2) {
          throw new Error("Invalid input read");
        }
        seen.add(i);
        return row[i];
      });
      if (seen.size !== 2 || reads.length !== 2) throw new Error("Expected exactly two reads");
      sums[y] += (p - row[model.d + y]) ** 2;
    }
  }
  return sums.map(s => s / rows.length);
}

function main([action, ...args]) {
  if (action === "--help") return console.log(usage);
  const training = action === "train";
  const checking = action === "evaluate";
  if ((!training && !checking && action !== "extend") || args.length !== (checking ? 2 : 3)) {
    throw new Error(usage);
  }
  const [source, csv, dest] = args;
  if (training && !/^(?:[2-9]|[1-5][0-9]|6[0-4])$/.test(source)) {
    throw new Error("D must be an integer from 2 to 64");
  }
  let model = training ? null : Learner.load(fs.readFileSync(source, "utf8"));
  const rows = table(csv, model ? model.d + model.t : undefined);
  if (training) {
    const d = Number(source);
    const t = rows[0].length - d;
    if (t < 1 || t > 32) throw new Error("Expected 1 to 32 target columns after D inputs");
    model = new Learner(d, t);
  }
  let scores;
  if (checking) {
    scores = score(model, rows);
  } else {
    for (const row of rows) model.observe(row);
    fs.writeFileSync(dest, model.dump(), {flag:"wx", mode:0o600});
  }
  console.log("columns=" + (model.d + model.t) + " inputs=" + model.d + " outputs=" + model.t +
              " rows=" + rows.length + " trained=" + model.n);
  if (checking) console.log("Frozen. Two reads per output. Baseline Brier=0.250000. Positive gain is better.");
  console.log("Zero-based indices. next follows first=0/1. probs=P(1) for 00,01,10,11.");
  for (let y = 0; y < model.t; y++) {
    const {first, next, probs} = model.plan(y);
    const metrics = checking ? " Brier=" + scores[y].toFixed(6) +
      " gain=" + (0.25 - scores[y]).toFixed(6) : "";
    console.log("output=" + y + metrics + " first=" + first + " next=[" + next.join(",") +
                "] probs=[" + probs.map(v => v.toFixed(6)).join(",") + "]");
  }
}

try {
  main(process.argv.slice(2));
} catch (error) {
  console.error(error.code === "EEXIST" ? "Output exists. Choose a new filename." : error.message);
  process.exitCode = 1;
}
