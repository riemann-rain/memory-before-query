"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawnSync} = require("node:child_process");
const script = path.join(__dirname, "../examples/table.cjs");

function workspace(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "active-table-"));
  t.after(() => {
    // Remove only the regular files created by this test in its own new directory.
    for (const item of fs.readdirSync(dir, {withFileTypes:true})) {
      if (item.isFile()) fs.unlinkSync(path.join(dir, item.name));
    }
    fs.rmdirSync(dir);
  });
  return {
    put: (name, text) => fs.writeFileSync(path.join(dir, name), text, {flag:"wx"}),
    get: name => fs.readFileSync(path.join(dir, name), "utf8"),
    has: name => fs.existsSync(path.join(dir, name)),
    run(...args) {
      const r = spawnSync(process.execPath, [script, ...args], {cwd:dir, encoding:"utf8"});
      if (r.error) throw r.error;
      return r;
    }
  };
}

test("train, continue, freeze and score two outputs from binary CSV", t => {
  const {run, put, get} = workspace(t);
  const block = "0,0,0,0\r\n0,1,1,0\r\n1,0,1,0\r\n1,1,0,1\r\n"; // XOR, AND
  put("train.csv", "\uFEFF" + block.repeat(3));
  put("more.csv", block.repeat(5));
  put("check.csv", block.trimEnd());
  const trained = run("train", "2", "train.csv", "old.json");
  assert.equal(trained.status, 0, trained.stderr);
  assert.match(trained.stdout, /columns=4 inputs=2 outputs=2 rows=12 trained=12/);
  const before = get("old.json");
  const updated = run("extend", "old.json", "more.csv", "new.json");
  assert.equal(updated.status, 0, updated.stderr);
  assert.match(updated.stdout, /trained=32/);
  assert.equal(get("old.json"), before);
  const saved = get("new.json");
  const evaluated = run("evaluate", "new.json", "check.csv");
  assert.equal(evaluated.status, 0, evaluated.stderr);
  assert.match(evaluated.stdout, /Baseline Brier=0\.250000/);
  // Eight examples at each leaf with Laplace estimates 1/10 or 9/10.
  for (const y of [0,1]) {
    assert.ok(evaluated.stdout.includes("output=" + y + " Brier=0.010000 gain=0.240000"));
  }
  assert.match(evaluated.stdout, /first=0 next=\[1,1\] probs=\[0\.100000,0\.900000,0\.900000,0\.100000\]/);
  assert.equal(get("new.json"), saved);
});

test("reject invalid CSV, output collisions and schema changes", t => {
  const {run, put, get, has} = workspace(t);
  put("valid.csv", "1,0,1\n");
  const initial = run("train", "2", "valid.csv", "state.json");
  assert.equal(initial.status, 0, initial.stderr);
  const saved = get("state.json");
  for (const args of [["train", "2", "valid.csv"], ["extend", "state.json", "valid.csv"]]) {
    const conflict = run(...args, "state.json");
    assert.equal(conflict.status, 1);
    assert.match(conflict.stderr, /Output exists/);
    assert.equal(get("state.json"), saved);
  }
  const bad = ["", "a,b,c", "1,1,", "1,0,2", "1,0,0\n1,0", "1,1", "1,0,0,1"];
  bad.forEach((data, i) => {
    const name = i + ".csv";
    put(name, data);
    assert.equal(run("extend", "state.json", name, "fail.json").status, 1);
    assert.equal(has("fail.json"), false);
  });
  assert.equal(run("train", "1", "valid.csv", "fail.json").status, 1);
  assert.equal(has("fail.json"), false);
  assert.equal(get("state.json"), saved);
});
