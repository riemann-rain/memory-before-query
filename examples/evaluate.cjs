// Run from the repository root with Node 20+. No network, no training data bundled.
"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const {Learner} = require("../active_memory/learner.js");
const {make} = require("./world.js");

const range = n => Array.from({length:n},(_,i)=>i);
const avg = xs => xs.reduce((a,b)=>a+b,0)/xs.length;
const round = x => +x.toFixed(7);
const sd = xs => {
  const center=avg(xs);
  return Math.sqrt(xs.reduce((s,x)=>s+(x-center)**2,0)/(xs.length-1));
};
const methods = ["adaptive","direct","fixed","greedy","sign","local","cold"];
const batches = {};
const cpu={};

function timed(method,fn) {
  const start=process.cpuUsage();
  const value=fn();
  const used=process.cpuUsage(start);
  cpu[method]=(cpu[method]||0)+used.user+used.system;
  return value;
}

function record(unit,group,method,loss){
  const data = batches[group] ||= {};
  const series = data[method] ||= {};
  const cell = series[unit] ||= {total:0,n:0};
  cell.total+=loss;
  cell.n++;
}

function summarize() {
  const result={};
  for(const [group,data] of Object.entries(batches)){
    const values = Object.entries(data).map(([method,units])=>[method,
      Object.values(units).map(c=>c.total/c.n)]);
    const base=values[0][1];
    result[group]=Object.fromEntries(values.map(([method,losses])=>{
      const diffs=losses.map((v,i)=>v-base[i]);
      return [method,{mean:round(avg(losses)), sd:round(sd(losses)), delta:round(avg(diffs)),
        pairedSD:round(sd(diffs)), wins:diffs.filter(x=>x>1e-12).length,
        units:losses.length, n:Object.values(data[method]).reduce((s,c)=>s+c.n,0),
        byUnit:losses.map(round)}];
    }));
  }
  return result;
}

function trial(model, target, row, mode, online){
  const reads=new Set();
  const ticket=model.ask(target, index=>{
    assert(index>=0 && index<model.d && !reads.has(index) && reads.size<2);
    reads.add(index);
    return row[index];
  },{context:online ? "stream" : null, mode:mode==="cold"?"local":mode});
  assert.equal(reads.size,2);
  const result=row[model.d+target];
  const loss=(ticket.p-result)**2;
  if(online && mode!=="direct") model.feedback(ticket,result);
  return loss;
}

function models(base){
  return Object.fromEntries(methods.map(name=>[name, name==="cold" ?
    new Learner(base.d,base.t) : Learner.load(base.dump())]));
}

function checkRetention(old,model) {
  for(let y=0;y<model.t;y++) assert.deepEqual(model.plan(y),old.plan(y));
  assert.equal(model.dump(),Learner.load(model.dump()).dump());
}

function experiment(){
  let memory=0, after=0;
  for(const id of range(32)) {
    const seed=1024+id;
    const sim=make(seed);
    const rows=(n,kind)=>range(n).map(()=>sim.row(kind));
    const train=rows(256,"source");
    const base=timed("fit",()=>train.reduce((m,x)=>m.observe(x),new Learner(8,4)));
    memory+=Buffer.byteLength(base.dump());
    const test=rows(256,"near");
    for(const name of ["adaptive","fixed","greedy"]){
      const reader=Learner.load(base.dump());
      timed("frozen/"+name,()=>test.forEach((x,i)=>{
        const y=i%4;
        const loss=trial(reader,y,x,name,false);
        record(seed,"frozen",name,loss);
        record(seed,["selector","joint","copy","selector"][y],name,loss);
      }));
    }

    const same=rows(128,"near"), flipped=rows(256,"changed");
    const other=rows(128,"other"), noise=rows(128,"noise");
    for(const name of methods) {
      const fresh=()=>name==="cold"?new Learner(8,4):Learner.load(base.dump());
      const m=fresh(), unrelated=fresh(), none=fresh();
      timed("online/"+name,()=>{
        same.forEach((x,i)=>record(seed,"same",name,trial(m,i%4,x,name,true)));
        flipped.forEach((x,i)=>{
          const loss=trial(m,i%4,x,name,true);
          record(seed,i<32?"switchEarly":"switchLate",name,loss);
          if(i>=32) record(seed,i%4<2?"flippedOutputs":"unchangedOutputs",name,loss);
        });
        other.forEach((x,i)=>record(seed,"unrelated",name,trial(unrelated,i%4,x,name,true)));
        noise.forEach((x,i)=>record(seed,"noise",name,trial(none,i%4,x,name,true)));
      });
      if(name==="adaptive") {
        after+=Buffer.byteLength(m.dump());
        checkRetention(base,m);
      }
    }
  }
  return {initialBytes:memory/32,afterSwitchBytes:after/32};
}

function weather(path) {
  const raw=JSON.parse(fs.readFileSync(path,"utf8"));
  assert.equal(Object.keys(raw).length,8);
  for(const [year,stations] of Object.entries(raw)) {
    assert.equal(stations.length,8);
    for(const site of stations){
      assert.equal(site.train.length,144);
      assert.equal(site.test.length,22);
      const base=timed("fit",()=>site.train.reduce((m,x)=>m.observe(x),new Learner(28,4)));
      const learners=models(base);
      for(const name of methods) timed("weather/"+name,()=>{
        for(const x of site.test) for(let t=0;t<4;t++){
          record(year,"weather",name,trial(learners[name],t,x,name,true));
        }
      });
      checkRetention(base,learners.adaptive);
    }
  }
  return {};
}

const extra=process.argv[2]?weather(process.argv[2]):experiment();
console.log(JSON.stringify({groups:summarize(),...extra},null,2));
console.error(JSON.stringify({node:process.version,cpuSeconds:Object.fromEntries(
  Object.entries(cpu).map(([name,v])=>[name,v/1e6])),peakRSSKiB:process.resourceUsage().maxRSS}));
