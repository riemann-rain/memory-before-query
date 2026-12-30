"use strict";
const {Learner}=require("../active_memory/learner.js");
const {make}=require("../examples/world.js");
const test=require("node:test");
const assert=require("node:assert/strict");

test("balanced probes, no full records and recovery after reload",()=>{
  const sim=make(4096);
  for(let i=0;i<256;i++)sim.row("source");
  let m=new Learner(8,4);
  const counts=new Map();
  for(let k=0;k<3584;k++){
    const x=sim.row("other"),y=k%4;
    const issued=[];
    const ticket=m.ask(y,i=>{
      assert(i<8 && issued.length<2 && !issued.includes(i));
      issued.push(i);return x[i];
    },{context:"new",mode:"probe"});
    const key=[y,...issued].join("/");
    counts.set(key,1+(counts.get(key)||0));
    m.feedback(ticket,x[8+y]);
    if(k===1401)m=Learner.load(m.dump());
  }
  assert.equal(m.n,0);
  assert.equal(counts.size,112);
  assert([...counts.values()].every(x=>x===32));
  const saved=m.dump();
  m=Learner.load(saved);
  let loss=0;
  for(let k=0;k<512;k++){
    const row=sim.row("other");
    const {p}=m.ask(k%4,i=>row[i],{mode:"local",context:"new"});
    loss+=(p-row[8+k%4])**2;
  }
  assert.equal((loss/512).toFixed(4),"0.0587");
  assert.equal(saved,m.dump());
});

test("changing the first reply can alter where the second read goes",()=>{
  const m=new Learner(3,1);
  for(let n=0;n<8;n++){
    const [a,b,c]=[0,1,2].map(i=>(n>>i)&1);
    m.observe([a,b,c,a?b:c]);
  }
  const addresses=x=>m.ask(0,i=>i===0?x:0).reads.map(([i])=>i);
  assert.deepEqual(addresses(0),[0,2]);
  assert.deepEqual(addresses(1),[0,1]);
  const r=m.plan(0,{mode:"fixed"});
  assert.equal(r.next[0],r.next[1]);
});

test("mutating a response cannot direct feedback to a different leaf",()=>{
  const m=new Learner(3,1);
  const options={context:"new",mode:"probe",pair:[0,2]};
  const r=m.ask(0,i=>0,options);
  r.reads[1][0]=1; r.p=1;
  m.feedback(r,1);
  assert.equal(m.ask(0,i=>0,options).p,2/3);
  assert.equal(m.ask(0,i=>0,{...options,pair:[0,1]}).p,1/2);
  assert.throws(()=>m.ask(0,i=>0,{...options,pair:[1,1]}));
  assert.throws(()=>m.ask(0,i=>0,{...options,pair:[1,3]}));
  const before=m.dump();
  assert.throws(()=>m.ask(0,()=>m.feedback(r,0),options));
  assert.equal(m.dump(),before);
  assert.throws(()=>Learner.load(before.replace('"seen":1','"seen":0')));
});
