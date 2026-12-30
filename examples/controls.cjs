// Post-hoc, matched-cost control. This run reuses the discovery examples.
"use strict";
const {Learner}=require("../active_memory/learner.js");
const {make}=require("./world.js");
const assert=require("node:assert/strict");
const stored=require("../reports/discovery.json");
const run=[];
for(let seed=4096;seed<4128;seed++) {
  const sim=make(seed);
  for(let i=0;i<256;i++) sim.row("source");
  const a=new Learner(8,4), b=new Learner(8,4);
  let state=seed+98123;
  const draw=n=>{
    state=(1664525*state+1013904223)>>>0;
    return Math.floor(n*state/4294967296);
  };
  const scores={coverage:[],random:[],fixed:[]};
  for(let k=0;k<4096;k++) {
    const row=sim.row("other"), y=k%4, learn=k<3584;
    const i=draw(8), z=draw(7), pair=[i,z+(z>=i)];
    for(const [name,m] of [["coverage",a],["random",b],["fixed",a]]){
      if(learn && name==="fixed") continue;
      const options=learn?{context:"new",mode:"probe",pair:name==="random"?pair:null}:
        {context:"new",mode:"local"};
      if(name==="fixed"){
        const choices=[];
        for(let u=0;u<8;u++) for(let v=u+1;v<8;v++) {
          const tree=m.plan(y,{context:"new",mode:"probe",pair:[u,v]});
          const loss=tree.probs.reduce((s,p)=>s+p*(1-p),0)/4;
          choices.push({u,v,loss});
        }
        const best=choices.sort((a,b)=>a.loss-b.loss)[0];
        options.mode="probe"; options.pair=[best.u,best.v];
      }
      const ticket=m.ask(y,j=>row[j],options);
      const outcome=row[8+y];
      scores[name].push((ticket.p-outcome)**2);
      if(learn)m.feedback(ticket,outcome);
    }
  }
  const avg=xs=>xs.reduce((s,v)=>s+v)/xs.length;
  const result={};
  for(const name of ["coverage","random","fixed"]) {
    const data=name==="fixed"?scores.coverage.slice(0,3584).concat(scores.fixed):scores[name];
    result[name]=[avg(data.slice(0,3584)),avg(data.slice(3584)),avg(data)];
  }
  assert(Math.abs(result.coverage[1]-stored.results[seed-4096].coverage[2])<1e-12);
  run.push(result);
}
const summary={};
for(const name of Object.keys(run[0])) summary[name]=[0,1,2].map(i=>run.reduce((s,r)=>s+r[name][i],0)/32);
console.log(JSON.stringify({columns:["learning","frozen","combined"],summary,run},null,2));
