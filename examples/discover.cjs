// Feedback-only discovery on NEW generated worlds. Exactly two observed bits per query.
"use strict";
const assert=require("node:assert/strict");
const {Learner}=require("../active_memory/learner.js");
const {make}=require("./world.js");
const N=32, rounds=32, width=8, budget=rounds*4*28;
const names=["coverage","unplanned","reuse","adapt"];
const results=[];
const t0=process.cpuUsage();
for(let seed=4096;seed<4096+N;seed++) {
  const world=make(seed);
  const archive=new Learner(width,4);
  for(let i=0;i<256;i++) archive.observe(world.row("source"));
  const actors=[new Learner(width,4),new Learner(width,4),Learner.load(archive.dump()),Learner.load(archive.dump())];
  const loss=names.map(()=>[0,0,0]);
  const steps=[0,0,0];
  for(let i=0;i<budget+512;i++){
    const x=world.row("other"), target=i%4;
    const phase=i<448?0:i<budget?1:2;
    steps[phase]++;
    actors.forEach((agent,j)=>{
      const mode=[phase<2?"probe":"local","local","direct","adaptive"][j];
      let count=0;
      const result=agent.ask(target,k=>{ assert(k<width && ++count<=2); return x[k]; },
        {context:"new",mode});
      assert.equal(count,2);
      const y=x[width+target];
      loss[j][phase]+=(result.p-y)**2;
      if(phase<2 && j!==2) agent.feedback(result,y);
    });
    if(i===budget-1) {
      for(let j=0;j<actors.length;j++) actors[j]=Learner.load(actors[j].dump());
    }
  }
  results.push(Object.fromEntries(names.map((k,j)=>[k,[loss[j][0]/steps[0],
    (loss[j][0]+loss[j][1])/budget, loss[j][2]/steps[2]]])));
}
const summary={};
for(const k of names) {
  summary[k]=[0,1,2].map(i=>{
    const values=results.map(r=>r[k][i]);
    const mean=values.reduce((a,b)=>a+b)/N;
    const sd=Math.sqrt(values.reduce((a,x)=>a+(x-mean)**2,0)/(N-1));
    return {mean,sd};
  });
}
const time=process.cpuUsage(t0);
console.error({summary:JSON.stringify(summary),cpu:(time.user+time.system)/1e6});
console.log(JSON.stringify({budget,columns:["first448","allLearning","next512Frozen"],summary,results},null,2));
