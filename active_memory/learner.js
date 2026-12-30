// Each completed record trains all outputs. No access to the simulator or to files.
(function () {
  "use strict";
  const PRIOR = [0.68, 0.04, 0.23, 0.05]; // shared, reversed, local, uninformative
  const MODES = ["adaptive", "fixed", "greedy", "direct", "sign", "local", "coin", "probe"];
  const check = (ok, msg) => { if (!ok) throw new Error(msg); };
  const bit = x => { check(x === 0 || x === 1, "Expected a binary observation"); return x; };
  const index = (x, n) => Number.isInteger(x) && x >= 0 && x < n;
  const seq = n => Array.from({length:n}, (_, i)=>i);
  const minIndex = values => values.reduce((j, x, i) => x < values[j] - 1e-14 ? i : j, 0);
  const dot = (x,y) => x.reduce((s,v,i)=>s+v*y[i],0);

  // A bank stores one 2 x 2 x 2 contingency table per unordered pair and target.
  // Only the two acquired bits and the eventual outcome may enter a local table.
  class Learner {
    #pending = new WeakMap();
    #base;
    #state = new Map();
    #epoch = 0;
    #busy = false;
    constructor(inputs, targets) {
      check(index(inputs, 65) && inputs >= 2 && index(targets, 33) && targets > 0, "Invalid shape");
      this.d = inputs;
      this.t = targets;
      this.n = 0;
      this.stride = 4 * inputs * (inputs - 1);
      this.#base = new Float64Array(this.stride * targets);
    }

    #offset(y,i,j,a,b) {
      if (i > j) return this.#offset(y,j,i,b,a);
      return y*this.stride + 8*(j*(j-1)/2+i) + 4*a+2*b;
    }

    observe(row) {
      check(!this.#busy && Array.isArray(row) && row.length === this.d+this.t, "Invalid row");
      const x = Array.from(row, bit);
      for (let i = 0; i < this.d; ++i) for (let j = 0; j < i; ++j) {
        const k = this.#offset(0,j,i,x[j],x[i]);
        for (let y = 0; y < this.t; ++y) ++this.#base[k+y*this.stride+x[this.d+y]];
      }
      ++this.n;
      ++this.#epoch;
      return this;
    }

    #session(context, y) {
      if (context == null) return null;
      check(typeof context === "string" && context.length > 0 && context.length <= 80, "Invalid context");
      const key = JSON.stringify([context,y]);
      return this.#state.get(key) || {key, weights:[...PRIOR], counts:{}, seen:0};
    }

    belief(target, context) {
      check(index(target,this.t) && context != null, "Invalid target or context");
      const m = this.#session(context,target);
      return {weights:[...m.weights], seen:m.seen};
    }

    #branch(y,i,j,a,b,m) {
      const k=this.#offset(y,i,j,a,b);
      const left=this.#base[k]+1, right=this.#base[k+1]+1;
      const q=right/(left+right);
      const [no,yes]=m?.counts[k] || [0,0];
      const values=[q, 1-q, (yes+1)/(no+yes+2), 0.5];
      return {k, values, mass:(left+right)/(this.n+8)};
    }

    // For each root i and reply a, sum the expected Brier loss over the two
    // possible replies to j. Minimize over j BEFORE summing over a.
    plan(target, {context=null, mode="adaptive", pair=null}={}) {
      check(index(target,this.t) && MODES.includes(mode), "Invalid target or method");
      const m=this.#session(context,target);
      if(mode==="probe"){
        check(m, "Probe requires a context");
        // Count prior attempts, not successes. Break ties by pair index.
        let best=Infinity, first, second;
        if(pair!==null) {
          check(Array.isArray(pair) && pair.length===2 && pair[0]!==pair[1] && pair.every(i=>index(i,this.d)), "Invalid probe pair");
          [first,second]=pair;
        } else for(let i=0;i<this.d;i++) for(let j=i+1;j<this.d;j++) {
          let total=0;
          for(let a=0;a<2;a++) for(let b=0;b<2;b++){
            const [no,yes]=m.counts[this.#offset(target,i,j,a,b)] || [0,0];
            total+=no+yes;
          }
          if(total<best) { best=total; first=i; second=j; }
        }
        const probs=[0,1,2,3].map(x=>this.#branch(target,first,second,x>>1,x%2,m).values[2]);
        return {first,next:[second,second],probs,risk:null};
      }
      const w=!m || mode==="direct" ? [1,0,0,0] :
        mode==="local" ? [0,0,1,0] : mode==="coin" ? [0,0,0,1] :
        mode==="sign" ? [m.weights[0]/(m.weights[0]+m.weights[1]),
                         m.weights[1]/(m.weights[0]+m.weights[1]),0,0] : m.weights;
      const roots=seq(this.d);
      const candidates=roots.map(first=>{
        const pairs=roots.map(j=>{
          if (j===first) return null;
          const loss=[0,0], probs=[], one=[0,0], mass=[0,0];
          for(let a=0; a<2; ++a) for(let b=0; b<2; ++b){
            const leaf=this.#branch(target,first,j,a,b,m);
            const p=dot(w,leaf.values);
            probs.push(p);
            mass[a]+=leaf.mass;
            one[a]+=leaf.mass*p;
            loss[a]+=leaf.mass*p*(1-p);
          }
          const immediate=one.reduce((s,v,a)=>s+v*(1-v/mass[a]),0);
          return {loss, probs, immediate};
        });
        const best=minIndex(pairs.map(r=>r ? r.loss[0]+r.loss[1] : Infinity));
        const next=[0,1].map(a=>mode==="fixed" ? best :
          minIndex(pairs.map(r=>r ? r.loss[a] : Infinity)));
        const [u,v]=next.map(j=>pairs[j]);
        return {first,next,probs:[...u.probs.slice(0,2), ...v.probs.slice(2)],
          risk:u.loss[0]+v.loss[1], immediate:pairs[best].immediate};
      });
      return candidates[minIndex(candidates.map(c=>mode==="greedy" ? c.immediate : c.risk))];
    }

    ask(target, read, options={}) {
      check(!this.#busy, "Nested query");
      const {context=null,mode="adaptive"}=options;
      const tree=this.plan(target,{context,mode,pair:options.pair});
      const m=this.#session(context,target);
      this.#busy=true;
      try {
        const i=tree.first, a=bit(read(i));
        const j=tree.next[a], b=bit(read(j));
        const reply={p:tree.probs[2*a+b], reads:[[i,a],[j,b]], tree};
        if(m){
          const {values,k}=this.#branch(target,i,j,a,b,m);
          this.#pending.set(reply,{m,values,k,epoch:this.#epoch});
        }
        return reply;
      } finally { this.#busy=false; }
    }

    feedback(reply, outcome) {
      bit(outcome);
      const item=this.#pending.get(reply);
      check(!this.#busy && item && item.epoch===this.#epoch,
            "Need a current, unused reply with a context");
      const {m,values,k}=item;
      const likelihoods=values.map((p,i)=>m.weights[i]*(outcome ? p : 1-p));
      const z=likelihoods.reduce((s,v)=>s+v,0);
      // A small fixed restart probability keeps an explanation recoverable.
      m.weights=likelihoods.map((v,i)=>0.99*v/z+0.01*PRIOR[i]);
      if(!m.counts[k]) m.counts[k]=[0,0];
      ++m.counts[k][outcome];
      ++m.seen;
      this.#state.set(m.key,m);
      this.#pending.delete(reply);
      ++this.#epoch;
      return this;
    }

    // Checkpoints describe completed events. Pending replies must be reacquired.
    dump() {
      return JSON.stringify({version:1,inputs:this.d,targets:this.t,n:this.n,
        tables:Array.from(this.#base),contexts:Array.from(this.#state.values())});
    }

    static load(text) {
      const x=JSON.parse(text);
      const model=new Learner(x.inputs,x.targets);
      const count=n=>Number.isSafeInteger(n) && n>=0 && n<1e12;
      check(x.version===1 && count(x.n) && Array.isArray(x.tables) &&
        x.tables.length===model.#base.length && x.tables.every(count) &&
        Array.isArray(x.contexts), "Invalid checkpoint");
      for(let k=0;k<x.tables.length;k+=8){
        check(x.tables.slice(k,k+8).reduce((s,v)=>s+v,0)===x.n, "Inconsistent archive");
      }
      model.n=x.n;
      model.#base.set(x.tables);
      for(const m of x.contexts) {
        const [name,y]=JSON.parse(m.key);
        check(name!=null && index(y,model.t) && model.#session(name,y).key===m.key &&
          !model.#state.has(m.key) && count(m.seen) && Array.isArray(m.weights) &&
          m.weights.length===4 && m.weights.every(v=>Number.isFinite(v) && v>=1e-8) &&
          Math.abs(m.weights.reduce((a,b)=>a+b)-1)<1e-10, "Invalid belief");
        let total=0;
        const counts={};
        for(const [k,ns] of Object.entries(m.counts)) {
          check(String(+k)===k && index(+k-y*model.stride, model.stride) && +k%2===0 &&
            Array.isArray(ns) && ns.length===2 && ns.every(count), "Invalid local table");
          counts[k]=ns;
          total+=ns[0]+ns[1];
        }
        check(total===m.seen, "Inconsistent feedback count");
        model.#state.set(m.key,{key:m.key,weights:m.weights,counts,seen:m.seen});
      }
      return model;
    }
  }
  const api=Object.freeze({Learner});
  if(typeof module!=="undefined" && module.exports) module.exports=api;
  else globalThis.ActiveMemory=api;
})();
