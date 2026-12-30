// The page owns simulated rows. Models can only call the two-read interface.
(() => {
  "use strict";
  const {Learner}=ActiveMemory;
  const $=id=>document.getElementById(id);
  const put=(id,text)=>{$(id).textContent=text};
  const fixed=n=>n.toFixed(4);
  const pct=n=>(n*100).toFixed(1)+"%";
  const context="new";
  let data, timer=null, sample=0;
  const maxFor=shift=>shift?384:3584;
  function create(seed,shift,save=null){
    const sim=SignalWorld.make(seed),limit=maxFor(shift);
    const initial=new Learner(8,4);
    for(let n=0;n<256;n++){
      const row=sim.row("source");
      if(shift&&!save)initial.observe(row);
    }
    const training=Array.from({length:limit},(_,i)=>sim.row(shift?(i<128?"near":"changed"):"other"));
    const monitor=Array.from({length:512},()=>sim.row(shift?"changed":"other"));
    const state={seed,shift,limit,training,monitor,
      models:save?save.states.map(s=>Learner.load(s)):[initial,Learner.load(initial.dump())],
      n:save?.n??0, history:save?.history??[],loss:save?.loss??[0,0]};
    return state;
  }

  function option(j,train) {
    const mode=data.shift ? (j?"direct":"adaptive") : (!j&&train?"probe":"local");
    return {context,mode};
  }
  function monitor(j){
    const model=data.models[j];
    const rules=[0,1,2,3].map(i=>model.plan(i,option(j,false)));
    let loss=0;
    for(let i=0;i<512;i++){
      const row=data.monitor[i],y=i%4,r=rules[y];
      const a=row[r.first], b=row[r.next[a]];
      loss+=(r.probs[2*a+b]-row[8+y])**2;
    }
    return loss/512;
  }
  function point(){
    const row=[data.n,monitor(0),monitor(1)];
    if(data.history.at(-1)?.[0]===data.n)data.history.pop();
    data.history.push(row);
  }
  function advance(steps){
    const target=Math.min(data.limit,data.n+steps);
    const interval=data.shift?8:112;
    while(data.n<target){
      const x=data.training[data.n], y=data.n%4;
      for(let j=0;j<2;j++){
        const m=data.models[j],ticket=m.ask(y,i=>x[i],option(j,true));
        data.loss[j]+=(x[8+y]-ticket.p)**2;
        if(!data.shift||!j)m.feedback(ticket,x[8+y]);
      }
      ++data.n;
      if(data.n%interval===0)point();
    }
    if(data.n===data.limit)pause();
    render();
  }
  function chart(){
    const {history,shift,limit}=data;
    const max=Math.max(shift?0.6:0.4,...history.flatMap(r=>r.slice(1)));
    const X=n=>46+n*457/limit,Y=l=>163-142*l/max;
    let s="";
    const line=(x,y,u,v,c,d="none")=>{
      s+='<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-dasharray="'+d+'"/>';
    };
    const label=(x,y,value,anchor="middle")=>{
      s+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+value+'</text>';
    };
    for(let i=0;i<=4;i++){
      const t=max*i/4;
      line(X(0),Y(t),X(limit),Y(t),"#d6dfdc"); label(38,Y(t)+4,t.toFixed(2),"end");
    }
    line(X(0),Y(0.25),X(limit),Y(0.25),"#7d948b","3 4");
    for(let i=0;i<=4;i++) label(X(i*limit/4),185,i*limit/4);
    if(shift){
      line(X(128),19,X(128),163,"#657c87","3 4"); label(X(128),13,"反转");
    }
    for(const j of [2,1]){
      const color=j===1?"#006c64":"#ac4c25";
      s+='<polyline points="'+history.map(r=>X(r[0])+','+Y(r[j])).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.8" stroke-linejoin="round" stroke-dasharray="'+(j===1?"none":"7 4")+'"/>';
      const last=history.at(-1);
      s+='<circle cx="'+X(last[0])+'" cy="'+Y(last[j])+'" r="'+(j===1?4:6)+'" fill="'+color+'"/>';
    }
    $("chart").innerHTML=s;
  }
  function showPlan(){
    const t=+$("goal").value, row=data.monitor[(sample%128)*4+t];
    const answer=data.models[0].ask(t,i=>row[i],option(0,false));
    const {tree:r,reads:[[i,x],[j,z]],p}=answer;
    put("first","先看信号 "+(i+1));
    $("branches").innerHTML=[0,1].map(a=>'<div class="tile '+(a===x?'live':'')+'"><small>若读到 '+a+'</small><b>再看信号 '+(1+r.next[a])+'</b>'+
      [0,1].map(b=>'<span class="'+(x===a&&z===b?'used':'')+'">'+b+'　→　'+pct(r.probs[2*a+b])+'</span>').join("")+'</div>').join("");
    put("sample","本题读到 "+x+" 和 "+z+"，预测目标 "+ "ABCD"[t]+" 为 1 的概率是 "+pct(p)+"。实际结果是 "+row[8+t]+"。");
    if(data.shift) {
      const w=data.models[0].belief(t,context).weights;
      put("trace","当前权重　沿用 "+pct(w[0])+"　反向 "+pct(w[1])+"　局部学习 "+pct(w[2])+"　无信息 "+pct(w[3]));
    } else {
      const times=data.models[0].belief(t,context).seen;
      put("trace","这个目标已收到 "+times+" 次反馈。28 种信号组合各看过 "+Math.floor(times/28)+" 次"+(times%28?"，其中 "+times%28+" 种多看一次。":"。"));
    }
  }
  function render(){
    const {shift,n,limit,loss}=data, [,a,b]=data.history.at(-1);
    put("seed","WORLD  /  "+data.seed);
    put("score",fixed(a)); put("ref",fixed(b));
    put("progress",n+" / "+limit+" 次反馈");
    $("bar").style.width=(100*n/limit)+"%";
    put("run",timer?"Ⅱ　暂停学习":n===limit?"✓　已学完":n?"▶　继续学习":"▶　开始自学");
    for(const key of ["step","end","run"])$(key).disabled=n===limit;
    if(shift) put("hint",n<=128?"两台模型都先学了 256 行旧记录。第 128 次反馈后，A 和 B 的正反方向将交换。图中一直用交换后的题目测量。":"规则已经反转。切换目标 A 和 C，比较旧规则在两个目标上的权重。");
    else put("hint", n===0?"两台模型都从空白开始。点击“开始自学”，看它们各自选出哪两个信号。":"实线轮流探索所有信号对，虚线一直采用当下最有把握的策略。上图把两者暂时冻结，在同一批 512 道新题上试答。");
    put("costs",n?"学习期间平均损失 "+fixed(loss[0]/n)+" / "+fixed(loss[1]/n)+"。把已学的 "+n+" 题和最后这 512 题一起算，分别是 "+fixed((loss[0]+512*a)/(n+512))+" / "+fixed((loss[1]+512*b)/(n+512))+"。":"每题两次读取、一次结果。学习过程和学完以后的代价分开统计。");
    chart();showPlan();
  }
  function pause(){clearInterval(timer);timer=null;}
  function start(shift,seed,save=null) {
    pause();
    const next=create(seed,shift,save);
    if(save){
      next.models.forEach((m,j)=>{
        if(m.d!==8||m.t!==4||m.n!==(shift?256:0))throw Error();
        for(let t=0;t<4;t++)if(m.belief(t,context).seen!==(shift&&j?0:Math.floor((next.n+3-t)/4)))throw Error();
      });
    }
    data=next;sample=0;put("message","");
    $("goal").value="0";
    $("blank").setAttribute("aria-pressed",String(!shift));
    $("shift").setAttribute("aria-pressed",String(shift));
    put("title",shift?"旧规律错了，能自己改回来吗？":"只问两次，能学会吗？");
    put("intro",shift?"它已经有了一套读数规则。现在悄悄反转其中两个目标，保留另外两个。每次预测之后，它能得到一次反馈。你可以观察它何时开始怀疑旧经验。":"八个信号里藏着四条规律。机器不知道答案，每题只能查看两个信号，先预测，再听一次反馈。看看它能不能学会第一眼看哪里，第二眼又该看哪里。");
    put("ours",shift?"根据反馈更新":"先探索再作答");
    put("theirs",shift?"直接沿用旧规则":"总用当前最佳");
    put("step",shift?"再学 32 题":"再学 448 题");
    put("how",shift?"用旧数据学到的是一棵两步决策树。新反馈改变四种解释的权重，也更新这次看到的两个信号与目标的关系。反向这个可能性由人事先提供。完全换线时，这种纠错可能失败。":"学习器只记录自己查过的信号对和后来收到的目标值。它枚举第一眼的选择，分别计算收到 0 和 1 时第二眼该看哪里。轮流探索的办法由人指定，具体选址和条件概率由记录学出。");
    put("readme","横轴是已收到的反馈数，纵轴是平均概率平方误差。图中的 512 道题反复用来展示进度，答案从不送进模型。"+(shift?"前 128 题按旧规律反馈，后 256 题按新规律反馈。":"实线学习时轮流查不同的组合，答题时才使用右边的策略。探索花掉的机会也算成本。")+"切换模式会重置本次训练。");
    point();render();
  }

  $("run").onclick=()=>{
    if(timer){pause();render();return;}
    timer=setInterval(()=>advance(data.shift?8:112),145);
    render();
  };
  $("step").onclick=()=>{pause();advance(data.shift?32:448);};
  $("end").onclick=()=>{pause();advance(data.limit);};
  $("world").onclick=()=>start(data.shift,data.seed+1);
  $("restart").onclick=()=>start(data.shift,data.seed);
  $("blank").onclick=()=>{if(data.shift)start(false,data.seed)};
  $("shift").onclick=()=>{if(!data.shift)start(true,data.seed)};
  $("goal").onchange=showPlan;
  $("try").onclick=()=>{sample=(sample+1)%128;showPlan()};
  $("save").onclick=()=>{
    pause();render();
    const {shift,seed,n,history,loss}=data;
    const body=JSON.stringify({version:"demo-1",shift,seed,n,history,loss,states:data.models.map(m=>m.dump())});
    const url=URL.createObjectURL(new Blob([body],{type:"application/json"}));
    const a=document.createElement("a"); a.href=url;
    a.download="memory-"+seed+"-"+(shift?"shift-":"discover-")+n+".json";
    a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);
    put("message","已生成本轮进度。");
  };
  $("restore").onclick=()=>{pause();render();$("file").click()};
  $("file").onchange=async e=>{
    const f=e.target.files[0]; if(!f)return;
    try{
      if(f.size>200000)throw Error();
      const raw=JSON.parse(await f.text());
      const {version,seed,shift,n,states,history,loss}=raw;
      if(version!=="demo-1" || typeof shift!=="boolean" ||
         !Number.isSafeInteger(seed) || seed<0 || seed>4294967295 ||
         !Number.isSafeInteger(n) || n<0 || n>maxFor(shift) ||
         !Array.isArray(states) || states.length!==2 ||
         !Array.isArray(history) || !history.length || history.length>50 ||
         !history.every((r,i)=>Array.isArray(r)&&r.length===3&&r[0]===i*(shift?8:112)&&
          r.slice(1).every(x=>Number.isFinite(x)&&x>=0&&x<=1)) ||
         history.at(-1)[0]!==n || !Array.isArray(loss) ||loss.length!==2 ||
         !loss.every(x=>Number.isFinite(x)&&x>=0&&x<=n))throw Error();
      start(shift,seed,raw);
      put("message","已恢复两台模型，可以继续学习。");
    }catch{put("message","进度格式不符，请使用本页导出的 JSON。");render()}
    e.target.value="";
  };
  start(false,4096);
})();
