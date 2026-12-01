"use strict";
const $ = id => document.getElementById(id);
const report = JSON.parse($("report-data").textContent);
const models = report.models;
const bins = report.labels;
const num = n => Number(n).toLocaleString("en-US");
const pct = (x,n) => n ? (100*x/n).toFixed(1)+"%" : "—";
const esc = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")
    .replaceAll('"',"&quot;");
const names = {llada21:"LLaDA 2.1 mini",gemma:"DiffusionGemma 26B"};
const paths = {native:"原生 B",flow_w2:"FlowBlock W2",uniform:"随机单块",all:"全部"};
const modes = {head_only:"仅头块",can_open:"可新开",resident:"已有后块可算",parked:"后块暂停"};
const stages = {cold:"冷态",warm:"暖态",debt:"还债",eos_debt:"EOS 还债",
    post_edit:"原生 post-edit",verify:"验证",rebuild:"新 epoch 重建"};
const pathOrder = ["native","flow_w2","uniform"];
const qs = B => [B/8,B/4,B/2,B,2*B];
const colors = ["#526985","#80558f","#166b85","#08775b","#af4e23"];
const stateColors = ["#08775b","#3e65a2","#9c4d27"];
const traceNames = {native:"原生整块 B",dual:"FlowBlock W2：实际开块与双块执行",
    partial:"随机预算：同块 U 分多步下降",extension:"新增题见证：随机预算逐步建 KV"};
const table = (headers, rows) => `<div class="data-table"><table><thead><tr>`+
    headers.map(h=>`<th scope="col">${h}</th>`).join("")+`</tr></thead><tbody>`+
    rows.map(row=>"<tr>"+row.map(c=>`<td>${c}</td>`).join("")+"</tr>").join("")+"</tbody></table></div>";
const sumField = (rows,k) => rows.reduce((acc,r)=>acc+(r[k]||0),0);
const nstate = (m,c,p) => m.counts.find(z=>z[0]===c&&z[1]===p);
const gateRows = (m,c,p) => m.gates.filter(z=>z[0]===c&&z[1]===p).map(z=>z[3]);
const svg = (label,w,h,body) => `<svg class="chart" role="img" aria-label="${esc(label)}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
const txt = (x,y,s,anchor="middle",cls="svg-label",more="") =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}" ${more}>${esc(s)}</text>`;
const line = (x1,y1,x2,y2,cls="svg-grid",extra="") =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}" ${extra}/>`;
const rect = (x,y,w,h,fill,ink="#dbe5e5",title="") =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${ink}">${title?`<title>${esc(title)}</title>`:""}</rect>`;
const swatches = (labels,palette) => `<div class="legend">${labels.map((l,i)=>
    `<span><i class="dot" style="background:${palette[i]}"></i>${l}</span>`).join("")}</div>`;
function tint(x, target=[16,107,93]) {
    const t=Math.max(0,Math.min(1,x));
    return "rgb("+target.map(v=>Math.round(243*(1-t)+v*t)).join(",")+")";
}
function stat(title,value) {return `<div class="stat"><strong>${value}</strong><span>${title}</span></div>`;}
const total = field => models.reduce((v,m)=>v+m.totals["extension90/"+field]+m.totals["frozen90/"+field],0);
$("overview").innerHTML = stat("每模型题目 · 原 90 + 新 90","180")+
    stat("两模型母路径",num(total("paths")))+stat("结算后状态锚点",num(total("states")))+
    stat("合法预算探针",num(total("arms")));

function heatmap(model, rows, view, metric, max) {
    const [xname,yname]=view;
    const lookup = new Map(rows.map(r=>[`${r[3]},${r[4]}`,r]));
    const x=58,y=18,s=24, maxLog=Math.log1p(max), w=327,h=329;
    let g="";
    for(let a=0;a<10;a++) for(let b=0;b<10;b++){
        const r=lookup.get(`${a},${b}`);
        const n=r?(metric==="n"?r[5]:r[6]):0;
        const strength=n?0.12+0.88*Math.log1p(n)/maxLog:0;
        g+=rect(x+s*a,y+s*(9-b),s,s,n?tint(strength):"#fff","#dce6e6",
            `${xname}/B ${bins[a]} · ${yname}/B ${bins[b]}：${r?`${num(r[5])} 锚点 / ${num(r[6])} 题`:"未观测"}`);
        if(n) g+=txt(x+s*(a+.5),y+s*(9-b+.64),n,"middle","svg-label",
            `style="font-size:${n>999?8:10}px;fill:${strength>.64?"white":"#203d38"};pointer-events:none"`);
    }
    for(let j=0;j<10;j++){
        g+=txt(x-5,y+s*(9-j+.65),bins[j],"end");
        const a=x+s*(j+.55), b=y+10*s+14;
        g+=txt(a,b,bins[j],"end","svg-label",`transform="rotate(-50 ${a} ${b})"`);
    }
    g+=txt(x+5*s,315,`${xname} / B`,"middle","svg-axis")+
        txt(11,y+5*s,`${yname} / B`,"middle","svg-axis",`transform="rotate(-90 11 ${y+5*s})"`);
    return svg(`${names[model.model]} ${view} 二维状态分布，格内为${metric==="n"?"状态锚点数":"不同题数"}`,w,h,g);
}
function drawCoverage(){
    const c=$("cohort").value,p=$("path").value,metric=$("densitymetric").value;
    $("coverage-figs").innerHTML=models.map(m=>{
        const pool=m.density.filter(r=>r[0]===c&&r[1]===p);
        const max=Math.max(1,...pool.map(r=>r[metric==="n"?5:6]));
        const count=nstate(m,c,p);
        const modelCopy=`新增队列贡献 ${num(m.new_cells)} 个原 90 未见的精确状态组合（含有效长度、头/后块 M/U/D 及后块状态）。`;
        return `<article class="model"><h3>${names[m.model]} <small>B=${m.B}</small></h3>`+
            `<p class="muted">${num(count[2])} 个锚点，来自 ${count[3]} 道题。${c==="all"&&p==="all"?modelCopy:""} 三图共用对数色阶，最大值 ${num(max)}。</p>`+
            `<div class="chart-grid">${Object.entries({MU:"未解量 × 冷 KV",UD:"冷 KV × 写回债",MD:"未解量 × 写回债"})
              .map(([k,caption])=>`<figure class="panel"><h4>${k} · ${caption}</h4>${heatmap(m,pool.filter(r=>r[2]===k),k,metric,max)}</figure>`).join("")}</div></article>`;
    }).join("");
}

function gateChart(m,c,key,label,col) {
    const values = new Map(m.gates.filter(r=>r[0]===c).map(r=>[`${r[1]},${r[2]}`,r[3]]));
    const s=27,x=52,y=11,h=147,w=337;
    let g="";
    pathOrder.forEach((p,j)=>{
        const yy=y+j*s;
        g+=txt(x-4,yy+s*.65,p==="uniform"?"随机":p==="flow_w2"?"W2":"原生","end");
        for(let i=0;i<10;i++){
            const r=values.get(`${p},${i}`), n=r?(r[key]||0):null;
            const ratio=r?n/r.n:0;
            const color=r?tint(Math.sqrt(ratio),col):"#fff";
            g+=rect(x+s*i,yy,s,s,color,r?"#dce6e6":"#edf0f0",
                `${paths[p]} · M/B ${bins[i]}：${r?`${n}/${r.n} (${pct(n,r.n)})`:"无锚点"}`);
            if(r) g+=txt(x+s*(i+.5),yy+s*.65,n,"middle","svg-label",
                `style="fill:${ratio>.4?"white":"#294647"};pointer-events:none"`);
        }
    });
    for(let i=0;i<10;i++){
        const xx=x+s*(i+.55),yy=y+3*s+13;
        g+=txt(xx,yy,bins[i],"end","svg-label",`transform="rotate(-52 ${xx} ${yy})"`);
    }
    g+=txt(x+5*s,145,"M / B","middle","svg-axis");
    return `<div><h4>${label}</h4>${svg(`${names[m.model]} · ${label}`,w,h,g)}</div>`;
}
function motherChart(rs) {
    const n=sumField(rs,"n"), two=sumField(rs,"actual_joint"), one=n-two;
    const early=sumField(rs,"overlap_open"), replace=sumField(rs,"replacement_open");
    const width=285, x=15, w2=width*two/n;
    const g=txt(x,14,`单有效块 ${num(one)}（${pct(one,n)}）`,"start","svg-axis")+
        rect(x,23,width-w2,19,"#d3dedb","none",`单有效块 ${num(one)} / ${num(n)}`)+
        rect(x+width-w2,23,w2,19,"#365d80","none",`双有效块 ${num(two)} / ${num(n)}`)+
        txt(x,58,`双有效块 ${num(two)}（${pct(two,n)}）`,"start","svg-axis")+
        txt(x,87,`提前加后块 ${num(early)} 次`,"start","svg-axis")+
        txt(x,107,`补新头块 ${num(replace)} 次`,"start","svg-axis")+
        txt(x,131,`W2 非终止母决策 n=${num(n)}`,"start");
    return `<div><h4>③ W2 实际执行与开块</h4>${svg("W2 的有效块数比例与两种开块事件数",337,147,g)}</div>`;
}
function drawGate(){
    const c=$("gatecohort").value;
    $("gate-figs").innerHTML=models.map(m=>{
        const both=gateRows(m,c,"all");
        const n=sumField(both,"n"), plus=sumField(both,"can_open")+sumField(both,"resident");
        const tally=[...pathOrder,"all"].map(p=>{
            const rs=gateRows(m,c,p), f=k=>sumField(rs,k);
            const legal=f("can_open")+f("resident"), distinct=m.legal_qs.find(r=>r[0]===c&&r[1]===p)[2];
            return [paths[p],num(f("n")),num(f("can_open")),num(f("resident")),
                    `${num(legal)} (${pct(legal,f("n"))})`,distinct,num(f("overlap_open")),num(f("replacement_open")),num(f("actual_joint"))];
        });
        const x=sumField(both,"higher"),y=sumField(both,"same"),z=sumField(both,"lower");
        return `<article class="model"><h3>${names[m.model]} <small>Q=${2*m.B}</small></h3>`+
            `<p class="facts"><strong>${num(plus)}/${num(n)}（${pct(plus,n)}）</strong>合法。仅用这些同状态配对，2B 相比 B 的 M2T 为 ${num(x)} 增 / ${num(y)} 平 / ${num(z)} 降；总量 ${num(sumField(both,"m2t_B_legal"))} → ${num(sumField(both,"m2t_2B"))}。这些不是最终交付。</p>`+
            `<figure class="panel"><div class="gatechart">`+
            gateChart(m,c,"can_open","① 可新开",[21,112,96])+
            gateChart(m,c,"resident","② 后块可算",[50,94,151])+
            motherChart(gateRows(m,c,"flow_w2"))+
            `</div></figure>`+table(["母路径","锚点","可新开","后块可算","合法 2B","涉及题数","提前加后块","补新头块","实际双块轮"],tally)+`</article>`;
    }).join("");
}

const optFmt = x => x==null?"—":x;
function lineChart({label,axis,values,labels,w=700,H=185,max,palette,selected=null,boundaries=[],interactive=false,highlight=[]}){
    const left=42,right=15,top=11,bottom=38;
    const iw=w-left-right, ih=H-top-bottom;
    const x=i=>left+(labels.length===1?iw/2:i*iw/(labels.length-1));
    const y=v=>top+ih*(1-v/max);
    let body="";
    for(let i=0;i<=4;i++){
        const v=max*i/4; body+=line(left,y(v),w-right,y(v),i?"svg-grid":"svg-baseline")+
            txt(left-5,y(v)+4,Number.isInteger(v)?v:v.toFixed(1),"end");
    }
    if(axis) body+=txt(10,top+ih/2,axis,"middle","svg-axis",`transform="rotate(-90 10 ${top+ih/2})"`);
    for(const i of boundaries){
        const z=(x(i-1)+x(i))/2;
        body+=line(z,top,z,top+ih,"",`stroke="#56666a" stroke-dasharray="4 4" stroke-width="1.2"`)+
              txt(z-4,top+9,"晋升","end");
    }
    if(selected!==null) body+=line(x(selected),top,x(selected),top+ih,"stepmark");
    for(const [i,v] of values.entries()){
        let start=false, d="";
        for(let j=0;j<v.length;j++){
            if(v[j]==null){start=false;continue;}
            d+=`${start?"L":"M"}${x(j)} ${y(v[j])} `;
            start=true;
        }
        let extra=i===4?"stroke-dasharray=\"5 3\"":"";
        body+=`<path d="${d}" fill="none" stroke="${palette[i]}" stroke-width="2" ${extra}/>`;
        v.forEach((p,j)=>{
            if(p==null)return;
            const dot = `<circle cx="${x(j)}" cy="${y(p)}" r="${highlight.includes(j)&&i===4?4.3:2.7}" fill="${palette[i]}" stroke="#fff" stroke-width=".65"><title>${esc(`${labels[j]}：${p}`)}</title></circle>`;
            body+=dot;
        });
    }
    labels.forEach((l,i)=>{
        body+=txt(x(i),H-18,l,"middle","svg-label",`style="font-size:${labels.length>17?8.5:10}px"`);
        if(interactive){
            const half=labels.length>1?iw/(labels.length-1)/2:iw/2;
            body+=`<rect class="step-hit" data-step="${i}" x="${Math.max(left-10,x(i)-half)}" y="${top}" width="${Math.min(w-right+10,x(i)+half)-Math.max(left-10,x(i)-half)}" height="${ih+11}"><title>决策 ${esc(l)}</title></rect>`;
        }
    });
    return svg(label,w,H,body);
}

function traceCaption(m,t) {
    const first=t.rows[0][1], head=t.rows.filter(r=>r[1]===first);
    const u=head.map(r=>r[2][2]);
    if(t.name==="dual"){
        const opened=t.rows.filter(r=>r[6][6]==="overlap").map(r=>r[0]);
        const joint=t.rows.filter(r=>r[6][3]).map(r=>r[0]);
        return `提前加后块见决策 ${opened.join("、")} 的结算快照；${joint.length} 个到达快照的母决策确实执行过双块。虚线只是下一轮合法的 2B 探针，不是母路径执行轨迹。`;
    }
    if(t.name==="native"){
        const ending=head.at(-1)[2];
        return `母路径始终使用原生 B，但同一快照的常规探针不等于原生动作。该块的 M 从 ${head[0][2][1]} 到 ${ending[1]}；观察所得 U 依照真实缓存语义，不设定“整块调用后 U 必为零”。`;
    }
    const upto=u.indexOf(0);
    return `同一头块 U 从 ${u.slice(0,upto+1).join(" → ")}${t.truncated?"；图截取前 22 个连续锚点":""}。2B 若合法仍会被探测，但随机母路径从未真正选它。`;
}

function drawTrace(m,t,id){
    const parent=$(id), budgets=qs(m.B), rr=t.rows, labels=rr.map(r=>r[0]);
    const bound=rr.map((a,i)=>i&&a[1]!==rr[i-1][1]?i:null).filter(x=>x!==null);
    const peaks=Math.max(...rr.flatMap(r=>r[7].map(q=>q[0])));
    const unit=m.B/4;
    const max=Math.max(unit,Math.ceil(peaks/unit)*unit);
    const official=t.cohort==="frozen90"?"原 90":"新增 90";
    const shade=rr.flatMap((r,i)=>r[7].length===5?[i]:[]);
    const admission=f=>({overlap:"提前加后块",replace:"补新头块"})[f[6]];
    parent.innerHTML=`<h3>${traceNames[t.name]}</h3><p class="muted">题 ${t.question} · ${esc(t.dataset)} · ${official} · 物理头块起始行 ${rr[0][1]}${bound.length?"，随后晋升到 "+rr[bound[0]][1]:""} · 母请求终点 ${t.reason==="eos"?"EOS":"长度上限"}</p><p>${traceCaption(m,t)}</p>`+
        `<div class="trace-grid"><div class="trace-left">`+
        `<figure class="panel"><h4>预算扫描随决策演化 · 当步 M2T</h4>${swatches(budgets.map(q=>`Q${q}`),colors)}<div class="trace-scroll" data-chart="m2t"></div><figcaption>横轴为归档决策序号，纵轴为下一决策 M2T 个数；2B 为虚线。</figcaption></figure>`+
        `<figure class="panel"><h4>同一状态的头块计数 · M / U / D</h4>${swatches(["M 未解","U 未建 KV","D 待刷新"],stateColors)}<div class="trace-scroll" data-chart="state"></div></figure>`+
        `</div><div class="trace-right"><figure class="panel"><h4>选中状态 · Q–M2T 响应</h4>`+
        `<label class="step-control">决策 <input type="range" min="0" max="${rr.length-1}" value="0" aria-label="选择归档决策"><output></output></label>`+
        `<div class="statline"></div><div data-chart="slice"></div><div data-bills></div><figcaption>“实付 Q”是 decoder 投影行；F 是该探针实际生成调用。预测列只在整题留出的示例上显示。</figcaption></figure></div></div>`+
        `<details><summary>逐步原始数字 · ${rr.length} 个锚点</summary><div data-raw></div></details>`;
    const range=parent.querySelector("input");
    const choose=i=>{
        range.value=i; update(i);
    };
    function plot(key,arg,i){
        const holder=parent.querySelector(`[data-chart="${key}"]`);
        const scroll=holder.scrollLeft;
        holder.innerHTML=lineChart({...arg,selected:i,labels,boundaries:bound,interactive:true});
        holder.scrollLeft=scroll;
        holder.querySelectorAll("[data-step]").forEach(el=>el.addEventListener("click",()=>choose(+el.dataset.step)));
    }
    function update(i) {
        const r=rr[i],h=r[2], tail=r[3], v=t.predictions[i], mf=r[6];
        parent.querySelector("output").textContent=r[0];
        parent.querySelector(".statline").textContent=
           `M/U/D = ${h.slice(1).join("/")} · ${stages[r[5]]} · ${modes[r[4]]}`+
           (tail?`（后块 ${tail.slice(2).join("/")}）`:"");
        const ys=budgets.map((_,j)=>rr.map(z=>z[7][j]?.[0]));
        plot("m2t",{label:"各预算 M2T 随实际决策变化",axis:"M2T",values:ys,max,palette:colors,highlight:shade},i);
        plot("state",{label:"头块 M U D 随决策变化",axis:"位置数",values:[1,2,3].map(j=>rr.map(z=>z[2][j])),max:m.B,palette:stateColors,H:151},i);
        const prediction=budgets.map((_,j)=>v?.[j] ? +v[j].pred.toFixed(3) : null);
        const ss=Math.max(unit,Math.ceil(Math.max(max,...prediction.filter(n=>n!=null))/unit)*unit);
        parent.querySelector('[data-chart="slice"]').innerHTML=
            swatches(v?["实测","留出预测"]:["实测"],["#08775b","#ad591f"])+
            lineChart({label:`决策 ${r[0]} 的合法预算响应`,axis:"M2T",labels:budgets,
                values:[budgets.map((_,j)=>r[7][j]?.[0]),...(v?[prediction]:[])],
                palette:["#08775b","#ad591f"],w:360,H:167,max:ss});
        parent.querySelector("[data-bills]").innerHTML=table(
            ["Q","M2T","实付 Q","F","交付",...(v?["预测 / 支持"]:[])],
            budgets.map((q,j)=>{
                const a=r[7][j], p=v?.[j];
                const fitTip=p?`${p.level}：局部 ${p.near} 题，n_eff=${p.ess}，全池 ${p.parent} 题；ΔP10–P90 ${p.scatter?.join(" 至 ")??"NA"}；预测 F ${p.pred_f.toFixed(3)}`:"该档无训练观测";
                return [q,...(a?[a[0],a[3],a[1]+a[2],optFmt(a[4])]:["不合法","—","—","—"]),
                    ...(v?[p?`<span title="${esc(fitTip)}">${prediction[j]} / ${p.level}${p.near?` · ${p.near}题`:""}</span>`:a?"NA":"—"]:[])];
            }))+
            `<p class="note">到达本快照的母决策：${t.path==="native"?`原生 Q${m.B}`:t.path==="uniform"?`给 Q${mf[0]}`:mf[3]?"真实双块":"单有效块"}，decoder ${mf[1]} F / ${mf[2]} 行${admission(mf)?"；结算后"+admission(mf):""}。</p>`;
    }
    parent.querySelector("[data-raw]").innerHTML=table(
        ["决策","头块起点","有效行","头块 M/U/D","后块 M/U/D","档位状态","到达母决策","母 decoder F/Q","母 M2T",...budgets.map(q=>`Q${q} M2T`)],
        rr.map(r=>{const f=r[6];return [r[0],r[1],r[2][0],r[2].slice(1).join("/"),r[3]?.slice(2).join("/")??"—",
            modes[r[4]],(t.path==="native"?`原生 ${m.B}`:t.path==="uniform"?`Q${f[0]}`:f[3]?"双块":"单块")+(admission(f)?` · ${admission(f)}`:""),
            `${f[1]}/${f[2]}`,optFmt(f[5]),...budgets.map((_,j)=>optFmt(r[7][j]?.[0]))];}));
    range.oninput=()=>update(+range.value);
    const firstJoint=rr.findIndex(r=>r[7].length===5), maxStage=rr.findIndex(r=>r[7].some(a=>a[0]===peaks));
    choose(t.name==="dual"&&firstJoint>=0?firstJoint:t.name==="native"?maxStage:Math.min(2,rr.length-1));
}
$("trace-list").innerHTML=models.map((m,i)=>`<article><h3>${names[m.model]} <small>物理块 B=${m.B}</small></h3>`+
    m.traces.map((_,j)=>`<article class="trace" id="tr-${i}-${j}"></article>`).join("")+`</article>`).join("");
models.forEach((m,i)=>m.traces.forEach((t,j)=>drawTrace(m,t,`tr-${i}-${j}`)));

function fitTable(m,group){
    const budgets=qs(m.B);
    return table(["Q","留出锚点 / 题","训练题数","精确命中","近邻 / 全池 / NA",
        "M2T MAE：新版 / 仅全池","Δ 对 B MAE：新版 / 仅全池","F MAE"],
        m.scores.filter(v=>v.group===group).map(v=>[budgets[v.j],`${num(v.observed)} / ${v.questions}`,v.training_questions,pct(v.exact||0,v.observed),
            ["近邻","全池","NA"].map(k=>num(v[k]||0)).join(" / "),
            v.mae.slice(0,2).map(optFmt).join(" / "),v.j===3?"参考档":v.mae.slice(2,4).map(optFmt).join(" / "),optFmt(v.mae[4])]));
}
$("fit-tables").innerHTML=models.map(m=>{
    const common=m.scores.filter(v=>v.group==="all").map(v=>[
        qs(m.B)[v.j],`${num(v.common.n)} / ${v.common.questions}`,
        [v.common.mae[1],v.common.mae[0]].map(optFmt).join(" → "),
        v.j===3?"参考档":[v.common.mae[3],v.common.mae[2]].map(optFmt).join(" → ")]);
    return `<article><h3>${names[m.model]}</h3>`+
        table(["Q","新旧共同预测锚点 / 题","M2T MAE：旧 → 新","Δ 对 B MAE：旧 → 新"],common)+
        `<details><summary>新版全部留出成绩与覆盖率</summary>${fitTable(m,"all")}</details>`+
        [...new Set(m.scores.map(v=>v.group))].filter(g=>g!=="all").map(g=>
           `<details><summary>${esc(g.toUpperCase())} 子集</summary>${fitTable(m,g)}</details>`).join("")+`</article>`;
}).join("");
$("missing2b").innerHTML=table(["模型","新版已预测且无精确匹配 / 题","其中新旧都可预测","2B M2T MAE：旧 → 新","2B−B MAE：旧 → 新"],
    models.map(m=>{
        const s=m.scores.find(x=>x.group==="all"&&x.j===4);
        const c=s.common_nonexact;
        return [names[m.model],`${num(s.observed-(s.NA||0)-(s.exact||0))} / ${s.nonexact_questions}`,
            `${num(c.n)} / ${c.questions}`, [c.mae[1],c.mae[0]].map(optFmt).join(" → "),
            [c.mae[3],c.mae[2]].map(optFmt).join(" → ")];
    }));

$("provenance").innerHTML=table(["模型 · 语料","母路径","状态锚点","探针"],
    models.flatMap(m=>["frozen90","extension90"].map((c,i)=>[
        names[m.model]+(i?" · 新 90":" · 原 90"),
        ...["paths","states","arms"].map(k=>num(m.totals[c+"/"+k]))])))+
    models.map(m=>`<p class="note"><strong>${names[m.model]}</strong> · 180 题索引 SHA-256 <code>${m.index_sha256}</code></p>`).join("");
["cohort","path","densitymetric"].forEach(k=>$(k).addEventListener("change",drawCoverage));
$("gatecohort").addEventListener("change",drawGate);
drawCoverage();
drawGate();
