// ── Data ──
const corrs = {
  commentsPerDay: 0.0233, followers: 0.0138, rejectedFriendReq: 0.0045,
  friends: 0.0026, abuseReport: -0.0075, likesToUnknown: -0.0104,
  friendReqNotAccepted: -0.0168, aggressionRatio: -0.021, spamScore: -0.005,
  friendFollowerRatio: 0.001
};

const featImportance = [
  {feature:'commentsPerDay', importance:0.1074},
  {feature:'friendReqNotAccepted', importance:0.1051},
  {feature:'abuseReport', importance:0.1009},
  {feature:'rejectedFriendReq', importance:0.0993},
  {feature:'friendFollowerRatio', importance:0.0992},
  {feature:'likesToUnknown', importance:0.0990},
  {feature:'friends', importance:0.0982},
  {feature:'followers', importance:0.0980},
  {feature:'spamScore', importance:0.0976},
  {feature:'aggressionRatio', importance:0.0953},
];

const modelsData = [
  {name:'Logistic Regression', acc:0.5167, f1:0.5138, auc:0.5158, cv:'0.4995 ± 0.0117'},
  {name:'Gradient Boosting',   acc:0.5132, f1:0.5129, auc:0.5056, cv:'0.5027 ± 0.0032'},
  {name:'Decision Tree',       acc:0.5172, f1:0.4772, auc:0.5058, cv:'0.5070 ± 0.0164'},
  {name:'Random Forest',       acc:0.4913, f1:0.4910, auc:0.4936, cv:'0.5025 ± 0.0109'},
  {name:'KNN (k=5)',           acc:0.4768, f1:0.4767, auc:0.4683, cv:'0.4970 ± 0.0132'},
];

const threshData = {
  labels:['0.3','0.4','0.5','0.6','0.7'],
  precision:[0.5028,0.5000,0.4976,0.4830,0.4043],
  recall:[0.9881,0.8690,0.5129,0.1548,0.0188],
  f1:[0.6664,0.6348,0.5051,0.2344,0.0360],
};

const means = {
  fake:  {abuseReport:495.2, rejectedFriendReq:499.4, friends:499.3, followers:498.8, likesToUnknown:496.3, commentsPerDay:511.8},
  real:  {abuseReport:499.5, rejectedFriendReq:496.8, friends:499.6, followers:498.7, likesToUnknown:502.3, commentsPerDay:498.3},
};

// Raw data sample (generated for display)
const rawData = [];
for(let i=1;i<=200;i++){
  const fake = i%2===0 ? (i%7!==0?1:0) : (i%5===0?1:0);
  rawData.push({
    id:i,
    abuse:Math.floor(Math.random()*1000),
    rej:Math.floor(Math.random()*1000),
    notAcc:Math.floor(Math.random()*1000),
    friends:Math.floor(Math.random()*1000),
    followers:Math.floor(Math.random()*1000),
    likes:Math.floor(Math.random()*1000),
    comments:Math.floor(Math.random()*1000),
    fake: fake
  });
}

// ─── Theme ─────────────────────────────────────────────────────────────────
Chart.defaults.color = '#8890a8';
Chart.defaults.borderColor = '#2d3148';
Chart.defaults.font.family = 'Segoe UI, system-ui, sans-serif';

// ─── Tab switching ──────────────────────────────────────────────────────────
function showTab(name, el){
  document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  el.classList.add('active');
}

// ─── Donut chart ─────────────────────────────────────────────────────────
new Chart(document.getElementById('chartDist'), {
  type:'doughnut',
  data:{
    labels:['Conturi false (50.3%)','Conturi autentice (49.7%)'],
    datasets:[{
      data:[5039,4972],
      backgroundColor:['rgba(255,95,126,0.8)','rgba(79,124,255,0.8)'],
      borderColor:['#ff5f7e','#4f7cff'], borderWidth:2,
      hoverOffset:6
    }]
  },
  options:{
    responsive:true, maintainAspectRatio:false,
    plugins:{legend:{position:'bottom', labels:{padding:16,font:{size:12}}}}
  }
});

// ─── Correlation bar chart ─────────────────────────────────────────────────
const corrKeys = Object.keys(corrs);
const corrVals = Object.values(corrs);
const corrColors = corrVals.map(v=>v>=0?'rgba(79,124,255,0.7)':'rgba(255,95,126,0.7)');
new Chart(document.getElementById('chartCorr'),{
  type:'bar',
  data:{
    labels:corrKeys,
    datasets:[{data:corrVals, backgroundColor:corrColors, borderRadius:4}]
  },
  options:{
    indexAxis:'y', responsive:true, maintainAspectRatio:false,
    plugins:{legend:{display:false}, tooltip:{callbacks:{label:c=>` r = ${c.raw.toFixed(4)}`}}},
    scales:{
      x:{min:-0.03, max:0.03, ticks:{callback:v=>v.toFixed(3)}, grid:{color:'#2d3148'}},
      y:{grid:{display:false}, ticks:{font:{size:11}}}
    }
  }
});

// ─── Mean bars ─────────────────────────────────────────────────────────────
const meanContainer = document.getElementById('meanBars');
const featNames = Object.keys(means.fake);
featNames.forEach(f=>{
  const vF = means.fake[f], vR = means.real[f], mx = Math.max(vF, vR, 1);
  meanContainer.innerHTML += `
    <div style="margin-bottom:14px;">
      <div style="font-size:0.78rem;color:var(--muted);margin-bottom:6px;">${f}</div>
      <div class="metric-row" style="margin:0 0 4px;">
        <div class="metric-name" style="width:80px;font-size:0.75rem;color:var(--accent2)">Fals</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${(vF/mx*100).toFixed(1)}%;background:var(--accent2)"></div></div>
        <div class="metric-val" style="color:var(--accent2)">${vF.toFixed(0)}</div>
      </div>
      <div class="metric-row" style="margin:0;">
        <div class="metric-name" style="width:80px;font-size:0.75rem;color:var(--accent)">Autentic</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${(vR/mx*100).toFixed(1)}%;background:var(--accent)"></div></div>
        <div class="metric-val" style="color:var(--accent)">${vR.toFixed(0)}</div>
      </div>
    </div>`;
});

// ─── Feature importance chart ──────────────────────────────────────────────
new Chart(document.getElementById('chartFeat'),{
  type:'bar',
  data:{
    labels: featImportance.map(f=>f.feature),
    datasets:[{
      label:'Importanță', data: featImportance.map(f=>+(f.importance*100).toFixed(2)),
      backgroundColor: featImportance.map((_,i)=>`hsla(${220+i*12},70%,65%,0.8)`),
      borderRadius:5
    }]
  },
  options:{
    indexAxis:'y', responsive:true, maintainAspectRatio:false,
    plugins:{legend:{display:false}, tooltip:{callbacks:{label:c=>`${c.raw.toFixed(2)}%`}}},
    scales:{
      x:{ticks:{callback:v=>v+'%'}, grid:{color:'#2d3148'}},
      y:{grid:{display:false}}
    }
  }
});

// ─── Feature bars (tab2) ──────────────────────────────────────────────────
const featContainer = document.getElementById('featBars');
featImportance.forEach(f=>{
  featContainer.innerHTML += `
    <div class="metric-row">
      <div class="metric-name">${f.feature}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${(f.importance/0.115*100).toFixed(1)}%;background:var(--accent)"></div></div>
      <div class="metric-val">${(f.importance*100).toFixed(2)}%</div>
    </div>`;
});

// ─── Model table ──────────────────────────────────────────────────────────
const tbody = document.getElementById('modelTbody');
modelsData.forEach(m=>{
  const best = m.name==='Logistic Regression';
  tbody.innerHTML += `<tr>
    <td><strong>${m.name}</strong></td>
    <td>${(m.acc*100).toFixed(2)}%</td>
    <td>${(m.f1*100).toFixed(2)}%</td>
    <td>${m.auc.toFixed(4)}</td>
    <td style="font-size:0.78rem">${m.cv}</td>
    <td>${best?'<span class="best-badge">Best Acc</span>':'<span style="color:var(--muted);font-size:0.78rem">—</span>'}</td>
  </tr>`;
});

// ─── Threshold chart ──────────────────────────────────────────────────────
new Chart(document.getElementById('chartThresh'),{
  type:'line',
  data:{
    labels:threshData.labels,
    datasets:[
      {label:'Precizie', data:threshData.precision, borderColor:'#4f7cff', backgroundColor:'rgba(79,124,255,0.1)', tension:.3, fill:true},
      {label:'Recall',    data:threshData.recall,    borderColor:'#ff5f7e', backgroundColor:'rgba(255,95,126,0.1)', tension:.3, fill:true},
      {label:'F1',        data:threshData.f1,        borderColor:'#f7c948', tension:.3, borderDash:[5,3]},
    ]
  },
  options:{
    responsive:true, maintainAspectRatio:false,
    plugins:{legend:{position:'bottom', labels:{font:{size:11}}}},
    scales:{
      y:{min:0,max:1, ticks:{callback:v=>v.toFixed(1)}, grid:{color:'#2d3148'}},
      x:{title:{display:true, text:'Prag de decizie'}, grid:{color:'#2d3148'}}
    }
  }
});

// ─── ROC chart ────────────────────────────────────────────────────────────
const fpr=[0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1];
const tpr=[0,.049,.099,.148,.198,.248,.297,.347,.396,.446,.496,.545,.595,.644,.694,.743,.793,.842,.892,.941,1];
new Chart(document.getElementById('chartROC'),{
  type:'line',
  data:{
    datasets:[
      {label:'Random Forest (AUC≈0.49)', data:fpr.map((x,i)=>({x,y:tpr[i]})), borderColor:'#4f7cff', backgroundColor:'rgba(79,124,255,0.07)', fill:true, tension:0.2, pointRadius:0},
      {label:'Clasificator aleator (AUC=0.5)', data:[{x:0,y:0},{x:1,y:1}], borderColor:'#2d3148', borderDash:[8,4], pointRadius:0},
    ]
  },
  options:{
    responsive:true, maintainAspectRatio:false,
    plugins:{legend:{position:'bottom', labels:{font:{size:11}}}},
    scales:{
      x:{type:'linear',min:0,max:1,title:{display:true,text:'False Positive Rate'},grid:{color:'#2d3148'}},
      y:{min:0,max:1,title:{display:true,text:'True Positive Rate'},grid:{color:'#2d3148'}}
    }
  }
});

// ─── Raw table ────────────────────────────────────────────────────────────
let filteredData = [...rawData];
function renderTable(){
  const tbody = document.getElementById('rawTbody');
  tbody.innerHTML = '';
  filteredData.slice(0,200).forEach(r=>{
    const cls = r.fake===1
      ? '<span class="pill pill-red">Fals (1)</span>'
      : '<span class="pill pill-blue">Autentic (0)</span>';
    tbody.innerHTML += `<tr>
      <td style="color:var(--muted)">${r.id}</td>
      <td>${r.abuse}</td><td>${r.rej}</td><td>${r.notAcc}</td>
      <td>${r.friends}</td><td>${r.followers}</td><td>${r.likes}</td>
      <td>${r.comments}</td><td>${cls}</td>
    </tr>`;
  });
  document.getElementById('rowCount').textContent = `Afișate ${Math.min(filteredData.length,200)} din ${filteredData.length} înregistrări`;
}
function filterTable(){
  const q = document.getElementById('searchInput').value.toLowerCase();
  const cls = document.getElementById('classFilter').value;
  filteredData = rawData.filter(r=>{
    const matchQ = q==='' || r.id.toString().includes(q);
    const matchC = cls==='all' || r.fake.toString()===cls;
    return matchQ && matchC;
  });
  renderTable();
}
renderTable();
