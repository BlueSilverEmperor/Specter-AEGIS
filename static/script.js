const NUM_TOWERS = 100;
let running = false;
let intervalId = null;
let simInterval = 200;
let sessionHistory = [];
let currentScenario = 'none';

// 1. Canvas Initializations
const wfCanvas = document.getElementById('waterfall');
const wfCtx = wfCanvas ? wfCanvas.getContext('2d') : null;
if(wfCanvas) { wfCanvas.width = 800; wfCanvas.height = 140; }

const ribCanvas = document.getElementById('ribbon-v4');
const ribCtx = ribCanvas ? ribCanvas.getContext('2d') : null;
if(ribCanvas) { ribCanvas.width = 800; ribCanvas.height = 40; }

const microCanvas = document.getElementById('canvas-micro');
const microCtx = microCanvas ? microCanvas.getContext('2d') : null;
if(microCanvas) { microCanvas.width = 800; microCanvas.height = 120; }
const rowHeight = 4;

// 2. Charts & Sparklines
const sparkA = initSpark('sp-al', '#00f0ff');
const sparkB = initSpark('sp-be', '#10b981');
const sparkG = initSpark('sp-ga', '#f59e0b');

// 3. DOM & Events
const slTraffic = document.getElementById('sl-traffic');
const txtTraffic = document.getElementById('txt-traffic');
const slFading = document.getElementById('sl-fading');
const txtFading = document.getElementById('txt-fading');
const btnMaster = document.getElementById('btn-master-toggle');
const btnJammer = document.getElementById('btn-jammer-v4');
const jamStatus = document.getElementById('jammer-status');
const btnPurge = document.getElementById('btn-purge-v4');
const btnExport = document.getElementById('btn-export-v4');

let jammerActive = false;

const slSpeed = document.getElementById('sl-speed');
const txtSpeed = document.getElementById('txt-speed');
const selJammerProfile = document.getElementById('sel-jammer-profile');

if(slTraffic) slTraffic.addEventListener('input', (e) => { txtTraffic.innerText = e.target.value; updateConfig(); });
if(slFading) slFading.addEventListener('input', (e) => { txtFading.innerText = e.target.value; updateConfig(); });
if(slSpeed) slSpeed.addEventListener('input', (e) => { 
    simInterval = parseInt(e.target.value); 
    txtSpeed.innerText = simInterval;
});
if(selJammerProfile) selJammerProfile.addEventListener('change', updateConfig);

if(ribCanvas) {
    ribCanvas.addEventListener('click', (e) => {
        const rect = ribCanvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const tower = Math.floor((x / rect.width) * 100);
        logTerm(`MANUAL OVERRIDE: Blocked Tower ${tower}`, "danger");
        fetch('/api/config', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ block_tower: tower })
        });
    });
}
if(btnMaster) btnMaster.addEventListener('click', toggleSim);
if(btnJammer) btnJammer.addEventListener('click', () => {
    jammerActive = !jammerActive;
    jamStatus.innerText = jammerActive ? "ACTIVE" : "OFF";
    btnJammer.classList.toggle('active', jammerActive);
    logTerm(jammerActive ? "Malicious Sweep Detected." : "RF Environment Stable.", jammerActive ? "danger" : "info");
    updateConfig();
});

if(btnPurge) btnPurge.addEventListener('click', () => {
    if(confirm("Confirm PURGE of all RIC History?")) {
        fetch('/api/reset', {method: 'POST'}).then(() => location.reload());
    }
});

if(btnExport) btnExport.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(sessionHistory, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'aegis_session_v4.json'; a.click();
});

// 4. Global API (Scenarios)
window.setScenario = function(scen, el) {
    currentScenario = scen;
    document.querySelectorAll('.scen-btn').forEach(b => b.classList.remove('active'));
    if(el) el.classList.add('active');
    logTerm(`MISSION: ${scen.replace('_',' ').toUpperCase()} INITIATED`, "info");
    updateConfig();
};

function updateConfig() {
    fetch('/api/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            traffic_load: slTraffic.value/100,
            env_fading: slFading.value/100,
            jammer_active: jammerActive,
            jammer_type: selJammerProfile ? selJammerProfile.value : 'sweep',
            scenario: currentScenario,
            sensing_algo: 'cnn'
        })
    });
}

function toggleSim() {
    running = !running;
    btnMaster.innerText = running ? "HALT COORDINATOR" : "INITIALIZE RIC";
    btnMaster.className = running ? "btn-action btn-stop" : "btn-action btn-start";
    document.getElementById('top-state').innerText = running ? "ORCHESTRATING" : "IDLE";
    if(running) stepLoop();
    else if(intervalId) clearTimeout(intervalId);
}

async function stepLoop() {
    if(!running) return;
    try {
        const resp = await fetch('/api/step');
        const data = await resp.json();
        updateUI(data);
        sessionHistory.push(data.kpis);
    } catch(e) { console.error(e); }
    finally { if(running) intervalId = setTimeout(stepLoop, simInterval); }
}

function updateUI(data) {
    const { state, actions, kpis, energy_stats, anomalies, modulations, reward, latency_ms, micro_spectrum, micro_tower } = data;
    
    // Header Stats
    document.getElementById('top-tp').innerText = kpis.throughput_pct + "%";
    document.getElementById('top-lat').innerText = latency_ms + " ms";
    if(energy_stats) document.getElementById('top-pwr').innerText = energy_stats.total + " kWh";

    // Ribbon (Canvas Anti-Flicker v4.1)
    if(ribCtx) {
        ribCtx.clearRect(0,0,800,40);
        for(let i=0; i<100; i++) {
            const v = state[i];
            let color = "#1e293b";
            if(v > 0.8) color = "#ef4444";
            else if(v > 0.4) color = "#f59e0b";
            else if(v > 0.1) color = "#10b981";
            
            ribCtx.fillStyle = color;
            ribCtx.fillRect(i*8 + 1, 2, 6, 36);
            
            // MEC Highlighting
            if([15, 45, 75].includes(i)) {
                ribCtx.strokeStyle = "rgba(0, 240, 255, 0.4)";
                ribCtx.strokeRect(i*8, 0, 8, 40);
            }
        }
        // UE Position Markers
        if(actions) {
            drawUE(actions.alpha_tower, "#00f0ff");
            drawUE(actions.beta_tower, "#10b981");
            drawUE(actions.gamma_tower, "#f59e0b");
        }
    }

    // Waterfall
    drawWF(state, actions);
    
    // Agent Info
    if(actions && modulations) {
        document.getElementById('al-coord').innerText = `TWR ${actions.alpha_tower}`;
        document.getElementById('al-mod').innerText = modulations[0];
        document.getElementById('be-coord').innerText = `TWR ${actions.beta_tower}`;
        document.getElementById('be-mod').innerText = modulations[1];
        document.getElementById('ga-coord').innerText = `TWR ${actions.gamma_tower}`;
        document.getElementById('ga-mod').innerText = modulations[2];
        
        updateSpark(sparkA, reward);
        updateSpark(sparkB, reward);
        updateSpark(sparkG, reward);
    }

    // Logs
    const ids = document.getElementById('ids-log-v4');
    if(ids && anomalies && anomalies.length > 0) {
        ids.innerHTML = anomalies.map(a => `<div style="padding:4px; border-bottom:1px solid rgba(255,0,0,0.1)">[ALERT] ${a.msg}</div>`).join('');
        ids.scrollTop = ids.scrollHeight;
    }

    // Micro Analyzer
    if(microCtx && micro_spectrum) {
        microCtx.clearRect(0,0,800,120);
        microCtx.fillStyle = "rgba(0, 240, 255, 0.8)";
        micro_spectrum.forEach((v, i) => { if(v > 0) microCtx.fillRect(i*0.8, 120 - (v*100), 1, v*100); });
        document.getElementById('focus-label').innerText = `TOWER: ${micro_tower}`;
    }
}

function drawUE(t, c) {
    ribCtx.shadowBlur = 10;
    ribCtx.shadowColor = c;
    ribCtx.strokeStyle = c;
    ribCtx.lineWidth = 3;
    ribCtx.strokeRect(t*8, 0, 8, 40);
    ribCtx.shadowBlur = 0;
}

function drawWF(state, actions) {
    if(!wfCtx) return;
    let imgData = wfCtx.getImageData(0, 0, 800, 140 - rowHeight);
    wfCtx.putImageData(imgData, 0, rowHeight);
    for(let i=0; i<100; i++) {
        let v = state[i];
        wfCtx.fillStyle = `rgb(${v*255}, ${v*80}, ${(1-v)*40})`;
        wfCtx.fillRect(i*8, 0, 8, rowHeight);
    }
    if(actions) {
        const p = (t, c) => { wfCtx.fillStyle = c; wfCtx.fillRect(t*8 + 2, 0, 4, rowHeight); };
        p(actions.alpha_tower, "#00f0ff");
        p(actions.beta_tower, "#10b981");
        p(actions.gamma_tower, "#f59e0b");
    }
}

function initSpark(id, color) {
    const c = document.getElementById(id);
    if(!c) return null;
    return new Chart(c.getContext('2d'), {
        type: 'line',
        data: { labels: Array(20).fill(''), datasets: [{ data: Array(20).fill(0), borderColor: color, borderWidth: 1, pointRadius: 0, fill: false }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { x: { display: false }, y: { display: false } }, plugins: { legend: { display: false } } }
    });
}
function updateSpark(chart, val) {
    if(!chart) return;
    chart.data.datasets[0].data.push(val);
    chart.data.datasets[0].data.shift();
    chart.update('none');
}

function logTerm(msg, type="info") {
    const term = document.getElementById('term');
    if(!term) return;
    const div = document.createElement('div');
    div.innerHTML = `<span style="opacity:0.5">[${new Date().toLocaleTimeString()}]</span> > ${msg}`;
    if(type=="danger") div.style.color = "#ef4444";
    term.appendChild(div);
    if(term.childNodes.length > 50) term.removeChild(term.firstChild);
    term.scrollTop = term.scrollHeight;
}
