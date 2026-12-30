// Transcrição de voz no aparelho. tinyasr (WebAssembly) roda aqui; nenhum áudio é enviado a servidor nenhum.
const $ = id => document.getElementById(id);
const setStatus = s => { $("status").innerHTML = s; };
const esc = s => String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

const MODEL = { file: "en-es-it-pt.tzf", lang: "pt", mb: 32.2 };
// O modelo tem 32 MB, acima do limite de upload do host, então vem destes espelhos públicos (na ordem).
const MODEL_URLS = [
  "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz",
  "https://dkaraush.github.io/tinyasr/models/en-es-it-pt.tzf.gz",
];
// O motor (wasm) e os auxiliares vêm do site oficial do tinyasr (mesmas builds, CORS liberado); assim o repositório
// publicado fica só com o app. Tudo é cacheado pelo service worker no primeiro uso.
const WASM_BASE = "https://dkaraush.github.io/tinyasr/web/";
const VAD_URL = "https://dkaraush.github.io/tinyasr/models/silero_vad.onnx.gz";
const PARA_URL = "https://dkaraush.github.io/tinyasr/models/tinypar.tpar.gz";

const threads = self.crossOriginIsolated && typeof SharedArrayBuffer === "function" ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
const get = f => fetch(f).then(r => { if (!r.ok) throw new Error(f + ": " + r.status); return r.arrayBuffer(); });
// descomprime o gzip do modelo/auxiliares; um arquivo já descomprimido passa direto
async function gunzip(buf) {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  if (!("DecompressionStream" in self)) throw new Error("este navegador é antigo demais (precisa de iOS 16.4+ ou Chrome 80+)");
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
// a build com relaxed SIMD onde o navegador tem (mesmo resultado, mais rápida), senão a comum
const pickWasm = name => get(WASM_BASE + name + "-relaxed.wasm").catch(() => null).then(b => b && WebAssembly.validate(b) ? b : get(WASM_BASE + name + ".wasm"));

let worker, ready = false, modelLoaded = false, modelLoading = null;
let recording = null, recAudio = [], fileMode = false;
let paras = [[]], openW = [], tail = [];

async function boot() {
  const [wasm, vad, para, mt, helper] = await Promise.all([
    pickWasm("tinyasr"),
    get(VAD_URL).then(gunzip),
    get(PARA_URL).then(gunzip).catch(() => null),
    threads > 1 ? pickWasm("tinyasr-mt").catch(() => null) : Promise.resolve(null),
    fetch("helper.js").then(r => r.text()),
  ]);
  worker = new Worker("worker.js");
  worker.onmessage = onWorker;
  worker.postMessage({ type: "init", wasm, vad, para, mt, threads, helper },
    [wasm, vad].concat(para ? [para] : []).concat(mt ? [mt] : []));
}

// ---- texto na tela ----
const words = ws => ws.map((w, i) => (i && !w.join ? " " : "") + w.text).join("");
function render() {
  const out = $("out");
  const committed = paras.map(p => p.length ? words(p) : null).filter(x => x !== null).join("\n\n");
  const live = words(openW) + (tail.length ? (openW.length && !tail[0].join ? " " : "") + words(tail) : "");
  const full = committed + (live ? (committed ? "\n\n" : "") + live : "");
  if (!full) {
    out.innerHTML = '<span class="empty">A transcrição aparece aqui enquanto você fala.</span>';
  } else {
    out.textContent = full;
    out.scrollTop = out.scrollHeight;
  }
  const has = full.length > 0;
  $("copy").disabled = !has;
  $("clear").disabled = !has && !recording;
}
function newPara() { if (paras[paras.length - 1].length) paras.push([]); }
function clearText() {
  paras = [[]]; openW = []; tail = []; render();
}

function onWorker(ev) {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true;
    ["mic", "file"].forEach(id => $(id).disabled = false);
    $("filebtn").classList.remove("disabled");
    setStatus("Pronto. O modelo de português baixa no primeiro uso (cerca de 32 MB).");
  } else if (m.type === "loaded") {
    modelLoaded = true; $("dl").hidden = true;
    $("firstrun").textContent = "Modelo salvo no aparelho. As próximas aberturas são instantâneas (e funcionam sem internet).";
    modelLoading && modelLoading();
  } else if (m.type === "error") {
    setStatus("Erro: " + esc(m.text));
  } else if (m.type === "events") {
    for (const e of m.ev) {
      if (e.type === "commit") { paras[paras.length - 1].push(...e.words); openW = []; tail = []; }
      else if (e.type === "replace") { const cur = paras[paras.length - 1]; cur.splice(0, cur.length, ...e.words); openW = []; tail = []; }
      else if (e.type === "partial") { openW = e.open; tail = e.tail; }
    }
    render();
  } else if (m.type === "progress") {
    setStatus(`Transcrevendo… <progress value="${m.done}" max="1"></progress>`);
  } else if (m.type === "filedone") {
    setStatus(`Pronto: ${(1 / m.rtf).toFixed(1)}× mais rápido que o tempo real neste aparelho.`);
    busy(false);
  }
}
function busy(b) { ["mic", "file"].forEach(id => $(id).disabled = b); $("filebtn").classList.toggle("disabled", b); }

// ---- baixar o modelo (com progresso) e entregar ao worker ----
function getModel() {
  if (modelLoaded) return Promise.resolve();
  if (modelLoading) return new Promise(r => { const old = modelLoading; modelLoading = () => { old(); r(); }; });
  return new Promise((resolve, reject) => {
    modelLoading = resolve;
    (async () => {
      const dl = $("dl"); dl.hidden = false;
      const show = (a, b) => dl.innerHTML = `Baixando o modelo de português… ${(a / 1e6).toFixed(1)} / ${(b / 1e6).toFixed(1)} MB<progress value="${a}" max="${b || 1}"></progress>`;
      let r = null, lastErr = null;
      for (const url of MODEL_URLS) {
        try { const res = await fetch(url); if (!res.ok) throw new Error(res.status); r = res; break; }
        catch (err) { lastErr = err; }
      }
      if (!r) { dl.innerHTML = `Não consegui baixar o modelo (${esc(String(lastErr && lastErr.message || lastErr))}).`; reject(lastErr); return; }
      const total = +r.headers.get("content-length") || MODEL.mb * 1e6, rd = r.body.getReader(), parts = [];
      let got = 0; show(0, total);
      for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; show(got, total); }
      dl.innerHTML = "Carregando o modelo…";
      const buf = await gunzip(await new Blob(parts).arrayBuffer());
      worker.postMessage({ type: "model", file: MODEL.file, buf }, [buf]);
    })().catch(err => { $("dl").hidden = true; setStatus("Erro: " + esc(err.message)); reject(err); });
  });
}

// ---- gravação ----
const micError = err => {
  const n = err && err.name || "";
  if (n === "NotAllowedError" || n === "PermissionDeniedError" || n === "SecurityError")
    return "permissão de microfone negada. Libere o microfone para este site nas configurações do navegador e recarregue.";
  if (n === "NotFoundError" || n === "DevicesNotFoundError") return "nenhum microfone encontrado neste aparelho.";
  if (n === "NotReadableError" || n === "TrackStartError") return "o microfone está em uso por outro aplicativo.";
  return esc(String(err && err.message || err));
};

$("mic").onclick = async () => {
  if (recording) { stopMic(); return; }
  fileMode = false;
  busy(true);
  setStatus(modelLoaded ? "Abrindo o microfone…" : "Baixando o modelo…");
  try {
    await getModel();
    recAudio = [];
    newPara();
    const rec = { done: false };
    let peak = 0, heard = 0, raw = true;
    const onChunk = x => {
      for (const v of x) peak = Math.max(peak, Math.abs(v));
      heard += x.length;
      // 2 s de quase silêncio do microfone cru: alguns aparelhos só entregam som com o processamento do navegador
      // ligado (ganho automático etc.); reabre assim e continua gravando
      if (heard >= 2 * 16000 && peak < 0.001 && recording && recording.rec === rec) {
        if (raw) {
          raw = false; heard = 0;
          closeMic(recording);
          openMic(false, onChunk).then(m => { if (recording && recording.rec === rec) Object.assign(recording, m); else closeMic(m); })
            .catch(err => setStatus("Microfone: " + micError(err)));
        } else if (heard < 2 * 16000 + x.length) {
          const t = recording.stream.getAudioTracks()[0], st = (t && t.getSettings && t.getSettings()) || {};
          setStatus(`Sem som do microfone "${esc(t && t.label || "padrão")}" (${st.sampleRate || recording.ctx.sampleRate} Hz). Ele pode estar mudo ou não ser o microfone que você usa.`);
        }
      }
      recAudio.push(x.slice());
      worker.postMessage({ type: "audio", x }, [x.buffer]);
    };
    const { stream, ctx } = await openMic(true, onChunk);
    worker.postMessage({ type: "start", file: MODEL.file, lang: MODEL.lang });
    recording = { stream, ctx, rec };
    $("mic").disabled = false; $("mic").textContent = "■ Parar"; $("mic").classList.add("on");
    $("copy").disabled = true; $("clear").disabled = false;
    setStatus("Ouvindo… fale à vontade.");
  } catch (err) { busy(false); setStatus("Microfone: " + micError(err)); }
};

function stopMic() {
  const r = recording; recording = null;
  if (r && r.rec) r.rec.done = true;
  if (r) closeMic(r);
  if (worker) worker.postMessage({ type: "stop" });
  $("mic").textContent = "● Gravar"; $("mic").classList.remove("on");
  busy(false);
  setStatus("Parado.");
  render();
}

// O microfone na taxa do próprio aparelho (um AudioContext de 16 kHz num microfone de 48 kHz dá silêncio em alguns
// aparelhos), reamostrado para 16 kHz no worklet, em pedaços de 40 ms. raw: sem cancelamento de eco / supressão de
// ruído / ganho automático (o modelo foi treinado em áudio cru).
async function openMic(raw, onChunk) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: raw ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false } : true });
  const ctx = new AudioContext();
  const proc = `class P extends AudioWorkletProcessor{constructor(){super();this.r=sampleRate/16000;this.t=0;this.p=0;this.q=0;this.o=[]}
process(i){const c=i[0][0];if(!c)return true;const r=this.r,n=c.length,x=new Float32Array(n);
for(let j=0;j<n;j++){const a=j>0?c[j-1]:this.p,b=c[j],d=j+1<n?c[j+1]:c[j];x[j]=r>=2?(a+b+d)/3:b}
let t=this.t;while(t<n-1){const k=Math.floor(t),f=t-k,a=k<0?this.q:x[k];this.o.push(a+(x[k+1]-a)*f);t+=r}
this.t=t-n;this.p=c[n-1];this.q=x[n-1];
if(this.o.length>=640){const o=Float32Array.from(this.o);this.o=[];this.port.postMessage(o,[o.buffer])}return true}}
registerProcessor("p",P)`;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([proc], { type: "text/javascript" })));
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "p");
  node.port.onmessage = ev => onChunk(ev.data);
  src.connect(node);
  if (ctx.state === "suspended") await ctx.resume();
  return { stream, ctx };
}
function closeMic(m) { m.stream.getTracks().forEach(t => t.stop()); m.ctx.close(); }

// ---- um áudio ou vídeo já gravado ----
async function transcribeFile(f) {
  if (!ready) return;
  if (recording) stopMic();
  fileMode = true; clearText();
  busy(true);
  try {
    setStatus(`Abrindo ${esc(f.name)}…`);
    const tmp = new AudioContext(), dec = await tmp.decodeAudioData(await f.arrayBuffer()); tmp.close();
    const off = new OfflineAudioContext(1, Math.ceil(dec.duration * 16000), 16000);
    const s = off.createBufferSource(); s.buffer = dec; s.connect(off.destination); s.start();
    const x = (await off.startRendering()).getChannelData(0).slice();
    setStatus(modelLoaded ? "Transcrevendo…" : "Baixando o modelo…");
    await getModel();
    setStatus("Transcrevendo…");
    worker.postMessage({ type: "file", file: MODEL.file, x, lang: MODEL.lang }, [x.buffer]);
  } catch (err) { busy(false); setStatus("Não consegui abrir esse áudio: " + esc(String(err && err.message || err))); }
}
$("file").onchange = () => $("file").files[0] && transcribeFile($("file").files[0]);
document.addEventListener("dragover", ev => ev.preventDefault());
document.addEventListener("drop", ev => { ev.preventDefault(); if (ev.dataTransfer.files[0]) transcribeFile(ev.dataTransfer.files[0]); });

// ---- copiar e limpar ----
$("copy").onclick = async () => {
  const t = $("out").innerText.trim();
  if (!t) return;
  try { await navigator.clipboard.writeText(t); }
  catch {
    const ta = document.createElement("textarea");
    ta.value = t; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  const b = $("copy"), was = b.textContent;
  b.textContent = "Copiado"; setTimeout(() => { b.textContent = was; }, 1400);
};
$("clear").onclick = () => { if (recording) stopMic(); clearText(); setStatus("Pronto."); };

// ---- threads precisam de cross-origin isolation (COOP/COEP), que um host estático não manda: o sw.js põe os
// cabeçalhos em toda resposta e a página recarrega uma vez quando ele assume (se ainda falhar, roda numa thread) ----
if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready).then(() => {
    if (self.crossOriginIsolated) return;
    let tried = false;
    try { tried = sessionStorage.getItem("ta.coi") === "1"; sessionStorage.setItem("ta.coi", "1"); } catch {}
    if (!tried) location.reload();
  }).catch(err => console.warn("sw.js:", err));
}

render();
boot().catch(err => setStatus("Falhou ao iniciar: " + esc(String(err && err.message || err))));
