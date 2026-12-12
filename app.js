// 台灣交通號誌即時辨識 - 主程式
const D = window.Detect;
const $ = id => document.getElementById(id);

const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
const state = { session: null, names: [], zh: [], size: 640, running: false, busy: false, stream: null };

function setStatus(t) { $('status').textContent = t; }

// ---- 載入模型 ----
async function loadModel() {
  setStatus('載入模型中…');
  const meta = await (await fetch('model/labels.json')).json();
  state.names = meta.names; state.zh = meta.zh || []; state.size = meta.imgsz || 640;
  state.layout = meta.layout || 'nchw'; state.normalized = !!meta.normalized; state.credit = meta.credit || '';
  work.width = work.height = state.size;
  ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
  ort.env.wasm.numThreads = 1; // GitHub Pages 沒有跨來源隔離，只能單執行緒
  state.session = await ort.InferenceSession.create('model/model.onnx', { executionProviders: ['wasm'] });
  setStatus(`模型就緒（${state.names.length} 類）` + (state.credit ? '｜模型來源：' + state.credit : ''));
  $('classes').querySelector('summary').textContent = `可辨識的號誌（共 ${state.names.length} 種，點開查看）`;
  $('classlist').innerHTML = state.names.map((n, i) => `<span>${labelOf(i)}</span>`).join('');
}

function labelOf(c) { return state.zh[c] || state.names[c] || ('類別' + c); }

// ---- 把來源影像 letterbox 畫到 size x size，回傳縮放資訊 ----
function letterbox(src, sw, sh) {
  const s = state.size, r = Math.min(s / sw, s / sh);
  const nw = Math.round(sw * r), nh = Math.round(sh * r);
  const dx = (s - nw) / 2, dy = (s - nh) / 2;
  wctx.fillStyle = 'rgb(114,114,114)'; wctx.fillRect(0, 0, s, s);
  wctx.drawImage(src, 0, 0, sw, sh, dx, dy, nw, nh);
  return { r, dx, dy };
}

// ---- 跑一次偵測 ----
async function detect(src, sw, sh) {
  const lb = letterbox(src, sw, sh);
  const img = wctx.getImageData(0, 0, state.size, state.size);
  const mode = $('enhance').value;
  if (mode === 'stretch') D.applyLUT(img.data, D.contrastStretchLUT(img.data));
  else if (mode === 'gamma') D.applyLUT(img.data, D.gammaLUT(0.6));
  const t0 = performance.now();
  const shape = state.layout === 'nhwc' ? [1, state.size, state.size, 3] : [1, 3, state.size, state.size];
  const tensor = new ort.Tensor('float32', D.toTensorData(img.data, state.size, state.layout), shape);
  const res = await state.session.run({ [state.session.inputNames[0]]: tensor });
  const out = res[state.session.outputNames[0]];
  const conf = parseFloat($('conf').value);
  let boxes = D.nms(D.parseYolo(out.data, out.dims, state.names.length, conf, state.normalized ? state.size : 1), 0.45, 30);
  // 換回原始影像座標
  boxes = boxes.map(b => ({ ...b,
    x1: (b.x1 - lb.dx) / lb.r, y1: (b.y1 - lb.dy) / lb.r,
    x2: (b.x2 - lb.dx) / lb.r, y2: (b.y2 - lb.dy) / lb.r }));
  return { boxes, ms: performance.now() - t0, img };
}

// ---- 畫結果 ----
const COLORS = ['#e53935', '#1e88e5', '#fdd835', '#43a047', '#8e24aa', '#fb8c00', '#00acc1', '#d81b60'];
function draw(boxes, sw, sh, bgImage) {
  overlay.width = sw; overlay.height = sh;
  octx.clearRect(0, 0, sw, sh);
  if (bgImage) octx.drawImage(bgImage, 0, 0, sw, sh);
  if ($('mask').checked) { // 顯示紅藍色遮罩（傳統 HSV 色彩分割）
    const m = octx.createImageData(sw, sh);
    const tmp = document.createElement('canvas'); tmp.width = sw; tmp.height = sh;
    const tctx = tmp.getContext('2d'); tctx.drawImage(bgImage || video, 0, 0, sw, sh);
    m.data.set(D.colorMask(tctx.getImageData(0, 0, sw, sh).data));
    octx.putImageData(m, 0, 0);
  }
  const lw = Math.max(2, sw / 250), fs = Math.max(16, sw / 28);
  octx.font = `bold ${fs}px sans-serif`;
  for (const b of boxes) {
    const col = COLORS[b.cls % COLORS.length];
    octx.strokeStyle = col; octx.lineWidth = lw;
    octx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    const txt = `${labelOf(b.cls)} ${(b.score * 100).toFixed(0)}%`;
    const tw = octx.measureText(txt).width + 8;
    const ty = b.y1 > fs + 4 ? b.y1 - fs - 4 : b.y2;
    octx.fillStyle = col; octx.fillRect(b.x1, ty, tw, fs + 4);
    octx.fillStyle = '#fff'; octx.fillText(txt, b.x1 + 4, ty + fs - 1);
  }
  const uniq = [...new Set(boxes.map(b => labelOf(b.cls)))];
  $('result').textContent = uniq.length ? '偵測到：' + uniq.join('、') : '沒有偵測到號誌';
}

// ---- 相機即時模式 ----
async function startCamera() {
  if (!state.session) return;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) { setStatus('無法開啟相機：' + e.message + '（需要 https 並允許相機權限）'); return; }
  video.srcObject = state.stream; await video.play();
  video.style.display = 'block'; $('stage').classList.add('cam');
  state.running = true; $('start').textContent = '停止相機';
  loop();
}

function stopCamera() {
  state.running = false;
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  state.stream = null; $('start').textContent = '即時相機模式（測試用）';
}

async function loop() {
  if (!state.running) return;
  if (!state.busy && video.videoWidth) {
    state.busy = true;
    try {
      const { boxes, ms } = await detect(video, video.videoWidth, video.videoHeight);
      draw(boxes, video.videoWidth, video.videoHeight, $('mask').checked ? video : null);
      setStatus(`推論 ${ms.toFixed(0)} ms（約 ${(1000 / ms).toFixed(1)} FPS）`);
    } catch (e) { setStatus('錯誤：' + e.message); console.error(e); }
    state.busy = false;
  }
  requestAnimationFrame(loop);
}

// ---- 圖片模式（測試用：上傳照片或 Google 街景截圖）----
async function runOnFile(file) {
  if (!state.session) return;
  stopCamera(); video.style.display = 'none'; $('stage').classList.remove('cam');
  setStatus('辨識中…'); $('result').textContent = '辨識中…';
  const img = new Image(); img.src = URL.createObjectURL(file);
  await img.decode();
  const { boxes, ms } = await detect(img, img.naturalWidth, img.naturalHeight);
  draw(boxes, img.naturalWidth, img.naturalHeight, img);
  setStatus(`圖片推論 ${ms.toFixed(0)} ms`);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

$('start').onclick = () => state.running ? stopCamera() : startCamera();
$('file').onchange = e => { if (e.target.files[0]) runOnFile(e.target.files[0]); e.target.value = ''; };
$('shot').onchange = e => { if (e.target.files[0]) runOnFile(e.target.files[0]); e.target.value = ''; };
$('conf').oninput = e => $('confv').textContent = parseFloat(e.target.value).toFixed(2);
loadModel().catch(e => { setStatus('模型載入失敗：' + e.message + '（請確認 model/ 資料夾裡有 model.onnx 與 labels.json）'); console.error(e); });
