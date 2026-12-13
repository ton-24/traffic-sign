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
  // 模型檔太大時會被切成好幾塊（GitHub 網頁上傳單檔上限 25 MB），這裡把它們接回來
  let modelSrc = 'model/model.onnx';
  if (meta.parts) {
    const bufs = [];
    for (let i = 0; i < meta.parts.length; i++) {
      setStatus(`下載模型中… ${i + 1}/${meta.parts.length}`);
      bufs.push(new Uint8Array(await (await fetch('model/' + meta.parts[i])).arrayBuffer()));
    }
    modelSrc = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
    let off = 0; for (const b of bufs) { modelSrc.set(b, off); off += b.length; }
  }
  setStatus('載入模型中…');
  state.session = await ort.InferenceSession.create(modelSrc, { executionProviders: ['wasm'] });
  setStatus(`模型就緒（${new Set(state.names.map((n, i) => labelOf(i))).size} 種號誌）` + (state.credit ? '｜模型來源：' + state.credit : ''));
  const uniq = [...new Set(state.names.map((n, i) => labelOf(i)))]; // 不同資料集的同一種號誌只列一次
  $('classes').querySelector('summary').textContent = `可辨識的號誌（共 ${uniq.length} 種，點開查看）`;
  $('classlist').innerHTML = uniq.map(n => `<span>${n}</span>`).join('');
}

function labelOf(c) { return state.zh[c] || state.names[c] || ('類別' + c); }

// ---- 把來源影像的某個區域 (rx,ry,rw,rh) letterbox 畫到 size x size，回傳縮放資訊 ----
function letterbox(src, rx, ry, rw, rh) {
  const s = state.size, r = Math.min(s / rw, s / rh);
  const nw = Math.round(rw * r), nh = Math.round(rh * r);
  const dx = (s - nw) / 2, dy = (s - nh) / 2;
  wctx.fillStyle = 'rgb(114,114,114)'; wctx.fillRect(0, 0, s, s);
  wctx.drawImage(src, rx, ry, rw, rh, dx, dy, nw, nh);
  return { r, dx, dy, rx, ry };
}

// ---- 對一個區域跑一次模型 ----
async function detectRegion(src, rx, ry, rw, rh, conf) {
  const lb = letterbox(src, rx, ry, rw, rh);
  const img = wctx.getImageData(0, 0, state.size, state.size);
  const mode = $('enhance').value;
  if (mode === 'stretch') D.applyLUT(img.data, D.contrastStretchLUT(img.data));
  else if (mode === 'gamma') D.applyLUT(img.data, D.gammaLUT(0.6));
  const shape = state.layout === 'nhwc' ? [1, state.size, state.size, 3] : [1, 3, state.size, state.size];
  const tensor = new ort.Tensor('float32', D.toTensorData(img.data, state.size, state.layout), shape);
  const res = await state.session.run({ [state.session.inputNames[0]]: tensor });
  const out = res[state.session.outputNames[0]];
  const boxes = D.parseYolo(out.data, out.dims, state.names.length, conf, state.normalized ? state.size : 1);
  // 換回原始影像座標
  return boxes.map(b => ({ ...b,
    x1: (b.x1 - lb.dx) / lb.r + rx, y1: (b.y1 - lb.dy) / lb.r + ry,
    x2: (b.x2 - lb.dx) / lb.r + rx, y2: (b.y2 - lb.dy) / lb.r + ry }));
}

// ---- 跑偵測：tiles=true 時除了整張圖，還會把照片切成 3x3 重疊區塊放大辨識（小號誌比較抓得到）----
async function detect(src, sw, sh, tiles) {
  const t0 = performance.now();
  const conf = parseFloat($('conf').value);
  const regions = [[0, 0, sw, sh]];
  if (tiles) {
    const tw = sw * 0.5, th = sh * 0.5; // 每塊佔一半寬高，彼此重疊 25%
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      regions.push([j * sw * 0.25, i * sh * 0.25, tw, th]);
  }
  let all = [];
  for (let k = 0; k < regions.length; k++) {
    if (tiles) setStatus(`辨識中… ${k + 1}/${regions.length}`);
    const [rx, ry, rw, rh] = regions[k];
    const bs = await detectRegion(src, rx, ry, rw, rh, conf);
    // 區塊邊緣被切到一半的框不要（整張圖那次會負責）
    for (const b of bs) {
      if (k > 0) {
        const m = 3, cut = (b.x1 <= rx + m && rx > 0) || (b.y1 <= ry + m && ry > 0) ||
          (b.x2 >= rx + rw - m && rx + rw < sw - 1) || (b.y2 >= ry + rh - m && ry + rh < sh - 1);
        if (cut) continue;
      }
      all.push(b);
    }
  }
  const boxes = D.nms(all, 0.45, 30, true);
  return { boxes, ms: performance.now() - t0 };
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
  lastImg = null;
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

// ---- 圖片模式（拍照或選圖）----
let lastImg = null;
async function runOnFile(file) {
  if (!state.session) return;
  stopCamera(); video.style.display = 'none'; $('stage').classList.remove('cam');
  setStatus('辨識中…'); $('result').textContent = '辨識中…';
  const img = new Image(); img.src = URL.createObjectURL(file);
  await img.decode();
  lastImg = img;
  const { boxes, ms } = await detect(img, img.naturalWidth, img.naturalHeight, $('tiles').checked);
  draw(boxes, img.naturalWidth, img.naturalHeight, img);
  setStatus(`圖片推論 ${ms.toFixed(0)} ms｜沒抓到？用手指在號誌周圍拉一個框，放大再辨識一次`);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ---- ROI（感興趣區域，課本 Ch02）：在照片上拉框，只辨識框內並放大 ----
let drag = null;
function toImgXY(e) {
  const r = overlay.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
  return [(t.clientX - r.left) * overlay.width / r.width, (t.clientY - r.top) * overlay.height / r.height];
}
function onDown(e) { if (!lastImg || state.running) return; drag = { a: toImgXY(e), b: toImgXY(e) }; e.preventDefault(); }
function onMove(e) {
  if (!drag) return; drag.b = toImgXY(e); e.preventDefault();
  octx.drawImage(lastImg, 0, 0, overlay.width, overlay.height);
  const [x1, y1] = drag.a, [x2, y2] = drag.b;
  octx.strokeStyle = '#ffeb3b'; octx.lineWidth = Math.max(3, overlay.width / 200); octx.setLineDash([12, 8]);
  octx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1)); octx.setLineDash([]);
}
async function onUp(e) {
  if (!drag) return; const { a, b } = drag; drag = null;
  const rx = Math.max(0, Math.min(a[0], b[0])), ry = Math.max(0, Math.min(a[1], b[1]));
  const rw = Math.min(overlay.width - rx, Math.abs(b[0] - a[0])), rh = Math.min(overlay.height - ry, Math.abs(b[1] - a[1]));
  if (rw < 20 || rh < 20) return;
  setStatus('辨識選取區域中…');
  const t0 = performance.now();
  const boxes = D.nms(await detectRegion(lastImg, rx, ry, rw, rh, parseFloat($('conf').value)), 0.45, 30, true);
  draw(boxes, lastImg.naturalWidth, lastImg.naturalHeight, lastImg);
  octx.strokeStyle = '#ffeb3b'; octx.lineWidth = Math.max(3, overlay.width / 200); octx.setLineDash([12, 8]);
  octx.strokeRect(rx, ry, rw, rh); octx.setLineDash([]);
  setStatus(`選取區域推論 ${(performance.now() - t0).toFixed(0)} ms（黃框 = 你選的區域）`);
}
overlay.addEventListener('mousedown', onDown); overlay.addEventListener('mousemove', onMove); window.addEventListener('mouseup', onUp);
overlay.addEventListener('touchstart', onDown, { passive: false }); overlay.addEventListener('touchmove', onMove, { passive: false }); overlay.addEventListener('touchend', onUp);

$('start').onclick = () => state.running ? stopCamera() : startCamera();
$('file').onchange = e => { if (e.target.files[0]) runOnFile(e.target.files[0]); e.target.value = ''; };
$('shot').onchange = e => { if (e.target.files[0]) runOnFile(e.target.files[0]); e.target.value = ''; };
$('conf').oninput = e => $('confv').textContent = parseFloat(e.target.value).toFixed(2);
loadModel().catch(e => { setStatus('模型載入失敗：' + e.message + '（請確認 model/ 資料夾裡有 model.onnx 與 labels.json）'); console.error(e); });
