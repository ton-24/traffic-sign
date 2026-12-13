// 偵測核心：前處理（含傳統影像處理）、YOLO 輸出解析、NMS
// 這個檔案在瀏覽器和 Node.js 都能用，方便測試
(function (root) {
  // ---- 傳統影像處理（呼應課本 Ch05）----
  // Gamma 校正：out = 255 * (in/255)^gamma，用查表(LUT)加速
  function gammaLUT(gamma) {
    const lut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) lut[i] = 255 * Math.pow(i / 255, gamma);
    return lut;
  }

  // 自動對比拉伸：找亮度的 1% 與 99% 分位數，線性拉到 0~255（類似直方圖等化的簡化版）
  function contrastStretchLUT(rgba) {
    const hist = new Uint32Array(256);
    const n = rgba.length / 4;
    for (let i = 0; i < rgba.length; i += 4) {
      const y = (rgba[i] * 77 + rgba[i + 1] * 150 + rgba[i + 2] * 29) >> 8;
      hist[y]++;
    }
    let acc = 0, lo = 0, hi = 255;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= n * 0.01) { lo = v; break; } }
    acc = 0;
    for (let v = 255; v >= 0; v--) { acc += hist[v]; if (acc >= n * 0.01) { hi = v; break; } }
    const lut = new Uint8ClampedArray(256);
    const range = Math.max(1, hi - lo);
    for (let i = 0; i < 256; i++) lut[i] = ((i - lo) * 255) / range;
    return lut;
  }

  function applyLUT(rgba, lut) {
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = lut[rgba[i]]; rgba[i + 1] = lut[rgba[i + 1]]; rgba[i + 2] = lut[rgba[i + 2]];
    }
  }

  // 紅/藍色遮罩（HSV 色彩分割）：台灣號誌主要是紅色（禁制、警告）和藍色（指示）
  // 回傳一張只保留紅藍色的 RGBA 影像，用來展示傳統方法
  function colorMask(rgba) {
    const out = new Uint8ClampedArray(rgba.length);
    for (let i = 0; i < rgba.length; i += 4) {
      const r = rgba[i] / 255, g = rgba[i + 1] / 255, b = rgba[i + 2] / 255;
      const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
      const s = max === 0 ? 0 : d / max, v = max;
      let h = 0;
      if (d > 0) {
        if (max === r) h = 60 * (((g - b) / d) % 6);
        else if (max === g) h = 60 * ((b - r) / d + 2);
        else h = 60 * ((r - g) / d + 4);
      }
      if (h < 0) h += 360;
      const isRed = (h < 12 || h > 340) && s > 0.45 && v > 0.25;
      const isBlue = h > 195 && h < 250 && s > 0.45 && v > 0.2;
      if (isRed || isBlue) {
        out[i] = rgba[i]; out[i + 1] = rgba[i + 1]; out[i + 2] = rgba[i + 2];
      }
      out[i + 3] = 255;
    }
    return out;
  }

  // ---- YOLO 前處理：letterbox 縮放成 size x size，轉成 [1,3,H,W] float32 ----
  // rgba: 已經畫在 size x size 畫布上的像素（app.js 負責 letterbox 繪製）
  function toTensorData(rgba, size, layout) {
    const area = size * size;
    if (layout === 'nhwc') { // TFLite 轉換來的模型：[1,H,W,3]
      const d = new Float32Array(3 * area);
      for (let p = 0, i = 0; p < area; p++, i += 4) { d[3*p] = rgba[i]/255; d[3*p+1] = rgba[i+1]/255; d[3*p+2] = rgba[i+2]/255; }
      return d;
    }
    const data = new Float32Array(3 * area);
    for (let p = 0, i = 0; p < area; p++, i += 4) {
      data[p] = rgba[i] / 255;
      data[p + area] = rgba[i + 1] / 255;
      data[p + 2 * area] = rgba[i + 2] / 255;
    }
    return data;
  }

  // ---- YOLO 輸出解析：output 形狀 [1, 4+nc, N]，每欄是 cx,cy,w,h,各類別分數 ----
  function parseYolo(out, dims, numClasses, confTh, scale) {
    const rows = dims[1], N = dims[2], k = scale || 1; // TFLite 模型輸出 0~1 的座標，要乘上圖片尺寸
    const nc = numClasses || rows - 4;
    const boxes = [];
    for (let j = 0; j < N; j++) {
      let best = -1, bestScore = confTh;
      for (let c = 0; c < nc; c++) {
        const s = out[(4 + c) * N + j];
        if (s > bestScore) { bestScore = s; best = c; }
      }
      if (best < 0) continue;
      const cx = out[j] * k, cy = out[N + j] * k, w = out[2 * N + j] * k, h = out[3 * N + j] * k;
      boxes.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score: bestScore, cls: best });
    }
    return boxes;
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = ix * iy;
    const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua <= 0 ? 0 : inter / ua;
  }

  // 小框有多少比例落在大框裡（分區時同一號誌可能被框成一大一小）
  function contain(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const sa = (a.x2 - a.x1) * (a.y2 - a.y1), sb = (b.x2 - b.x1) * (b.y2 - b.y1);
    return Math.min(sa, sb) <= 0 ? 0 : (ix * iy) / Math.min(sa, sb);
  }

  // 非極大值抑制（同類別重疊框只留分數最高的）
  // agnostic=true：不同類別的框重疊也只留一個（分區辨識時避免同一個號誌被標兩種）
  function nms(boxes, iouTh, maxDet, agnostic) {
    boxes.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const b of boxes) {
      if (keep.every(k => (!agnostic && k.cls !== b.cls) || (iou(k, b) < iouTh && contain(k, b) < 0.8))) keep.push(b);
      if (keep.length >= (maxDet || 50)) break;
    }
    return keep;
  }

  const api = { gammaLUT, contrastStretchLUT, applyLUT, colorMask, toTensorData, parseYolo, nms, iou };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Detect = api;
})(typeof self !== 'undefined' ? self : this);
