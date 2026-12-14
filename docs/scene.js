/* Original decorative landscape. No EEG waveform or source image is used here. */
(() => {
  const canvas = document.getElementById("landscape");
  const ctx = canvas.getContext("2d", { alpha: false });
  const TAU = 2 * Math.PI;
  let state,
    last = "";
  function random() {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  }
  function noise(x, y, seed = 0) {
    const f = (a, b) => {
      let k = Math.imul(a, 374761393) + Math.imul(b, 668265263) + seed;
      k = Math.imul(k ^ (k >>> 13), 1274126177);
      return ((k ^ (k >>> 16)) >>> 0) / 4294967296;
    };
    const i = Math.floor(x),
      j = Math.floor(y);
    let a = x - i,
      b = y - j;
    a *= a * (3 - 2 * a);
    b *= b * (3 - 2 * b);
    return (
      (1 - b) * ((1 - a) * f(i, j) + a * f(i + 1, j)) +
      b * ((1 - a) * f(i, j + 1) + a * f(i + 1, j + 1))
    );
  }
  function texture(x, y) {
    let n = 0;
    for (let k = 0; k < 6; k++) {
      n += (noise(x, y, 87) - 0.5) * 0.62 ** k;
      x *= 2.06;
      y *= 2.06;
    }
    return n;
  }
  function gradient(g, stops) {
    for (const [offset, color] of stops) g.addColorStop(offset, color);
    return g;
  }
  function dot(x, y, r, fill) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
    ctx.fillStyle = fill;
    ctx.fill();
  }
  function star(x, y, size) {
    ctx.fillStyle = "#fff9fc";
    ctx.beginPath();
    ctx.moveTo(x - size * 0.6, y);
    for (const [a, b, c, d] of [
      [0, 0, 0, -size],
      [0, 0, size * 0.6, 0],
      [0, 0, 0, size],
      [0, 0, -size * 0.6, 0],
    ]) {
      ctx.quadraticCurveTo(x + a, y + b, x + c, y + d);
    }
    ctx.fill();
  }
  function moon(y, r) {
    const N = 560;
    const lunar = document.createElement("canvas");
    lunar.width = lunar.height = N;
    const g = lunar.getContext("2d");
    const image = g.createImageData(N, N);
    for (let i = 0; i < N * N; i++) {
      const x = (2 * (i % N)) / N - 1,
        z = (2 * Math.floor(i / N)) / N - 1;
      const depth = Math.sqrt(Math.max(0, 1 - z * z - x * x));
      const n = texture(3 * x + 6 * depth, 3 * z + 1.9 * depth);
      const value = 11 * n - 34 * Math.max(0, -n - 0.08) + (random() - 0.5) * 24 - 9 * (1 - depth);
      image.data.set([251 + value, 240 + value * 1.45 - z * 14, 254 + value * 0.6, 255], i * 4);
    }
    g.putImageData(image, 0, 0);
    ctx.save();
    dot(0, y, r + 1.2, "#fffcff");
    ctx.clip();
    ctx.drawImage(lunar, -r, y - r, 2 * r, 2 * r);
    ctx.restore();
  }
  function sky(left, right, horizon) {
    ctx.fillStyle = gradient(ctx.createLinearGradient(0, -70, 0, horizon), [
      [0, "#090d19"],
      [0.38, "#161934"],
      [0.66, "#43386d"],
      [0.87, "#8a70ad"],
      [1, "#d293b4"],
    ]);
    ctx.fillRect(left, -5, right - left, horizon + 20);
    ctx.fillStyle = gradient(ctx.createRadialGradient(0, 244, 60, 0, 244, 410), [
      [0, "#f5daffbc"],
      [0.2, "#bc8cfd75"],
      [0.45, "#9473eb4a"],
      [1, "#493ea100"],
    ]);
    ctx.fillRect(left, -5, right - left, horizon + 20);
    for (let k = 0; k < 1500; k++) {
      let x = left + (right - left) * random(),
        y = 315 * random(),
        v = random();
      if (v > 0.992) star(x, y, 2 + 4 * random());
      else dot(x, y, v ** 12 * 0.92 + 0.25, "rgba(242,237,255," + (random() * 0.7 + 0.14) + ")");
    }
    for (const [x, y, r] of [
      [163, 159, 6],
      [-190, 72, 5],
      [-282, 179, 3.4],
      [98, 53, 3.4],
    ])
      star(x, y, r);
    // Fine pink cloud banks overlap the low moon.
    moon(219, 114);
    for (let i = 0; i < 520; i++) {
      let x = (random() - 0.5) * 740,
        y = 234 + random() * 117 + 21 * Math.sin(x * 0.012);
      let w = random() * 154;
      ctx.fillStyle = gradient(ctx.createLinearGradient(x - w, y, x + w, y), [
        [0, "#f1d1fe00"],
        [0.5, "#f9e2ff16"],
        [1, "#b1a1fc00"],
      ]);
      ctx.fillRect(x - w, y, w * 2, random() * 1.9 + 0.2);
    }
    for (const [start, top, len] of [
      [295, 42, 131],
      [-186, 132, 66],
    ]) {
      const end = start - len,
        low = top + len * 0.42;
      ctx.strokeStyle = gradient(ctx.createLinearGradient(start, top, end, low), [
        [0, "#e7d8ff00"],
        [1, "#e6d9ffbb"],
      ]);
      ctx.lineWidth = 0.72;
      ctx.beginPath();
      ctx.moveTo(start, top);
      ctx.lineTo(end, low);
      ctx.stroke();
      dot(end, low, 1, "#fffeff");
    }
  }
  function ridge(left, right, height, fill, line, step = 2) {
    ctx.beginPath();
    ctx.moveTo(left, 570);
    for (let x = left; x <= right + step; x += step) ctx.lineTo(x, height(x));
    ctx.lineTo(right + step, 570);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (line) {
      ctx.lineWidth = 0.8;
      ctx.strokeStyle = line;
      ctx.stroke();
    }
  }
  function hills(left, right) {
    for (let i = 0; i < 5; i++) {
      const fill = ["#9783bc", "#7267a3", "#524e88", "#39386a", "#252853"][i];
      const z = i * 7.43;
      const height = (x) =>
        326 +
        i * 12 -
        Math.min(1, Math.abs(x) * 0.003) * 51 +
        26 * texture(x / 150 + z, 2.9 + z) +
        (10 + Math.abs(x) * 0.027) * Math.sin(x / 46 + z * 3.5) +
        random() * 2;
      ridge(left, right, height, fill, "#cec7ff38", 0.9);
    }
    ctx.fillStyle = gradient(ctx.createLinearGradient(0, 321, 0, 393), [
      [0, "#ffcfe300"],
      [1, "#ebadd991"],
    ]);
    ctx.fillRect(left, 321, right - left, 72);
    // Reflections break into short strokes on the water.
    ctx.fillStyle = gradient(ctx.createLinearGradient(0, 375, 0, 560), [
      [0, "#8f84c3"],
      [0.48, "#353766"],
      [1, "#0a1022"],
    ]);
    ctx.fillRect(left, 375, right - left, 190);
    for (let i = 0; i < 3500; i++) {
      let x = (random() - 0.5) * 835,
        y = random() * 152;
      ctx.fillStyle = random() < 0.34 ? "#13154145" : "#f1ccfd4a";
      ctx.fillRect(x, y + 375, random() * (17 + y * 0.1), random() * 0.85);
    }
    for (let i = 0; i < 900; i++) {
      let y = random() * 144,
        x = (random() + random() - 1) * (61 + y * 0.45),
        w = random() * (9 + y * 0.12);
      ctx.fillStyle = "rgba(254,226,255," + random() * (1 - y / 147) * 0.85 + ")";
      ctx.fillRect(x - w / 2, 375 + y, w, random() * 1.5);
    }
  }
  function walker(x, y) {
    ctx.save();
    ctx.translate(x, y);
    ctx.fillStyle = "#0b1023";
    ctx.fill(
      new Path2D(
        "M-2 -42 L-2 -39 Q-8 -38 -8 -34 L-9 -21 L-7.6 -18 L-6 -18 L-5 -29 L-5 -22 L-7 -14 L-5.8 -14 L-5.5 -3 L-7 0 L-2.6 0 L-2 -7 L0 -16 L3 -6 L3 -1 L8 0 L7 -2 L6 -3 L5 -19 L7 -18 L8 -19 L7 -32 Q7 -37 2 -39 L2 -42 Z",
      ),
    );
    ctx.beginPath();
    ctx.ellipse(0, -44, 3.8, 4.8, -0.1, 0, TAU);
    ctx.fill();
    ctx.restore();
  }
  function banks(left, right) {
    // Silk contour lines trace the terrain at each side.
    for (let k = 0; k < 2; k++) {
      const side = k ? 1 : -1;
      const edge = side < 0 ? -left : right;
      ctx.save();
      ctx.scale(side, 1);
      const hill = (x, u) =>
        410 -
        Math.min(x, 400) * 0.24 +
        41 * Math.sin(x / 70 + u * 2 + k * 0.9) +
        15 * Math.sin(x / 33 - u * 1.25) +
        11 * texture(x * 0.016 + u * 0.5, 2.3 + k) +
        u * 175;
      for (let i = 0; i < 64; i++) {
        const u = i / 63;
        const start = Math.max(3, 58 - 84 * u);
        const wave = (x) => hill(x, u) + Math.max(0, (124 - x) * 0.57);
        const fog = gradient(ctx.createLinearGradient(0, 0, 250, 0), [
          [0, "#18183100"],
          [0.4, "#1e204800"],
          [0.72, "#191d40aa"],
          [1, "#10172e"],
        ]);
        if (i === 0) ridge(start, edge + 10, wave, fog, null);
        ctx.beginPath();
        for (let x = start; x <= edge + 4; x += 1.5) ctx.lineTo(x, wave(x));
        ctx.strokeStyle = gradient(ctx.createLinearGradient(8, 0, 345, 0), [
          [0, "#c0b8ff00"],
          [0.29, "#c4a1ff33"],
          [0.64, "#b79afaab"],
          [1, "#76c8fc63"],
        ]);
        ctx.lineWidth = i % 6 === 0 ? 1.2 : 0.62;
        ctx.stroke();
      }
      ctx.restore();
    }
    const rock = (x) =>
      x < 0
        ? 391 + -x * 0.18 + 5 * Math.sin(x / 29) + 24 * Math.max(0, (-x - 41) / 53)
        : 391 + 2 * Math.sin(x / 17) + Math.min(90, Math.max(0, x - 18) * 0.88);
    ridge(
      -270,
      right,
      (x) => rock(x) + texture(x / 14, 1.4) * 4 + random() * 1.7,
      "#0c1024",
      "#b497db9e",
      0.75,
    );
    walker(0, 392);
    for (let i = 0; i < 320; i++) {
      let x = 165 * (random() - 0.6),
        y = rock(x);
      ctx.beginPath();
      ctx.moveTo(x, y + 1);
      ctx.lineTo(x + random() * 3 - 1.8, y - random() * 6);
      ctx.lineWidth = 0.8;
      ctx.strokeStyle = "#0d1126";
      ctx.stroke();
    }
    // An airy braided signal crosses the foreground.
    for (let i = 0; i < 74; i++) {
      const t = i / 73;
      ctx.beginPath();
      for (let x = left; x < right + 2; x += 2) {
        const y =
          450 +
          144 * t +
          (41 + 55 * t) * Math.sin(x * 0.008 - t * 3.4 + 0.7) +
          21 * Math.sin(x * 0.018 + 1.51 + 2.4 * t) -
          Math.min(1, Math.abs(x) / 272) * 54 +
          8 * noise(x / 90, 2 * t + 7);
        ctx.lineTo(x, y);
      }
      ctx.lineWidth = i % 7 ? 0.66 : 1.05;
      ctx.strokeStyle = gradient(ctx.createLinearGradient(-490, 0, 400, 0), [
        [0, "#6a7ef952"],
        [0.27, "#9f91fbb0"],
        [0.52, "#b9aafe39"],
        [0.84, "#9992f491"],
        [1, "#5bcde281"],
      ]);
      ctx.stroke();
    }
  }
  function paint() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h || last === w + ":" + h) return;
    last = w + ":" + h;
    state = 713;
    const ratio = Math.min(2, Math.max(1.2, window.devicePixelRatio));
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const mobile = w <= 720,
      scale = h / 560,
      x = w * (mobile ? 0.5 : 0.738);
    const left = -x / scale - 4,
      right = (w - x) / scale + 4;
    ctx.setTransform(ratio * scale, 0, 0, ratio * scale, ratio * x, 0);
    sky(left, right, 375);
    hills(left, right);
    banks(left, right);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (!mobile) {
      ctx.fillStyle = gradient(ctx.createLinearGradient(0, 0, w, 0), [
        [0, "#090d19"],
        [0.19, "#090d19fc"],
        [0.32, "#090d19ea"],
        [0.46, "#090d19a6"],
        [0.61, "#090d1909"],
        [0.74, "#090d1900"],
        [1, "#090d1933"],
      ]);
      ctx.fillRect(0, 0, w, h);
    }
    ctx.fillStyle = gradient(ctx.createLinearGradient(0, 0, 0, h), [
      [0, mobile ? "#090d19" : "#090d1922"],
      [0.2, "#090d1900"],
      [0.76, "#090d1900"],
      [0.96, "#090d19dc"],
      [1, "#090d19"],
    ]);
    ctx.fillRect(0, 0, w, h);
  }
  paint();
  let handle;
  new ResizeObserver(() => {
    clearTimeout(handle);
    handle = setTimeout(paint, 90);
  }).observe(canvas);
})();
