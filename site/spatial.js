(() => {
  const canvas = document.querySelector("#world3d-canvas");
  const visual = canvas?.closest(".hero-visual");
  const context = canvas?.getContext("2d", { alpha: true });
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const finePointer = window.matchMedia("(pointer: fine)").matches;

  if (canvas && visual && context) {
    let width = 0;
    let height = 0;
    let frame = 0;
    let visible = true;
    let pointerX = 0;
    let pointerY = 0;
    let targetX = 0;
    let targetY = 0;
    let dragStart = null;
    const faces = [
      { points: [[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]], shade: 1.0 },
      { points: [[-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]], shade: .45 },
      { points: [[-1,-1,-1],[-1,1,-1],[-1,1,1],[-1,-1,1]], shade: .7 },
      { points: [[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]], shade: .6 },
      { points: [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1]], shade: .82 },
      { points: [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], shade: .52 }
    ];

    function resize() {
      const bounds = canvas.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, bounds.width);
      height = Math.max(1, bounds.height);
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      if (reducedMotion) draw(performance.now());
    }

    function rotate(point, yaw, pitch, roll) {
      const [x, y, z] = point;
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const cr = Math.cos(roll), sr = Math.sin(roll);
      const x1 = x * cy - z * sy;
      const z1 = x * sy + z * cy;
      const y2 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      return [x1 * cr - y2 * sr, x1 * sr + y2 * cr, z2];
    }

    function project(point, scale, yaw, pitch, roll) {
      const [x, y, z] = rotate(point, yaw, pitch, roll);
      const focal = Math.max(width, height) * 1.55;
      const depth = focal / (focal + z * scale);
      return { x: width / 2 + x * scale * depth, y: height / 2 + y * scale * depth, z, depth };
    }

    function line3d(a, b, color, thickness, scale, yaw, pitch, roll, dash = []) {
      const p1 = project(a, scale, yaw, pitch, roll);
      const p2 = project(b, scale, yaw, pitch, roll);
      context.beginPath();
      context.moveTo(p1.x, p1.y);
      context.lineTo(p2.x, p2.y);
      context.strokeStyle = color;
      context.lineWidth = thickness * Math.min(p1.depth, p2.depth);
      context.setLineDash(dash);
      context.stroke();
      context.setLineDash([]);
    }

    function cube(center, side, color, scale, yaw, pitch, roll, time) {
      const half = side / 2;
      const polygons = [];
      for (const face of faces) {
        const points = face.points.map(([x, y, z]) => project([
          center[0] + x * half,
          center[1] + y * half,
          center[2] + z * half
        ], scale, yaw, pitch, roll));
        polygons.push({ points, z: points.reduce((sum, point) => sum + point.z, 0) / points.length, shade: face.shade });
      }
      polygons.sort((a, b) => b.z - a.z);
      for (const poly of polygons) {
        context.beginPath();
        poly.points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
        context.closePath();
        context.fillStyle = color + Math.round(10 + poly.shade * 28).toString(16).padStart(2, "0");
        context.strokeStyle = color + "a0";
        context.lineWidth = .75;
        context.shadowColor = color + "76";
        context.shadowBlur = 9 + 2 * Math.sin(time * .0015 + center[0]);
        context.fill();
        context.stroke();
      }
      context.shadowBlur = 0;
    }

    function orbit(cx, cy, cz, radius, color, scale, yaw, pitch, roll, tilt = 0) {
      context.beginPath();
      for (let step = 0; step <= 100; step += 1) {
        const angle = (step / 100) * Math.PI * 2;
        const point = project([
          cx + Math.cos(angle) * radius,
          cy + Math.sin(angle) * radius * Math.cos(tilt),
          cz + Math.sin(angle) * radius * Math.sin(tilt)
        ], scale, yaw, pitch, roll);
        if (step === 0) context.moveTo(point.x, point.y);
        else context.lineTo(point.x, point.y);
      }
      context.strokeStyle = color;
      context.lineWidth = 1;
      context.setLineDash([2, 7]);
      context.stroke();
      context.setLineDash([]);
    }

    function draw(time) {
      if (!context) return;
      context.clearRect(0, 0, width, height);
      if (!width || !height) return;
      pointerX += (targetX - pointerX) * (reducedMotion ? 1 : .045);
      pointerY += (targetY - pointerY) * (reducedMotion ? 1 : .045);
      const size = Math.min(width / 590, height / 390, 1.12);
      const yaw = .39 + pointerX * .42 + (window.scrollY / Math.max(1, document.documentElement.scrollHeight)) * .34 + (reducedMotion ? 0 : Math.sin(time * .00025) * .04);
      const pitch = -.14 + pointerY * .32;
      const roll = -.06 + pointerX * .07;
      const lime = "#d9e8b2";
      const mint = "#9debd1";
      const blue = "#93cddd";

      const ringPulse = Math.sin(time * .0011) * 4;
      orbit(-175, -5, 0, 75 + ringPulse, lime + "5d", size, yaw, pitch, roll, .8);
      orbit(0, 4, -8, 100 - ringPulse, mint + "54", size, yaw, pitch, roll, -.94);
      orbit(174, -3, 0, 67 + ringPulse, blue + "5a", size, yaw, pitch, roll, .56);

      const cells = [];
      const addMatrix = (cx, cols, rows, depth, side, color, phase) => {
        for (let z = 0; z < depth; z += 1) for (let y = 0; y < rows; y += 1) for (let x = 0; x < cols; x += 1) {
          const bob = reducedMotion ? 0 : Math.sin(time * .0013 + phase + x * .8 + y * .45 + z * .7) * 2.2;
          cells.push({ center: [cx + (x - (cols - 1) / 2) * side * 1.14, (y - (rows - 1) / 2) * side * 1.14 + bob, (z - (depth - 1) / 2) * side * 1.14], side, color });
        }
      };
      addMatrix(-175, 2, 2, 2, 23, lime, 0);
      addMatrix(0, 3, 3, 2, 19, mint, 2);
      addMatrix(175, 2, 2, 1, 23, blue, 4);

      for (const cell of cells) cube(cell.center, cell.side, cell.color, size, yaw, pitch, roll, time);

      const links = [[-126, -78], [78, 125]];
      links.forEach(([from, to], index) => {
        const lift = index === 0 ? -74 : -62;
        line3d([from, lift, 0], [to, lift, 0], index === 0 ? lime + "66" : mint + "66", 1.2, size, yaw, pitch, roll, [3, 6]);
        const phase = ((time * .00023 + index * .48) % 1 + 1) % 1;
        const x = from + (to - from) * phase;
        const point = project([x, lift, 0], size, yaw, pitch, roll);
        context.beginPath();
        context.arc(point.x, point.y, 2.3 + Math.sin(time * .004) * .5, 0, Math.PI * 2);
        context.fillStyle = index === 0 ? lime : mint;
        context.shadowColor = context.fillStyle;
        context.shadowBlur = 16;
        context.fill();
        context.shadowBlur = 0;
      });

      const labels = [[-175, "INPUT TENSOR"], [0, "WEIGHT FIELD"], [175, "ACTIVATION"]];
      labels.forEach(([x, label], index) => {
        const point = project([x, 89, 0], size, yaw, pitch, roll);
        context.fillStyle = [lime, mint, blue][index] + "d0";
        context.font = "8px Cascadia Code, Consolas, monospace";
        context.textAlign = "center";
        context.fillText(label, point.x, point.y);
      });

      if (!reducedMotion && visible && !document.hidden) frame = window.requestAnimationFrame(draw);
    }

    function requestDraw() {
      if (reducedMotion) draw(performance.now());
      else if (visible && !document.hidden && !frame) frame = window.requestAnimationFrame((time) => { frame = 0; draw(time); });
    }

    visual.addEventListener("pointermove", (event) => {
      const bounds = visual.getBoundingClientRect();
      targetX = (event.clientX - bounds.left) / bounds.width - .5;
      targetY = (event.clientY - bounds.top) / bounds.height - .5;
      if (reducedMotion) requestDraw();
    });
    visual.addEventListener("pointerleave", () => { targetX = 0; targetY = 0; });
    visual.addEventListener("pointerdown", (event) => {
      if (event.pointerType !== "touch") return;
      dragStart = { x: event.clientX, y: event.clientY, yaw: targetX, pitch: targetY };
    });
    visual.addEventListener("pointermove", (event) => {
      if (event.pointerType !== "touch" || !dragStart) return;
      targetX = Math.max(-.8, Math.min(.8, dragStart.yaw + (event.clientX - dragStart.x) / Math.max(width, 1)));
      targetY = Math.max(-.8, Math.min(.8, dragStart.pitch + (event.clientY - dragStart.y) / Math.max(height, 1)));
      if (reducedMotion) requestDraw();
    });
    visual.addEventListener("pointerup", () => { dragStart = null; });
    visual.addEventListener("pointercancel", () => { dragStart = null; });

    resize();
    window.addEventListener("resize", resize, { passive: true });
    window.addEventListener("scroll", requestDraw, { passive: true });
    document.addEventListener("visibilitychange", requestDraw);
    if ("IntersectionObserver" in window) {
      const sceneObserver = new IntersectionObserver((entries) => {
        visible = entries.some((entry) => entry.isIntersecting);
        if (visible) requestDraw();
        else if (frame) { window.cancelAnimationFrame(frame); frame = 0; }
      }, { rootMargin: "120px" });
      sceneObserver.observe(visual);
    }
    if (!reducedMotion) requestDraw();
    else draw(performance.now());
  }

  if (finePointer && !reducedMotion) {
    const spatialTargets = document.querySelectorAll(
      ".feature-card, .support-table-wrap, .stack-diagram, .install-panel, .code-panel, .closing-cta, .docs-section"
    );
    spatialTargets.forEach((element) => {
      element.addEventListener("pointermove", (event) => {
        const bounds = element.getBoundingClientRect();
        const x = (event.clientX - bounds.left) / bounds.width;
        const y = (event.clientY - bounds.top) / bounds.height;
        element.style.setProperty("--spatial-y", ((x - .5) * 8).toFixed(2) + "deg");
        element.style.setProperty("--spatial-x", ((.5 - y) * 7).toFixed(2) + "deg");
        element.style.setProperty("--light-x", (x * 100).toFixed(1) + "%");
        element.style.setProperty("--light-y", (y * 100).toFixed(1) + "%");
      });
      element.addEventListener("pointerleave", () => {
        element.style.setProperty("--spatial-x", "0deg");
        element.style.setProperty("--spatial-y", "0deg");
      });
    });
  }
})();
