/* =============================================================
   Animated "forecast → decide → adapt" strip (sits above Research Focus)
   -------------------------------------------------------------
   At each decision epoch a fan of possible future scenarios is
   generated (probabilistic forecast). A decision is made today
   based on that fan, one future is then realised, and a new fan
   of scenarios is generated from the new state — and so on.
   ============================================================= */
(function () {
  "use strict";

  var CFG = {
    nScenarios: 70,          // scenario paths per fan
    nDecisions: 4,           // decision epochs per cycle
    step: 5,                 // px between path points
    fanColor: "32,128,141",  // Turquoise 500 (rgb)
    pathColor: "#114F56",    // Turquoise 700 – realised trajectory
    nodeFill: "#FAF8F5",
    nodeStroke: "#20808D",
    labelColor: "rgba(17,79,86,0.8)",
    tGrow: 1700,             // ms: forecast fan grows
    tDecide: 800,            // ms: decision pulse
    tRealise: 1000,          // ms: realised path drawn, fan fades
    tHold: 2200,             // ms: hold at end of cycle
    tFadeOut: 1200           // ms: fade everything, restart
  };

  function randn() {         // standard normal (Box–Muller)
    var u = 1 - Math.random(), v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function ease(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }

  function init() {
    var band = document.querySelector(".scenario-band");
    if (!band) return;

    var canvas = document.createElement("canvas");
    canvas.className = "scenario-canvas";
    canvas.setAttribute("aria-hidden", "true");
    band.appendChild(canvas);
    var ctx = canvas.getContext("2d");

    var W = 0, H = 0, dpr = 1;
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // ----- state -----
    var xs, fans, realised, nodes, stage, phase, tPhase, globalAlpha;

    function resize() {
      var r = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = r.width; H = r.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      reset();
    }

    // Decision epochs spread left → right
    function reset() {
      xs = [];
      for (var k = 0; k <= CFG.nDecisions; k++) {
        xs.push(W * (0.08 + k * (0.86 / CFG.nDecisions)));
      }
      fans = [];        // {paths:[[x,y]...], alpha, grow}
      realised = [];    // [{pts, prog}]
      nodes = [{ x: xs[0], y: H * (0.45 + 0.1 * (Math.random() - 0.5)), pulse: 0 }];
      stage = 0; phase = "grow"; tPhase = 0; globalAlpha = 1;
      fans.push(makeFan(nodes[0].x, nodes[0].y));
    }

    // Probabilistic forecast: mean-reverting random walks with growing spread
    function makeFan(x0, y0) {
      var paths = [], sigma = H * 0.024, mid = H * 0.5;
      var drift = (Math.random() - 0.5) * H * 0.002;
      for (var i = 0; i < CFG.nScenarios; i++) {
        var pts = [[x0, y0]], y = y0;
        for (var x = x0 + CFG.step; x <= W + CFG.step; x += CFG.step) {
          y += drift + sigma * randn() + 0.006 * (mid - y);
          if (y < H * 0.08) y = H * 0.16 - y;          // soft reflect at edges
          if (y > H * 0.92) y = H * 1.84 - y;
          pts.push([x, y]);
        }
        paths.push(pts);
      }
      return { paths: paths, alpha: 1, grow: 0 };
    }

    // ----- drawing -----
    function drawFan(f) {
      if (f.alpha <= 0.01) return;
      var x0 = f.paths[0][0][0];
      var xMax = x0 + (W - x0) * ease(Math.min(f.grow, 1));
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(" + CFG.fanColor + "," + (0.14 * f.alpha * globalAlpha) + ")";
      for (var i = 0; i < f.paths.length; i++) {
        var p = f.paths[i];
        ctx.beginPath();
        ctx.moveTo(p[0][0], p[0][1]);
        for (var j = 1; j < p.length && p[j][0] <= xMax; j++) ctx.lineTo(p[j][0], p[j][1]);
        ctx.stroke();
      }
    }

    function drawRealised() {
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = CFG.pathColor;
      ctx.globalAlpha = 0.85 * globalAlpha;
      ctx.lineJoin = "round";
      for (var r = 0; r < realised.length; r++) {
        var s = realised[r], n = Math.max(2, Math.floor(s.pts.length * ease(Math.min(s.prog, 1))));
        ctx.beginPath();
        ctx.moveTo(s.pts[0][0], s.pts[0][1]);
        for (var j = 1; j < n; j++) ctx.lineTo(s.pts[j][0], s.pts[j][1]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    function drawNodes() {
      ctx.font = "italic 13px Newsreader, Georgia, serif";
      ctx.textAlign = "center";
      for (var k = 0; k < nodes.length; k++) {
        var nd = nodes[k];
        // pulse ring while deciding
        if (nd.pulse > 0 && nd.pulse < 1) {
          ctx.beginPath();
          ctx.arc(nd.x, nd.y, 6 + 16 * nd.pulse, 0, 2 * Math.PI);
          ctx.strokeStyle = "rgba(" + CFG.fanColor + "," + (0.5 * (1 - nd.pulse) * globalAlpha) + ")";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
        ctx.globalAlpha = globalAlpha;
        ctx.beginPath();
        ctx.arc(nd.x, nd.y, 5.5, 0, 2 * Math.PI);
        ctx.fillStyle = CFG.nodeFill;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = CFG.nodeStroke;
        ctx.stroke();
        ctx.fillStyle = CFG.labelColor;
        ctx.fillText(k === 0 ? "decide today" : "decision " + (k + 1), nd.x, nd.y - 14);
        ctx.globalAlpha = 1;
      }
    }

    function render() {
      ctx.clearRect(0, 0, W, H);
      for (var i = 0; i < fans.length; i++) drawFan(fans[i]);
      drawRealised();
      drawNodes();
    }

    // ----- state machine -----
    function update(dt) {
      tPhase += dt;
      var fan = fans[fans.length - 1], node = nodes[nodes.length - 1];

      if (phase === "grow") {
        fan.grow = tPhase / CFG.tGrow;
        if (tPhase >= CFG.tGrow) { phase = "decide"; tPhase = 0; }

      } else if (phase === "decide") {
        node.pulse = tPhase / CFG.tDecide;
        if (tPhase >= CFG.tDecide) {
          node.pulse = 0;
          // one scenario is realised up to the next decision epoch
          var pick = fan.paths[Math.floor(Math.random() * fan.paths.length)];
          var xEnd = xs[stage + 1], seg = [];
          for (var j = 0; j < pick.length && pick[j][0] <= xEnd; j++) seg.push(pick[j]);
          realised.push({ pts: seg, prog: 0 });
          phase = "realise"; tPhase = 0;
        }

      } else if (phase === "realise") {
        var s = realised[realised.length - 1];
        s.prog = tPhase / CFG.tRealise;
        fan.alpha = Math.max(0.12, 1 - tPhase / CFG.tRealise);   // old fan leaves a faint ghost
        for (var f = 0; f < fans.length - 1; f++) fans[f].alpha = Math.max(0, fans[f].alpha - dt / 1500);
        if (tPhase >= CFG.tRealise) {
          stage++;
          var last = s.pts[s.pts.length - 1];
          if (stage < CFG.nDecisions) {
            nodes.push({ x: last[0], y: last[1], pulse: 0 });
            fans.push(makeFan(last[0], last[1]));
            phase = "grow";
          } else {
            phase = "hold";
          }
          tPhase = 0;
        }

      } else if (phase === "hold") {
        if (tPhase >= CFG.tHold) { phase = "fade"; tPhase = 0; }

      } else if (phase === "fade") {
        globalAlpha = 1 - tPhase / CFG.tFadeOut;
        if (tPhase >= CFG.tFadeOut) reset();
      }
    }

    var last = null;
    function loop(ts) {
      if (last === null) last = ts;
      var dt = Math.min(ts - last, 50);   // avoid jumps after tab switch
      last = ts;
      update(dt);
      render();
      requestAnimationFrame(loop);
    }

    resize();
    if (window.ResizeObserver) new ResizeObserver(function () { resize(); }).observe(canvas);

    if (reduced) {           // static frame: one full forecast fan from today
      fans[0].grow = 1;
      render();
    } else {
      requestAnimationFrame(loop);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
