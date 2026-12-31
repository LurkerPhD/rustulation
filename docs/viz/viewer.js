/* global THREE */
/**
 * Rustulation (仿真锈) Interactive 2D/3D WebGL & Benchmark Curve Viewer.
 * Pure vanilla ES6 + vendored Three.js r128 UMD global `THREE`.
 * Works identically on static Pages hosts and local `python3 -m http.server`.
 */
(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // 1. Scientific Colormaps (Turbo, Viridis, Coolwarm, Inferno, Grayscale)
  // ---------------------------------------------------------------------------
  const COLORMAP_STOPS = {
    Turbo: [
      [0.18995, 0.07176, 0.23217],
      [0.27628, 0.42118, 0.89123],
      [0.15844, 0.73551, 0.92305],
      [0.19659, 0.94901, 0.59466],
      [0.64362, 0.98999, 0.23356],
      [0.93301, 0.81236, 0.22667],
      [0.98360, 0.49291, 0.12849],
      [0.81608, 0.18462, 0.01809],
      [0.47960, 0.01583, 0.01055],
    ],
    Viridis: [
      [0.26700, 0.00487, 0.32942],
      [0.28262, 0.14093, 0.45752],
      [0.25394, 0.26525, 0.52998],
      [0.20676, 0.37176, 0.55312],
      [0.16363, 0.47113, 0.55815],
      [0.12757, 0.56695, 0.55056],
      [0.26694, 0.74875, 0.44057],
      [0.56550, 0.84243, 0.26288],
      [0.99325, 0.90616, 0.14394],
    ],
    Coolwarm: [
      [0.22981, 0.29872, 0.75368],
      [0.38301, 0.50942, 0.91739],
      [0.55295, 0.68893, 0.99538],
      [0.72219, 0.81395, 0.97657],
      [0.86540, 0.86541, 0.86539],
      [0.95885, 0.76977, 0.67801],
      [0.95800, 0.60284, 0.48178],
      [0.87000, 0.38028, 0.30213],
      [0.70567, 0.01556, 0.15023],
    ],
    Inferno: [
      [0.00146, 0.00047, 0.01387],
      [0.12115, 0.04687, 0.28564],
      [0.34150, 0.06233, 0.42942],
      [0.54172, 0.13562, 0.41580],
      [0.73568, 0.21591, 0.33025],
      [0.89197, 0.34770, 0.19724],
      [0.97669, 0.54990, 0.03915],
      [0.98762, 0.77559, 0.18480],
      [0.98836, 0.99836, 0.64492],
    ],
    Grayscale: [
      [0.12, 0.13, 0.15],
      [0.34, 0.35, 0.38],
      [0.56, 0.57, 0.60],
      [0.78, 0.79, 0.81],
      [0.96, 0.97, 0.98],
    ],
  };

  function sampleColormap(name, t) {
    const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.Turbo;
    const clamped = t < 0 ? 0 : t > 1 ? 1 : Number.isFinite(t) ? t : 0.5;
    const scaled = clamped * (stops.length - 1);
    const i0 = Math.floor(scaled);
    const i1 = Math.min(stops.length - 1, i0 + 1);
    const f = scaled - i0;
    const c0 = stops[i0];
    const c1 = stops[i1];
    return [
      c0[0] + (c1[0] - c0[0]) * f,
      c0[1] + (c1[1] - c0[1]) * f,
      c0[2] + (c1[2] - c0[2]) * f,
    ];
  }

  function colormapVerticalCss(name) {
    const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.Turbo;
    const cssStops = [];
    for (let i = 0; i < stops.length; i++) {
      const c = stops[stops.length - 1 - i];
      const pct = ((i / (stops.length - 1)) * 100).toFixed(1);
      cssStops.push(
        `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)}) ${pct}%`
      );
    }
    return `linear-gradient(to bottom, ${cssStops.join(", ")})`;
  }

  function formatNumber(v) {
    if (!Number.isFinite(v)) return "0";
    const abs = Math.abs(v);
    if (abs === 0) return "0";
    if (abs >= 1e5 || abs < 1e-3) return v.toExponential(2);
    if (abs >= 100) return v.toFixed(1);
    if (abs >= 1) return v.toFixed(3);
    return v.toPrecision(3);
  }

  // ---------------------------------------------------------------------------
  // 2. Global Viewer State
  // ---------------------------------------------------------------------------
  const state = {
    manifest: null,
    filteredEntries: [],
    activeCategory: "all",
    activeScene: null,
    activeSceneFile: null,
    scalarIndex: 0,
    colormap: "Turbo",
    deformScale: 1.0,
    autoDispUnit: 1.0,
    showWireframe: true,
    showAxes: true,
    showLoads: true,
    showVectors: true,
    xraySolid: false,
    clipPct: [100, 100, 100],
    // Animation / modal state
    frameIndex: 0,
    frameCount: 1,
    isPlaying: false,
    playSpeed: 1.0,
    modalModeIndex: 0,
    modalPhase: 0.0,
    lastAnimTs: 0,
    frameAccumulator: 0,
    // Curves
    activeCurveIndex: 0,
    // Scene bounding box
    sceneBounds: {
      min: new THREE.Vector3(-1, -1, -1),
      max: new THREE.Vector3(1, 1, 1),
      center: new THREE.Vector3(0, 0, 0),
      radius: 1.732,
    },
  };

  // ---------------------------------------------------------------------------
  // 3. DOM References
  // ---------------------------------------------------------------------------
  const dom = {
    host: document.getElementById("webgl-host"),
    subtitle: document.getElementById("active-subtitle"),
    themeToggle: document.getElementById("theme-toggle-btn"),
    orbitHint: document.getElementById("orbit-hint"),
    overlay: document.getElementById("viewport-overlay"),
    overlayTitle: document.getElementById("overlay-title"),
    overlayMsg: document.getElementById("overlay-msg"),
    overlayCmd: document.getElementById("overlay-cmd"),

    btnWireframe: document.getElementById("btn-wireframe"),
    btnAxes: document.getElementById("btn-axes"),
    btnLoads: document.getElementById("btn-loads"),
    btnXray: document.getElementById("btn-xray"),
    btnVectors: document.getElementById("btn-vectors"),
    loadLegendHud: document.getElementById("load-legend-hud"),

    cbHud: document.getElementById("colorbar-hud"),
    cbTitle: document.getElementById("cb-title"),
    cbBar: document.getElementById("cb-bar"),
    cbMax: document.getElementById("cb-max"),
    cbMid: document.getElementById("cb-mid"),
    cbMin: document.getElementById("cb-min"),

    scalarSelect: document.getElementById("scalar-select"),
    colormapSelect: document.getElementById("colormap-select"),
    deformCtrl: document.getElementById("deform-ctrl"),
    deformSlider: document.getElementById("deform-slider"),
    deformVal: document.getElementById("deform-val"),
    modeCtrl: document.getElementById("mode-ctrl"),
    modeSelect: document.getElementById("mode-select"),

    clipX: document.getElementById("clip-x"),
    clipY: document.getElementById("clip-y"),
    clipZ: document.getElementById("clip-z"),
    clipXVal: document.getElementById("clip-x-val"),
    clipYVal: document.getElementById("clip-y-val"),
    clipZVal: document.getElementById("clip-z-val"),
    btnClipReset: document.getElementById("btn-clip-reset"),

    animBar: document.getElementById("anim-bar"),
    btnPlay: document.getElementById("btn-play"),
    btnPrevFrame: document.getElementById("btn-prev-frame"),
    btnNextFrame: document.getElementById("btn-next-frame"),
    frameSlider: document.getElementById("frame-slider"),
    speedSelect: document.getElementById("speed-select"),
    animReadout: document.getElementById("anim-readout"),

    catPills: document.getElementById("cat-pills"),
    caseCountTag: document.getElementById("case-count-tag"),
    caseDropdown: document.getElementById("case-dropdown"),
    caseList: document.getElementById("case-list"),

    sumTitle: document.getElementById("sum-title"),
    sumBadges: document.getElementById("sum-badges"),
    sumModel: document.getElementById("sum-model"),
    sumComputed: document.getElementById("sum-computed"),
    sumReference: document.getElementById("sum-reference"),
    sumCmd: document.getElementById("sum-cmd"),
    btnCopyCmd: document.getElementById("btn-copy-cmd"),
    btnVtuDownload: document.getElementById("btn-vtu-download"),
    btnCopyLink: document.getElementById("btn-copy-link"),

    curveTabs: document.getElementById("curve-tabs"),
    curveCanvas: document.getElementById("curve-canvas"),
    curveCanvasWrap: document.getElementById("curve-canvas-wrap"),
    curveLegend: document.getElementById("curve-legend"),
    curveCursorTag: document.getElementById("curve-cursor-tag"),
  };

  function showOverlay(title, msg, cmd) {
    dom.overlayTitle.textContent = title;
    dom.overlayMsg.textContent = msg;
    if (cmd) {
      dom.overlayCmd.textContent = cmd;
      dom.overlayCmd.style.display = "block";
    } else {
      dom.overlayCmd.style.display = "none";
    }
    dom.overlay.classList.remove("hidden");
  }

  function hideOverlay() {
    dom.overlay.classList.add("hidden");
  }

  // ---------------------------------------------------------------------------
  // 4. Three.js Renderer, Scene, Lights, Clipping Planes & Custom Orbit Control
  // ---------------------------------------------------------------------------
  let renderer = null;
  let threeScene = null;
  let camera = null;
  let contentGroup = null;
  let helperGroup = null;
  let spriteTexture = null;

  // Dynamic object handles for active scene
  let meshObject = null;
  let meshWireframe = null;
  let meshAuxWireframe = null;
  let crackSurfaceMesh = null;
  let crackFrontLine = null;
  let particlePoints = null;
  let particleBox = null;
  let vectorGroup = null;
  let loadGroup = null;

  // Three orthogonal local clipping planes (X, Y, Z)
  const clipPlanes = [
    new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e9),
    new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e9),
  ];

  // Smooth spherical orbit controller state
  const orbit = {
    target: new THREE.Vector3(0, 0, 0),
    targetGoal: new THREE.Vector3(0, 0, 0),
    radius: 4.0,
    radiusGoal: 4.0,
    theta: Math.PI * 0.25,
    thetaGoal: Math.PI * 0.25,
    phi: Math.PI * 0.35,
    phiGoal: Math.PI * 0.35,
    dragging: false,
    mode: "none", // "orbit" | "pan"
    lastX: 0,
    lastY: 0,
    pinchDist: 0,
  };

  function createParticleSpriteTexture() {
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    const cx = size * 0.5;
    const cy = size * 0.5;
    const r = size * 0.46;

    const grad = ctx.createRadialGradient(
      cx - r * 0.3,
      cy - r * 0.3,
      r * 0.08,
      cx,
      cy,
      r
    );
    grad.addColorStop(0.0, "rgba(255,255,255,1.0)");
    grad.addColorStop(0.55, "rgba(235,235,235,0.98)");
    grad.addColorStop(0.88, "rgba(170,170,170,0.92)");
    grad.addColorStop(1.0, "rgba(120,120,120,0.0)");

    ctx.clearRect(0, 0, size, size);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();

    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }

  function initWebGL() {
    if (typeof THREE === "undefined") {
      showOverlay(
        "Three.js 未加载",
        "未能加载 vendor/three.min.js。请确认 docs/viz/vendor/three.min.js 存在且通过 HTTP 服务访问。",
        "python3 -m http.server -d docs/viz 8080"
      );
      return false;
    }

    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
    } catch (err) {
      showOverlay(
        "WebGL 不可用",
        "当前浏览器环境不支持 WebGL 渲染上下文：" + String(err),
        null
      );
      return false;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.localClippingEnabled = true;
    dom.host.appendChild(renderer.domElement);

    threeScene = new THREE.Scene();
    syncThreeBackground();

    camera = new THREE.PerspectiveCamera(38, 1.5, 0.01, 1000);

    // Balanced studio 3-point lighting for shaded 3D meshes
    const hemi = new THREE.HemisphereLight(0xffffff, 0x334155, 0.68);
    threeScene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 0.72);
    keyLight.position.set(5, 8, 7);
    threeScene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xcbd5e1, 0.42);
    fillLight.position.set(-6, -4, -5);
    threeScene.add(fillLight);

    contentGroup = new THREE.Group();
    helperGroup = new THREE.Group();
    threeScene.add(contentGroup);
    threeScene.add(helperGroup);

    spriteTexture = createParticleSpriteTexture();

    bindOrbitEvents(renderer.domElement);
    handleResize();

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        handleResize();
        renderCurveChart();
      });
      ro.observe(dom.host);
      ro.observe(dom.curveCanvasWrap);
    } else {
      window.addEventListener("resize", () => {
        handleResize();
        renderCurveChart();
      });
    }

    requestAnimationFrame(animateLoop);
    return true;
  }

  function syncThreeBackground() {
    if (!threeScene) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    threeScene.background = new THREE.Color(isDark ? 0x0b1220 : 0xe9eff7);
  }

  function handleResize() {
    if (!renderer || !camera) return;
    const rect = dom.host.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function bindOrbitEvents(canvas) {
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("mousedown", (e) => {
      orbit.dragging = true;
      orbit.lastX = e.clientX;
      orbit.lastY = e.clientY;
      const isPan = e.button === 2 || e.button === 1 || e.shiftKey;
      orbit.mode = isPan ? "pan" : "orbit";
    });

    window.addEventListener("mousemove", (e) => {
      if (!orbit.dragging) return;
      const dx = e.clientX - orbit.lastX;
      const dy = e.clientY - orbit.lastY;
      orbit.lastX = e.clientX;
      orbit.lastY = e.clientY;

      if (orbit.mode === "orbit") {
        orbit.thetaGoal -= dx * 0.008;
        orbit.phiGoal = Math.max(0.03, Math.min(Math.PI - 0.03, orbit.phiGoal - dy * 0.008));
      } else if (orbit.mode === "pan") {
        panCamera(dx, dy);
      }
    });

    window.addEventListener("mouseup", () => {
      orbit.dragging = false;
      orbit.mode = "none";
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const zoomFactor = Math.exp(e.deltaY * 0.0012);
        const minR = Math.max(state.sceneBounds.radius * 0.12, 1e-3);
        const maxR = Math.max(state.sceneBounds.radius * 22.0, 20.0);
        orbit.radiusGoal = Math.max(minR, Math.min(maxR, orbit.radiusGoal * zoomFactor));
      },
      { passive: false }
    );

    canvas.addEventListener("dblclick", () => {
      applyCameraPreset("reset");
    });

    // Touch controls: 1-finger orbit, 2-finger pinch zoom + pan
    canvas.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches.length === 1) {
          orbit.dragging = true;
          orbit.mode = "orbit";
          orbit.lastX = e.touches[0].clientX;
          orbit.lastY = e.touches[0].clientY;
        } else if (e.touches.length === 2) {
          orbit.dragging = true;
          orbit.mode = "pinch";
          const dx = e.touches[0].clientX - e.touches[1].clientX;
          const dy = e.touches[0].clientY - e.touches[1].clientY;
          orbit.pinchDist = Math.hypot(dx, dy);
          orbit.lastX = (e.touches[0].clientX + e.touches[1].clientX) * 0.5;
          orbit.lastY = (e.touches[0].clientY + e.touches[1].clientY) * 0.5;
        }
      },
      { passive: true }
    );

    canvas.addEventListener(
      "touchmove",
      (e) => {
        if (!orbit.dragging) return;
        e.preventDefault();
        if (e.touches.length === 1 && orbit.mode === "orbit") {
          const dx = e.touches[0].clientX - orbit.lastX;
          const dy = e.touches[0].clientY - orbit.lastY;
          orbit.lastX = e.touches[0].clientX;
          orbit.lastY = e.touches[0].clientY;
          orbit.thetaGoal -= dx * 0.009;
          orbit.phiGoal = Math.max(0.03, Math.min(Math.PI - 0.03, orbit.phiGoal - dy * 0.009));
        } else if (e.touches.length === 2) {
          const dx = e.touches[0].clientX - e.touches[1].clientX;
          const dy = e.touches[0].clientY - e.touches[1].clientY;
          const dist = Math.hypot(dx, dy);
          if (orbit.pinchDist > 1 && dist > 1) {
            const ratio = orbit.pinchDist / dist;
            const minR = Math.max(state.sceneBounds.radius * 0.12, 1e-3);
            const maxR = Math.max(state.sceneBounds.radius * 22.0, 20.0);
            orbit.radiusGoal = Math.max(minR, Math.min(maxR, orbit.radiusGoal * ratio));
          }
          orbit.pinchDist = dist;
          const mx = (e.touches[0].clientX + e.touches[1].clientX) * 0.5;
          const my = (e.touches[0].clientY + e.touches[1].clientY) * 0.5;
          panCamera(mx - orbit.lastX, my - orbit.lastY);
          orbit.lastX = mx;
          orbit.lastY = my;
        }
      },
      { passive: false }
    );

    canvas.addEventListener("touchend", () => {
      orbit.dragging = false;
      orbit.mode = "none";
    });
  }

  function panCamera(dx, dy) {
    if (!camera) return;
    const rect = dom.host.getBoundingClientRect();
    const h = Math.max(1, rect.height);
    const fovRad = (camera.fov * Math.PI) / 180;
    const worldPerPx = (2 * orbit.radiusGoal * Math.tan(fovRad * 0.5)) / h;

    const right = new THREE.Vector3();
    const up = new THREE.Vector3();
    camera.matrixWorld.extractBasis(right, up, new THREE.Vector3());

    orbit.targetGoal.addScaledVector(right, -dx * worldPerPx);
    orbit.targetGoal.addScaledVector(up, dy * worldPerPx);
  }

  function updateCameraTransform(snapImmediate) {
    if (!camera) return;
    const damp = snapImmediate ? 1.0 : 0.2;
    orbit.theta += (orbit.thetaGoal - orbit.theta) * damp;
    orbit.phi += (orbit.phiGoal - orbit.phi) * damp;
    orbit.radius += (orbit.radiusGoal - orbit.radius) * damp;
    orbit.target.lerp(orbit.targetGoal, damp);

    const sinPhi = Math.sin(orbit.phi);
    const x = orbit.target.x + orbit.radius * sinPhi * Math.sin(orbit.theta);
    const y = orbit.target.y + orbit.radius * Math.cos(orbit.phi);
    const z = orbit.target.z + orbit.radius * sinPhi * Math.cos(orbit.theta);

    camera.position.set(x, y, z);
    camera.lookAt(orbit.target);
    camera.near = Math.max(state.sceneBounds.radius * 0.002, 1e-4);
    camera.far = Math.max(state.sceneBounds.radius * 80.0, 50.0);
    camera.updateProjectionMatrix();
  }

  function applyCameraPreset(preset, snapImmediate) {
    const b = state.sceneBounds;
    const is2D = state.activeScene && state.activeScene.dimension === 2;
    const mode = preset === "reset" ? (is2D ? "xy" : "iso") : preset;

    orbit.targetGoal.copy(b.center);
    const fitDist = Math.max(b.radius * (is2D ? 2.55 : 2.85), 0.15);
    orbit.radiusGoal = fitDist;

    if (mode === "iso") {
      orbit.thetaGoal = Math.PI * 0.24;
      orbit.phiGoal = Math.PI * 0.34;
    } else if (mode === "xy") {
      orbit.thetaGoal = 0.0;
      orbit.phiGoal = Math.PI * 0.5;
    } else if (mode === "xz") {
      orbit.thetaGoal = 0.0;
      orbit.phiGoal = 0.04;
    } else if (mode === "yz") {
      orbit.thetaGoal = Math.PI * 0.5;
      orbit.phiGoal = Math.PI * 0.5;
    }

    if (snapImmediate) {
      updateCameraTransform(true);
    }
  }

  // ---------------------------------------------------------------------------
  // 5. Scene Disposal & Geometry Construction (Mesh, Particles, Vectors)
  // ---------------------------------------------------------------------------
  function clearGroup(group) {
    while (group.children.length > 0) {
      const obj = group.children[0];
      group.remove(obj);
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) {
          obj.material.forEach((m) => m.dispose());
        } else {
          obj.material.dispose();
        }
      }
    }
  }

  function computeSceneBounds(scene) {
    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
    let found = false;

    function expand(p) {
      if (!p || p.length < 3) return;
      if (Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2])) {
        min.x = Math.min(min.x, p[0]);
        min.y = Math.min(min.y, p[1]);
        min.z = Math.min(min.z, p[2]);
        max.x = Math.max(max.x, p[0]);
        max.y = Math.max(max.y, p[1]);
        max.z = Math.max(max.z, p[2]);
        found = true;
      }
    }

    if (scene.mesh && scene.mesh.vertices) {
      for (let i = 0; i < scene.mesh.vertices.length; i++) {
        expand(scene.mesh.vertices[i]);
      }
    }
    if (scene.particles) {
      if (scene.particles.bounds && scene.particles.bounds.length === 2) {
        expand(scene.particles.bounds[0]);
        expand(scene.particles.bounds[1]);
      }
      if (scene.particles.frames && scene.particles.frames.length > 0) {
        const pts = scene.particles.frames[0].positions || [];
        for (let i = 0; i < pts.length; i++) expand(pts[i]);
      }
    }
    if (scene.vectors && scene.vectors.origins) {
      for (let i = 0; i < scene.vectors.origins.length; i++) {
        expand(scene.vectors.origins[i]);
      }
    }

    if (!found) {
      min.set(-1, -1, -1);
      max.set(1, 1, 1);
    }

    const center = new THREE.Vector3().addVectors(min, max).multiplyScalar(0.5);
    const diag = new THREE.Vector3().subVectors(max, min).length();
    const radius = Math.max(diag * 0.5, 0.1);
    return { min, max, center, radius };
  }

  function computeAutoDispUnit(mesh, radius) {
    if (!mesh) return 1.0;
    let maxMag = 0;
    if (mesh.topology_frames && mesh.topology_frames.length > 0) {
      for (let f = 0; f < mesh.topology_frames.length; f++) {
        const fr = mesh.topology_frames[f].displacements || [];
        for (let i = 0; i < fr.length; i++) {
          const d = fr[i];
          const m = Math.hypot(d[0], d[1], d[2]);
          if (m > maxMag) maxMag = m;
        }
      }
    } else if (mesh.disp_frames && mesh.disp_frames.length > 0) {
      for (let f = 0; f < mesh.disp_frames.length; f++) {
        const fr = mesh.disp_frames[f];
        for (let i = 0; i < fr.length; i++) {
          const d = fr[i];
          const m = Math.hypot(d[0], d[1], d[2]);
          if (m > maxMag) maxMag = m;
        }
      }
    }
    if (maxMag <= 1e-12) return 1.0;
    // If physical displacement is tiny relative to scene size (< 2%), normalize so 1.0x is clearly visible (8% of radius)
    if (maxMag < radius * 0.02) {
      return (radius * 0.08) / maxMag;
    }
    return 1.0;
  }

  function buildHelpers() {
    clearGroup(helperGroup);
    const b = state.sceneBounds;
    const axisLen = Math.max(b.radius * 0.55, 0.1);
    const axes = new THREE.AxesHelper(axisLen);
    axes.position.copy(b.min);
    helperGroup.add(axes);
    helperGroup.visible = state.showAxes;
  }

  function buildMeshObjects(mesh) {
    const nv = mesh.vertices.length;
    const positions = new Float32Array(nv * 3);
    const colors = new Float32Array(nv * 3);
    for (let i = 0; i < nv; i++) {
      const v = mesh.vertices[i];
      positions[3 * i] = v[0];
      positions[3 * i + 1] = v[1];
      positions[3 * i + 2] = v[2];
      colors[3 * i] = 0.45;
      colors[3 * i + 1] = 0.65;
      colors[3 * i + 2] = 0.92;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    if (mesh.triangles && mesh.triangles.length > 0) {
      const indices = new Uint32Array(mesh.triangles.length * 3);
      for (let t = 0; t < mesh.triangles.length; t++) {
        indices[3 * t] = mesh.triangles[t][0];
        indices[3 * t + 1] = mesh.triangles[t][1];
        indices[3 * t + 2] = mesh.triangles[t][2];
      }
      geom.setIndex(new THREE.BufferAttribute(indices, 1));
      geom.computeVertexNormals();
    }

    const mat = new THREE.MeshPhongMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      shininess: 32,
      specular: new THREE.Color(0x222222),
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
      clippingPlanes: clipPlanes,
      clipShadows: true,
    });

    meshObject = new THREE.Mesh(geom, mat);
    contentGroup.add(meshObject);

    // Build wireframe overlay from explicit mesh.edges (or derived triangle edges)
    // so wireframe always warps seamlessly with dynamic vertex deformation.
    let edges = mesh.edges && mesh.edges.length > 0 ? mesh.edges : [];
    if (edges.length === 0 && mesh.triangles && mesh.triangles.length > 0) {
      const seen = new Set();
      edges = [];
      for (let t = 0; t < mesh.triangles.length; t++) {
        const tri = mesh.triangles[t];
        const pairs = [
          [tri[0], tri[1]],
          [tri[1], tri[2]],
          [tri[2], tri[0]],
        ];
        for (let p = 0; p < 3; p++) {
          const a = Math.min(pairs[p][0], pairs[p][1]);
          const b = Math.max(pairs[p][0], pairs[p][1]);
          const key = `${a}_${b}`;
          if (!seen.has(key)) {
            seen.add(key);
            edges.push([a, b]);
          }
        }
      }
      mesh._derivedEdges = edges;
    }
    if (edges.length > 0) {
      const linePos = new Float32Array(edges.length * 6);
      for (let e = 0; e < edges.length; e++) {
        const a = mesh.vertices[edges[e][0]];
        const b = mesh.vertices[edges[e][1]];
        linePos[6 * e] = a[0];
        linePos[6 * e + 1] = a[1];
        linePos[6 * e + 2] = a[2];
        linePos[6 * e + 3] = b[0];
        linePos[6 * e + 4] = b[1];
        linePos[6 * e + 5] = b[2];
      }
      const lineGeom = new THREE.BufferGeometry();
      lineGeom.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
      const lineMat = new THREE.LineBasicMaterial({
        color: 0x0f172a,
        transparent: true,
        opacity: 0.48,
        clippingPlanes: clipPlanes,
      });
      meshWireframe = new THREE.LineSegments(lineGeom, lineMat);
      meshWireframe.visible = state.showWireframe;
      contentGroup.add(meshWireframe);
    }

    // Optional fainter integration auxiliary edges (e.g., XFEM sub-triangulation lines)
    const auxEdges = mesh.aux_edges && mesh.aux_edges.length > 0 ? mesh.aux_edges : [];
    const hasTopoAux =
      mesh.topology_frames &&
      mesh.topology_frames.some((tf) => tf.aux_edges && tf.aux_edges.length > 0);
    if (auxEdges.length > 0 || hasTopoAux) {
      const auxPos = new Float32Array(Math.max(auxEdges.length, 1) * 6);
      for (let e = 0; e < auxEdges.length; e++) {
        const a = mesh.vertices[auxEdges[e][0]];
        const b = mesh.vertices[auxEdges[e][1]];
        auxPos[6 * e] = a[0];
        auxPos[6 * e + 1] = a[1];
        auxPos[6 * e + 2] = a[2];
        auxPos[6 * e + 3] = b[0];
        auxPos[6 * e + 4] = b[1];
        auxPos[6 * e + 5] = b[2];
      }
      const auxGeom = new THREE.BufferGeometry();
      auxGeom.setAttribute("position", new THREE.BufferAttribute(auxPos, 3));
      const auxMat = new THREE.LineBasicMaterial({
        color: 0x1e293b,
        transparent: true,
        opacity: 0.13,
        clippingPlanes: clipPlanes,
      });
      meshAuxWireframe = new THREE.LineSegments(auxGeom, auxMat);
      meshAuxWireframe.visible = state.showWireframe && auxEdges.length > 0;
      contentGroup.add(meshAuxWireframe);
    }

    // Optional glowing 3D internal crack surface + front polyline overlay (for 3D XFEM propagation!)
    const hasCrackOverlay = Boolean(
      (mesh.crack_overlay_frames && mesh.crack_overlay_frames.length > 0) || mesh.crack_overlay
    );
    if (hasCrackOverlay) {
      const cGeom = new THREE.BufferGeometry();
      cGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3));
      const cMat = new THREE.MeshPhongMaterial({
        color: 0xf43f5e,
        emissive: 0x9f1239,
        emissiveIntensity: 0.45,
        shininess: 48,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.92,
        clippingPlanes: clipPlanes,
      });
      crackSurfaceMesh = new THREE.Mesh(cGeom, cMat);
      crackSurfaceMesh.renderOrder = 2;
      contentGroup.add(crackSurfaceMesh);

      const fGeom = new THREE.BufferGeometry();
      fGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
      const fMat = new THREE.LineBasicMaterial({
        color: 0xfef08a,
        transparent: true,
        opacity: 0.98,
        clippingPlanes: clipPlanes,
      });
      crackFrontLine = new THREE.Line(fGeom, fMat);
      crackFrontLine.renderOrder = 3;
      contentGroup.add(crackFrontLine);
    }
  }

  function applyXrayMaterialState() {
    if (!meshObject || !meshObject.material) return;
    if (state.xraySolid) {
      meshObject.material.transparent = true;
      meshObject.material.opacity = 0.34;
      meshObject.material.depthWrite = false;
    } else {
      meshObject.material.transparent = false;
      meshObject.material.opacity = 1.0;
      meshObject.material.depthWrite = true;
    }
    meshObject.material.needsUpdate = true;
  }

  function buildParticleObjects(particles) {
    if (!particles.frames || particles.frames.length === 0) return;
    let maxCount = 0;
    for (let f = 0; f < particles.frames.length; f++) {
      maxCount = Math.max(maxCount, (particles.frames[f].positions || []).length);
    }
    if (maxCount === 0) return;

    const posArr = new Float32Array(maxCount * 3);
    const colArr = new Float32Array(maxCount * 3);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));

    const ptSize = Math.max(particles.radius * 3.0, state.sceneBounds.radius * 0.028);
    const mat = new THREE.PointsMaterial({
      size: ptSize,
      map: spriteTexture,
      vertexColors: true,
      transparent: true,
      alphaTest: 0.18,
      sizeAttenuation: true,
      clippingPlanes: clipPlanes,
    });

    particlePoints = new THREE.Points(geom, mat);
    contentGroup.add(particlePoints);

    // Subtle domain bounding box wireframe for particles
    if (particles.bounds && particles.bounds.length === 2) {
      const lo = particles.bounds[0];
      const hi = particles.bounds[1];
      const sx = Math.max(hi[0] - lo[0], 1e-4);
      const sy = Math.max(hi[1] - lo[1], 1e-4);
      const sz = Math.max(hi[2] - lo[2], 1e-4);
      const boxGeom = new THREE.BoxGeometry(sx, sy, sz);
      const edgesGeom = new THREE.EdgesGeometry(boxGeom);
      boxGeom.dispose();
      const boxMat = new THREE.LineBasicMaterial({
        color: 0x64748b,
        transparent: true,
        opacity: 0.38,
      });
      particleBox = new THREE.LineSegments(edgesGeom, boxMat);
      particleBox.position.set(
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5
      );
      contentGroup.add(particleBox);
    }
  }

  function buildVectorObjects(vectors) {
    const n = vectors.origins ? vectors.origins.length : 0;
    if (n === 0) return;

    let maxMag = 0;
    for (let i = 0; i < n; i++) {
      if (vectors.magnitudes[i] > maxMag) maxMag = vectors.magnitudes[i];
    }
    if (maxMag <= 1e-12) maxMag = 1.0;

    // 2 draw calls total: shafts (LineSegments) + 6-sided cone heads (merged Mesh)
    const shaftPos = new Float32Array(n * 6);
    const shaftCol = new Float32Array(n * 6);

    const coneSides = 6;
    const conePos = new Float32Array(n * coneSides * 9);
    const coneCol = new Float32Array(n * coneSides * 9);

    const dirVec = new THREE.Vector3();
    const uVec = new THREE.Vector3();
    const vVec = new THREE.Vector3();
    const upRef = new THREE.Vector3(0, 1, 0);
    const altRef = new THREE.Vector3(1, 0, 0);

    const arrowScale =
      Number.isFinite(vectors.scale) && vectors.scale > 0
        ? vectors.scale
        : state.sceneBounds.radius * 0.16;

    let coneCursor = 0;
    for (let i = 0; i < n; i++) {
      const o = vectors.origins[i];
      const d = vectors.dirs[i];
      const mag = vectors.magnitudes[i];
      const norm = mag / maxMag;
      const len = mag > 1e-12 ? arrowScale * (0.18 + 0.82 * norm) : 0.0;
      const [r, g, b] = sampleColormap(state.colormap, norm);

      const ex = o[0] + d[0] * len;
      const ey = o[1] + d[1] * len;
      const ez = o[2] + d[2] * len;

      shaftPos[6 * i] = o[0];
      shaftPos[6 * i + 1] = o[1];
      shaftPos[6 * i + 2] = o[2];
      shaftPos[6 * i + 3] = ex;
      shaftPos[6 * i + 4] = ey;
      shaftPos[6 * i + 5] = ez;

      for (let k = 0; k < 2; k++) {
        shaftCol[6 * i + 3 * k] = r;
        shaftCol[6 * i + 3 * k + 1] = g;
        shaftCol[6 * i + 3 * k + 2] = b;
      }

      if (len > 1e-9) {
        dirVec.set(d[0], d[1], d[2]).normalize();
        const ref = Math.abs(dirVec.dot(upRef)) < 0.9 ? upRef : altRef;
        uVec.crossVectors(dirVec, ref).normalize();
        vVec.crossVectors(dirVec, uVec).normalize();

        const headLen = len * 0.28;
        const headRad = len * 0.095;
        const bx = ex - dirVec.x * headLen;
        const by = ey - dirVec.y * headLen;
        const bz = ez - dirVec.z * headLen;

        for (let s = 0; s < coneSides; s++) {
          const a0 = (s / coneSides) * Math.PI * 2;
          const a1 = ((s + 1) / coneSides) * Math.PI * 2;
          const c0 = Math.cos(a0);
          const s0 = Math.sin(a0);
          const c1 = Math.cos(a1);
          const s1 = Math.sin(a1);

          const p0x = bx + (uVec.x * c0 + vVec.x * s0) * headRad;
          const p0y = by + (uVec.y * c0 + vVec.y * s0) * headRad;
          const p0z = bz + (uVec.z * c0 + vVec.z * s0) * headRad;

          const p1x = bx + (uVec.x * c1 + vVec.x * s1) * headRad;
          const p1y = by + (uVec.y * c1 + vVec.y * s1) * headRad;
          const p1z = bz + (uVec.z * c1 + vVec.z * s1) * headRad;

          conePos[coneCursor] = ex;
          conePos[coneCursor + 1] = ey;
          conePos[coneCursor + 2] = ez;
          conePos[coneCursor + 3] = p0x;
          conePos[coneCursor + 4] = p0y;
          conePos[coneCursor + 5] = p0z;
          conePos[coneCursor + 6] = p1x;
          conePos[coneCursor + 7] = p1y;
          conePos[coneCursor + 8] = p1z;

          for (let vIdx = 0; vIdx < 3; vIdx++) {
            coneCol[coneCursor + 3 * vIdx] = r;
            coneCol[coneCursor + 3 * vIdx + 1] = g;
            coneCol[coneCursor + 3 * vIdx + 2] = b;
          }
          coneCursor += 9;
        }
      }
    }

    vectorGroup = new THREE.Group();

    const shaftGeom = new THREE.BufferGeometry();
    shaftGeom.setAttribute("position", new THREE.BufferAttribute(shaftPos, 3));
    shaftGeom.setAttribute("color", new THREE.BufferAttribute(shaftCol, 3));
    const shaftMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      clippingPlanes: clipPlanes,
    });
    vectorGroup.add(new THREE.LineSegments(shaftGeom, shaftMat));

    const coneGeom = new THREE.BufferGeometry();
    coneGeom.setAttribute(
      "position",
      new THREE.BufferAttribute(conePos.subarray(0, coneCursor), 3)
    );
    coneGeom.setAttribute(
      "color",
      new THREE.BufferAttribute(coneCol.subarray(0, coneCursor), 3)
    );
    coneGeom.computeVertexNormals();
    const coneMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      clippingPlanes: clipPlanes,
    });
    vectorGroup.add(new THREE.Mesh(coneGeom, coneMat));

    vectorGroup.visible = state.showVectors;
    contentGroup.add(vectorGroup);
  }

  function buildLoadOverlayObjects(loads) {
    if (!loads) return;
    const origins = loads.origins || [];
    const dirs = loads.dirs || [];
    const mags = loads.magnitudes || [];
    const supports = loads.supports || [];
    if (origins.length === 0 && supports.length === 0) return;

    loadGroup = new THREE.Group();
    const radius = Math.max(state.sceneBounds.radius, 1e-4);

    // 1) Solid 3D load arrows (cylindrical shaft + conical arrowhead — crisp on HiDPI!)
    if (origins.length > 0) {
      let maxMag = 0;
      for (let i = 0; i < mags.length; i++) {
        maxMag = Math.max(maxMag, Math.abs(mags[i]));
      }
      if (maxMag < 1e-18) maxMag = 1.0;

      const baseLen =
        Number.isFinite(loads.scale) && loads.scale > 0 ? loads.scale : radius * 0.17;
      const tipAtOrigin = Boolean(loads.tip_at_origin);
      const kind = (loads.kind || "force").toLowerCase();
      let rgb = [1.0, 0.18, 0.39]; // vivid crimson-red for force / pressure / traction
      if (kind === "gravity") rgb = [0.96, 0.62, 0.04]; // golden-amber
      else if (kind === "velocity") rgb = [0.02, 0.72, 0.85]; // bright cyan

      const sides = 6;
      // Per arrow: shaft cylinder (2*sides tris) + head cone (sides tris) = 3*sides tris = 9*sides verts = 27*sides floats
      const posArr = new Float32Array(origins.length * sides * 27);
      const dirVec = new THREE.Vector3();
      const uVec = new THREE.Vector3();
      const vVec = new THREE.Vector3();
      const upRef = new THREE.Vector3(0, 1, 0);
      const altRef = new THREE.Vector3(1, 0, 0);

      let cur = 0;
      const pushTri = (ax, ay, az, bx, by, bz, cx, cy, cz) => {
        posArr[cur++] = ax; posArr[cur++] = ay; posArr[cur++] = az;
        posArr[cur++] = bx; posArr[cur++] = by; posArr[cur++] = bz;
        posArr[cur++] = cx; posArr[cur++] = cy; posArr[cur++] = cz;
      };

      for (let i = 0; i < origins.length; i++) {
        const o = origins[i];
        const d = dirs[i];
        const mag = Math.abs(mags[i]);
        if (mag < 1e-18) continue;
        dirVec.set(d[0], d[1], d[2]);
        if (dirVec.lengthSq() < 1e-18) continue;
        dirVec.normalize();

        const norm = mag / maxMag;
        const len = baseLen * (0.45 + 0.55 * norm);
        const shaftRad = len * 0.038;
        const headRad = len * 0.115;
        const headLen = len * 0.30;
        const shaftLen = len - headLen;

        // Start & tip coordinates
        const sx = tipAtOrigin ? o[0] - dirVec.x * len : o[0];
        const sy = tipAtOrigin ? o[1] - dirVec.y * len : o[1];
        const sz = tipAtOrigin ? o[2] - dirVec.z * len : o[2];
        const mx = sx + dirVec.x * shaftLen;
        const my = sy + dirVec.y * shaftLen;
        const mz = sz + dirVec.z * shaftLen;
        const tx = sx + dirVec.x * len;
        const ty = sy + dirVec.y * len;
        const tz = sz + dirVec.z * len;

        const ref = Math.abs(dirVec.dot(upRef)) < 0.9 ? upRef : altRef;
        uVec.crossVectors(dirVec, ref).normalize();
        vVec.crossVectors(dirVec, uVec).normalize();

        for (let s = 0; s < sides; s++) {
          const a0 = (s / sides) * Math.PI * 2;
          const a1 = ((s + 1) / sides) * Math.PI * 2;
          const c0 = Math.cos(a0), s0 = Math.sin(a0);
          const c1 = Math.cos(a1), s1 = Math.sin(a1);
          const r0x = uVec.x * c0 + vVec.x * s0;
          const r0y = uVec.y * c0 + vVec.y * s0;
          const r0z = uVec.z * c0 + vVec.z * s0;
          const r1x = uVec.x * c1 + vVec.x * s1;
          const r1y = uVec.y * c1 + vVec.y * s1;
          const r1z = uVec.z * c1 + vVec.z * s1;

          // Shaft quad (2 tris)
          const b0x = sx + r0x * shaftRad, b0y = sy + r0y * shaftRad, b0z = sz + r0z * shaftRad;
          const b1x = sx + r1x * shaftRad, b1y = sy + r1y * shaftRad, b1z = sz + r1z * shaftRad;
          const m0x = mx + r0x * shaftRad, m0y = my + r0y * shaftRad, m0z = mz + r0z * shaftRad;
          const m1x = mx + r1x * shaftRad, m1y = my + r1y * shaftRad, m1z = mz + r1z * shaftRad;
          pushTri(b0x, b0y, b0z, b1x, b1y, b1z, m1x, m1y, m1z);
          pushTri(b0x, b0y, b0z, m1x, m1y, m1z, m0x, m0y, m0z);

          // Arrowhead cone
          const h0x = mx + r0x * headRad, h0y = my + r0y * headRad, h0z = mz + r0z * headRad;
          const h1x = mx + r1x * headRad, h1y = my + r1y * headRad, h1z = mz + r1z * headRad;
          pushTri(tx, ty, tz, h0x, h0y, h0z, h1x, h1y, h1z);
        }
      }

      if (cur > 0) {
        const arrowGeom = new THREE.BufferGeometry();
        arrowGeom.setAttribute("position", new THREE.BufferAttribute(posArr.subarray(0, cur), 3));
        arrowGeom.computeVertexNormals();
        const arrowMat = new THREE.MeshPhongMaterial({
          color: new THREE.Color(rgb[0], rgb[1], rgb[2]),
          emissive: new THREE.Color(rgb[0] * 0.25, rgb[1] * 0.25, rgb[2] * 0.25),
          shininess: 35,
          side: THREE.DoubleSide,
          clippingPlanes: clipPlanes,
        });
        loadGroup.add(new THREE.Mesh(arrowGeom, arrowMat));
      }
    }

    // 2) Clamped / SPC support markers (emerald-green 3D octahedra)
    if (supports.length > 0) {
      const sz = radius * 0.018;
      // 8 faces per octahedron = 24 verts = 72 floats
      const supPos = new Float32Array(supports.length * 72);
      let sc = 0;
      const pTri = (a, b, c) => {
        supPos[sc++] = a[0]; supPos[sc++] = a[1]; supPos[sc++] = a[2];
        supPos[sc++] = b[0]; supPos[sc++] = b[1]; supPos[sc++] = b[2];
        supPos[sc++] = c[0]; supPos[sc++] = c[1]; supPos[sc++] = c[2];
      };
      for (let i = 0; i < supports.length; i++) {
        const [x, y, z] = supports[i];
        const px = [x + sz, y, z], nx = [x - sz, y, z];
        const py = [x, y + sz, z], ny = [x, y - sz, z];
        const pz = [x, y, z + sz], nz = [x, y, z - sz];
        pTri(py, px, pz); pTri(py, pz, nx); pTri(py, nx, nz); pTri(py, nz, px);
        pTri(ny, pz, px); pTri(ny, nx, pz); pTri(ny, nz, nx); pTri(ny, px, nz);
      }
      const supGeom = new THREE.BufferGeometry();
      supGeom.setAttribute("position", new THREE.BufferAttribute(supPos, 3));
      supGeom.computeVertexNormals();
      const supMat = new THREE.MeshPhongMaterial({
        color: 0x10b981,
        emissive: 0x064e3b,
        shininess: 30,
        side: THREE.DoubleSide,
        clippingPlanes: clipPlanes,
      });
      loadGroup.add(new THREE.Mesh(supGeom, supMat));
    }

    loadGroup.visible = state.showLoads;
    contentGroup.add(loadGroup);
  }

  function updateLoadLegendHud() {
    if (!dom.loadLegendHud) return;
    const loads = state.activeScene && state.activeScene.loads;
    if (!loads || !state.showLoads) {
      dom.loadLegendHud.style.display = "none";
      return;
    }
    const nArrows = (loads.origins || []).length;
    const nSups = (loads.supports || []).length;
    if (nArrows === 0 && nSups === 0) {
      dom.loadLegendHud.style.display = "none";
      return;
    }
    const kind = (loads.kind || "force").toLowerCase();
    const dotColor = kind === "gravity" ? "#f59e0b" : kind === "velocity" ? "#06b6d4" : "#ff2e63";
    const parts = [];
    if (nArrows > 0) {
      const label = loads.name || "外荷载";
      const unitStr = loads.unit ? ` (${loads.unit})` : "";
      parts.push(`<span style="display:inline-flex;align-items:center;gap:5px;"><span style="width:9px;height:9px;border-radius:50%;background:${dotColor};display:inline-block;"></span>荷载: ${label}${unitStr}</span>`);
    }
    if (nSups > 0) {
      parts.push(`<span style="display:inline-flex;align-items:center;gap:5px;"><span style="width:9px;height:9px;transform:rotate(45deg);background:#10b981;display:inline-block;"></span>固定约束 SPC (×${nSups})</span>`);
    }
    dom.loadLegendHud.innerHTML = parts.join(" &nbsp;·&nbsp; ");
    dom.loadLegendHud.style.display = "flex";
  }

  // ---------------------------------------------------------------------------
  // 6. Dynamic Frame, Deformation, Colormap & Clipping Updates
  // ---------------------------------------------------------------------------
  function updateClippingPlanes() {
    const b = state.sceneBounds;
    const axes = [
      [b.min.x, b.max.x],
      [b.min.y, b.max.y],
      [b.min.z, b.max.z],
    ];
    for (let k = 0; k < 3; k++) {
      const pct = state.clipPct[k];
      if (pct >= 100) {
        clipPlanes[k].constant = 1e9;
      } else {
        const span = Math.max(axes[k][1] - axes[k][0], 1e-4);
        const pad = span * 0.02;
        const cut = axes[k][0] - pad + (span + 2 * pad) * (pct / 100);
        clipPlanes[k].constant = cut;
      }
    }
  }

  function updateColorbarHud(title, unit, minVal, maxVal) {
    if (!title) {
      dom.cbHud.classList.add("hidden");
      return;
    }
    dom.cbHud.classList.remove("hidden");
    dom.cbTitle.textContent = unit ? `${title} (${unit})` : title;
    dom.cbBar.style.background = colormapVerticalCss(state.colormap);
    dom.cbMax.textContent = formatNumber(maxVal);
    dom.cbMid.textContent = formatNumber((minVal + maxVal) * 0.5);
    dom.cbMin.textContent = formatNumber(minVal);
  }

  function applyCurrentFrameToWebGL() {
    const scene = state.activeScene;
    if (!scene) return;

    // 1) Update Mesh positions (deformation) and vertex colors (scalar field)
    if (scene.mesh && meshObject) {
      const mesh = scene.mesh;
      const hasTopoFrames = Boolean(mesh.topology_frames && mesh.topology_frames.length > 0);
      let activeVerts = mesh.vertices;
      let activeTris = mesh.triangles;
      let activeEdges =
        mesh.edges && mesh.edges.length > 0 ? mesh.edges : mesh._derivedEdges || [];
      let activeAuxEdges =
        mesh.aux_edges && mesh.aux_edges.length > 0 ? mesh.aux_edges : [];
      let dispFrame = null;
      let topoFrame = null;

      if (hasTopoFrames) {
        const tIdx = Math.min(state.frameIndex, mesh.topology_frames.length - 1);
        topoFrame = mesh.topology_frames[tIdx];
        activeVerts = topoFrame.vertices || mesh.vertices;
        activeTris = topoFrame.triangles || [];
        activeEdges = topoFrame.edges || [];
        activeAuxEdges = topoFrame.aux_edges || [];
        dispFrame = topoFrame.displacements || null;

        if (mesh._lastTopoIdx !== tIdx) {
          mesh._lastTopoIdx = tIdx;
          const nvT = activeVerts.length;
          const newGeom = new THREE.BufferGeometry();
          newGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nvT * 3), 3));
          newGeom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nvT * 3), 3));
          if (activeTris.length > 0) {
            const idxArr = new Uint32Array(activeTris.length * 3);
            for (let t = 0; t < activeTris.length; t++) {
              idxArr[3 * t] = activeTris[t][0];
              idxArr[3 * t + 1] = activeTris[t][1];
              idxArr[3 * t + 2] = activeTris[t][2];
            }
            newGeom.setIndex(new THREE.BufferAttribute(idxArr, 1));
          }
          if (meshObject.geometry) meshObject.geometry.dispose();
          meshObject.geometry = newGeom;

          if (meshWireframe) {
            const newWire = new THREE.BufferGeometry();
            newWire.setAttribute(
              "position",
              new THREE.BufferAttribute(new Float32Array(activeEdges.length * 6), 3)
            );
            if (meshWireframe.geometry) meshWireframe.geometry.dispose();
            meshWireframe.geometry = newWire;
          }

          if (meshAuxWireframe) {
            const newAux = new THREE.BufferGeometry();
            newAux.setAttribute(
              "position",
              new THREE.BufferAttribute(new Float32Array(Math.max(activeAuxEdges.length, 1) * 6), 3)
            );
            if (meshAuxWireframe.geometry) meshAuxWireframe.geometry.dispose();
            meshAuxWireframe.geometry = newAux;
            meshAuxWireframe.visible = state.showWireframe && activeAuxEdges.length > 0;
          }
        }
      }

      const nv = activeVerts.length;
      const posAttr = meshObject.geometry.getAttribute("position");
      const colAttr = meshObject.geometry.getAttribute("color");
      const posArr = posAttr.array;
      const colArr = colAttr.array;

      // Determine active displacement vector frame + modal sinusoidal factor
      let warpMult = state.deformScale * state.autoDispUnit;
      if (!hasTopoFrames && mesh.disp_frames && mesh.disp_frames.length > 0) {
        if (mesh.is_modal) {
          const mIdx = Math.min(state.modalModeIndex, mesh.disp_frames.length - 1);
          dispFrame = mesh.disp_frames[mIdx];
          warpMult *= Math.sin(state.modalPhase);
        } else {
          const fIdx = Math.min(state.frameIndex, mesh.disp_frames.length - 1);
          dispFrame = mesh.disp_frames[fIdx];
        }
      }

      for (let i = 0; i < nv; i++) {
        const v = activeVerts[i];
        if (dispFrame && dispFrame[i]) {
          const d = dispFrame[i];
          posArr[3 * i] = v[0] + d[0] * warpMult;
          posArr[3 * i + 1] = v[1] + d[1] * warpMult;
          posArr[3 * i + 2] = v[2] + d[2] * warpMult;
        } else {
          posArr[3 * i] = v[0];
          posArr[3 * i + 1] = v[1];
          posArr[3 * i + 2] = v[2];
        }
      }
      posAttr.needsUpdate = true;
      if (activeTris && activeTris.length > 0) {
        meshObject.geometry.computeVertexNormals();
      }

      // Sync wireframe edges with deformed vertex positions
      if (meshWireframe && activeEdges.length > 0) {
        const wAttr = meshWireframe.geometry.getAttribute("position");
        const wArr = wAttr.array;
        for (let e = 0; e < activeEdges.length; e++) {
          const ia = activeEdges[e][0];
          const ib = activeEdges[e][1];
          wArr[6 * e] = posArr[3 * ia];
          wArr[6 * e + 1] = posArr[3 * ia + 1];
          wArr[6 * e + 2] = posArr[3 * ia + 2];
          wArr[6 * e + 3] = posArr[3 * ib];
          wArr[6 * e + 4] = posArr[3 * ib + 1];
          wArr[6 * e + 5] = posArr[3 * ib + 2];
        }
        wAttr.needsUpdate = true;
      }

      // Sync fainter integration auxiliary edges with deformed vertex positions
      if (meshAuxWireframe && activeAuxEdges.length > 0) {
        const aAttr = meshAuxWireframe.geometry.getAttribute("position");
        const aArr = aAttr.array;
        for (let e = 0; e < activeAuxEdges.length; e++) {
          const ia = activeAuxEdges[e][0];
          const ib = activeAuxEdges[e][1];
          aArr[6 * e] = posArr[3 * ia];
          aArr[6 * e + 1] = posArr[3 * ia + 1];
          aArr[6 * e + 2] = posArr[3 * ia + 2];
          aArr[6 * e + 3] = posArr[3 * ib];
          aArr[6 * e + 4] = posArr[3 * ib + 1];
          aArr[6 * e + 5] = posArr[3 * ib + 2];
        }
        aAttr.needsUpdate = true;
      }

      // Sync 3D internal crack surface + active front polyline overlay
      if (crackSurfaceMesh && (mesh.crack_overlay_frames || mesh.crack_overlay)) {
        const ovList = mesh.crack_overlay_frames;
        const ov =
          ovList && ovList.length > 0
            ? ovList[Math.min(state.frameIndex, ovList.length - 1)]
            : mesh.crack_overlay;
        if (ov && ov.vertices && ov.triangles) {
          const ncv = ov.vertices.length;
          const cPos = new Float32Array(ncv * 3);
          const cDisp = ov.displacements || [];
          for (let i = 0; i < ncv; i++) {
            const v = ov.vertices[i];
            const d = cDisp[i];
            if (d) {
              cPos[3 * i] = v[0] + d[0] * warpMult;
              cPos[3 * i + 1] = v[1] + d[1] * warpMult;
              cPos[3 * i + 2] = v[2] + d[2] * warpMult;
            } else {
              cPos[3 * i] = v[0];
              cPos[3 * i + 1] = v[1];
              cPos[3 * i + 2] = v[2];
            }
          }
          const newCGeom = new THREE.BufferGeometry();
          newCGeom.setAttribute("position", new THREE.BufferAttribute(cPos, 3));
          const cIdx = new Uint32Array(ov.triangles.length * 3);
          for (let t = 0; t < ov.triangles.length; t++) {
            cIdx[3 * t] = ov.triangles[t][0];
            cIdx[3 * t + 1] = ov.triangles[t][1];
            cIdx[3 * t + 2] = ov.triangles[t][2];
          }
          newCGeom.setIndex(new THREE.BufferAttribute(cIdx, 1));
          newCGeom.computeVertexNormals();
          if (crackSurfaceMesh.geometry) crackSurfaceMesh.geometry.dispose();
          crackSurfaceMesh.geometry = newCGeom;

          if (crackFrontLine && ov.front_polyline && ov.front_polyline.length > 1) {
            const nfp = ov.front_polyline.length;
            const fPos = new Float32Array(nfp * 3);
            const fDisp = ov.front_displacements || [];
            for (let i = 0; i < nfp; i++) {
              const p = ov.front_polyline[i];
              const d = fDisp[i];
              if (d) {
                fPos[3 * i] = p[0] + d[0] * warpMult;
                fPos[3 * i + 1] = p[1] + d[1] * warpMult;
                fPos[3 * i + 2] = p[2] + d[2] * warpMult;
              } else {
                fPos[3 * i] = p[0];
                fPos[3 * i + 1] = p[1];
                fPos[3 * i + 2] = p[2];
              }
            }
            const newFGeom = new THREE.BufferGeometry();
            newFGeom.setAttribute("position", new THREE.BufferAttribute(fPos, 3));
            if (crackFrontLine.geometry) crackFrontLine.geometry.dispose();
            crackFrontLine.geometry = newFGeom;
          }
        }
      }

      // Colorize vertices from active scalar field
      if (mesh.scalar_fields && mesh.scalar_fields.length > 0) {
        const sIdx = Math.min(state.scalarIndex, mesh.scalar_fields.length - 1);
        const sf = mesh.scalar_fields[sIdx];
        let values = null;
        if (hasTopoFrames && topoFrame && topoFrame.scalars && topoFrame.scalars[sIdx]) {
          values = topoFrame.scalars[sIdx];
        } else {
          const sfFrameIdx = mesh.is_modal
            ? Math.min(state.modalModeIndex, Math.max(0, sf.frames.length - 1))
            : Math.min(state.frameIndex, Math.max(0, sf.frames.length - 1));
          values = sf.frames[sfFrameIdx];
        }
        const span = Math.max(sf.max - sf.min, 1e-12);
        const modalFactor = mesh.is_modal ? Math.abs(Math.sin(state.modalPhase)) : 1.0;

        if (values) {
          for (let i = 0; i < nv; i++) {
            const rawVal = mesh.is_modal ? sf.min + (values[i] - sf.min) * modalFactor : values[i];
            const t = (rawVal - sf.min) / span;
            const [r, g, b] = sampleColormap(state.colormap, t);
            colArr[3 * i] = r;
            colArr[3 * i + 1] = g;
            colArr[3 * i + 2] = b;
          }
          colAttr.needsUpdate = true;
        }
        updateColorbarHud(sf.name, sf.unit, sf.min, sf.max);
      } else {
        updateColorbarHud(null);
      }
    }

    // 2) Update Particles frame
    if (scene.particles && particlePoints && scene.particles.frames.length > 0) {
      const particles = scene.particles;
      const fIdx = Math.min(state.frameIndex, particles.frames.length - 1);
      const fr = particles.frames[fIdx];
      const count = fr.positions.length;
      const posAttr = particlePoints.geometry.getAttribute("position");
      const colAttr = particlePoints.geometry.getAttribute("color");
      const posArr = posAttr.array;
      const colArr = colAttr.array;
      const span = Math.max(particles.scalar_max - particles.scalar_min, 1e-12);

      for (let i = 0; i < count; i++) {
        const p = fr.positions[i];
        posArr[3 * i] = p[0];
        posArr[3 * i + 1] = p[1];
        posArr[3 * i + 2] = p[2];
        const sv = fr.scalars && i < fr.scalars.length ? fr.scalars[i] : particles.scalar_min;
        const t = (sv - particles.scalar_min) / span;
        const [r, g, b] = sampleColormap(state.colormap, t);
        colArr[3 * i] = r;
        colArr[3 * i + 1] = g;
        colArr[3 * i + 2] = b;
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      particlePoints.geometry.setDrawRange(0, count);

      if (!scene.mesh || !scene.mesh.scalar_fields || scene.mesh.scalar_fields.length === 0) {
        updateColorbarHud(
          particles.scalar_name || "Particle Scalar",
          particles.scalar_unit || "",
          particles.scalar_min,
          particles.scalar_max
        );
      }
    }

    // 3) Vectors colorbar fallback when scene has vectors only
    if (
      scene.vectors &&
      (!scene.mesh || !scene.mesh.scalar_fields || scene.mesh.scalar_fields.length === 0) &&
      !scene.particles
    ) {
      let minM = Infinity;
      let maxM = -Infinity;
      for (let i = 0; i < scene.vectors.magnitudes.length; i++) {
        minM = Math.min(minM, scene.vectors.magnitudes[i]);
        maxM = Math.max(maxM, scene.vectors.magnitudes[i]);
      }
      if (!Number.isFinite(minM)) {
        minM = 0;
        maxM = 1;
      }
      updateColorbarHud(scene.vectors.name || "Velocity |v|", scene.vectors.unit || "", minM, maxM);
    }

    updateAnimationReadout();
    renderCurveChart();
  }

  function updateAnimationReadout() {
    const scene = state.activeScene;
    if (!scene) return;

    const isModal = Boolean(scene.mesh && scene.mesh.is_modal);
    if (isModal) {
      const deg = Math.round(((state.modalPhase % (Math.PI * 2)) / (Math.PI * 2)) * 360);
      dom.animReadout.textContent = `Modal φ = ${deg}° (Mode ${state.modalModeIndex + 1})`;
      dom.frameSlider.value = String(Math.round((deg / 360) * 60));
      return;
    }

    let timeText = "";
    const times =
      (scene.mesh && scene.mesh.frame_times && scene.mesh.frame_times.length > 0
        ? scene.mesh.frame_times
        : null) ||
      (scene.particles && scene.particles.frame_times && scene.particles.frame_times.length > 0
        ? scene.particles.frame_times
        : null);
    const unit =
      (scene.mesh && scene.mesh.time_unit) || (scene.particles && scene.particles.time_unit) || "";

    if (times && state.frameIndex < times.length) {
      timeText = ` · t = ${formatNumber(times[state.frameIndex])}${unit ? " " + unit : ""}`;
    }
    dom.animReadout.textContent = `Frame ${state.frameIndex + 1} / ${state.frameCount}${timeText}`;
    dom.frameSlider.value = String(state.frameIndex);
  }

  // ---------------------------------------------------------------------------
  // 7. Synchronized HiDPI 2D Golden Benchmark Chart
  // ---------------------------------------------------------------------------
  function renderCurveChart() {
    const canvas = dom.curveCanvas;
    const wrap = dom.curveCanvasWrap;
    if (!canvas || !wrap) return;

    const scene = state.activeScene;
    const curves = scene && scene.curves ? scene.curves : [];
    const rect = wrap.getBoundingClientRect();
    const cssW = Math.max(200, Math.floor(rect.width));
    const cssH = Math.max(160, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const bgCol = isDark ? "#111827" : "#ffffff";
    const gridCol = isDark ? "#233046" : "#e2e8f0";
    const axisCol = isDark ? "#64748b" : "#94a3b8";
    const textCol = isDark ? "#e2e8f0" : "#1e293b";
    const mutedCol = isDark ? "#94a3b8" : "#475569";

    ctx.fillStyle = bgCol;
    ctx.fillRect(0, 0, cssW, cssH);

    if (curves.length === 0) {
      ctx.fillStyle = mutedCol;
      ctx.font = "12px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("当前算例无 2D 对标曲线数据", cssW * 0.5, cssH * 0.5);
      ctx.restore();
      dom.curveLegend.innerHTML = "";
      dom.curveCursorTag.style.display = "none";
      return;
    }

    const panel = curves[Math.min(state.activeCurveIndex, curves.length - 1)];
    const padL = 52;
    const padR = 14;
    const padT = 26;
    const padB = 34;
    const plotW = Math.max(40, cssW - padL - padR);
    const plotH = Math.max(40, cssH - padT - padB);

    // Compute bounds
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    const yLog = Boolean(panel.y_log);

    for (let s = 0; s < panel.series.length; s++) {
      const ser = panel.series[s];
      for (let i = 0; i < ser.x.length; i++) {
        const xv = ser.x[i];
        const yv = ser.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        xMin = Math.min(xMin, xv);
        xMax = Math.max(xMax, xv);
        if (yLog) {
          if (yv > 0) {
            const ly = Math.log10(yv);
            yMin = Math.min(yMin, ly);
            yMax = Math.max(yMax, ly);
          }
        } else {
          yMin = Math.min(yMin, yv);
          yMax = Math.max(yMax, yv);
        }
      }
    }

    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) {
      xMin = 0;
      xMax = 1;
      yMin = 0;
      yMax = 1;
    }
    if (Math.abs(xMax - xMin) < 1e-12) {
      xMin -= 0.5;
      xMax += 0.5;
    }
    if (Math.abs(yMax - yMin) < 1e-12) {
      yMin -= 0.5;
      yMax += 0.5;
    } else {
      const yPad = (yMax - yMin) * 0.08;
      yMin -= yPad;
      yMax += yPad;
    }

    const toPxX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const toPxY = (y) => {
      const val = yLog ? Math.log10(Math.max(y, 1e-30)) : y;
      return padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;
    };

    // Title
    ctx.fillStyle = textCol;
    ctx.font = "600 11.5px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(panel.title || "", padL + plotW * 0.5, 16);

    // Grid & ticks
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = "10px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillStyle = mutedCol;

    const nGridY = 4;
    for (let g = 0; g <= nGridY; g++) {
      const frac = g / nGridY;
      const py = padT + (1 - frac) * plotH;
      const raw = yMin + frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      const label = yLog ? `1e${raw.toFixed(0)}` : formatNumber(raw);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(label, padL - 6, py);
    }

    const nGridX = 4;
    for (let g = 0; g <= nGridX; g++) {
      const frac = g / nGridX;
      const px = padL + frac * plotW;
      const raw = xMin + frac * (xMax - xMin);
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(formatNumber(raw), px, padT + plotH + 5);
    }

    // Axes box
    ctx.strokeStyle = axisCol;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Axis labels
    ctx.fillStyle = textCol;
    ctx.font = "600 10.5px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(panel.x_label || "", padL + plotW * 0.5, cssH - 2);

    ctx.save();
    ctx.translate(12, padT + plotH * 0.5);
    ctx.rotate(-Math.PI * 0.5);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(panel.y_label || "", 0, 0);
    ctx.restore();

    // Clip to plot area for series
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    for (let s = 0; s < panel.series.length; s++) {
      const ser = panel.series[s];
      const col = ser.color || "#2563eb";
      const style = ser.style || "line";
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = style === "dashed" ? 1.8 : 2.1;

      if (style === "dots") {
        for (let i = 0; i < ser.x.length; i++) {
          if (yLog && ser.y[i] <= 0) continue;
          ctx.beginPath();
          ctx.arc(toPxX(ser.x[i]), toPxY(ser.y[i]), 3.0, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        ctx.setLineDash(style === "dashed" ? [6, 4] : []);
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < ser.x.length; i++) {
          if (yLog && ser.y[i] <= 0) continue;
          const px = toPxX(ser.x[i]);
          const py = toPxY(ser.y[i]);
          if (!started) {
            ctx.moveTo(px, py);
            started = true;
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Live synchronized red cursor at x = frame_cursor_x[frameIndex]
    const cursorArr = panel.frame_cursor_x || [];
    if (cursorArr.length > 0) {
      dom.curveCursorTag.style.display = "inline-block";
      const cIdx = Math.min(state.frameIndex, cursorArr.length - 1);
      const cxVal = cursorArr[cIdx];
      if (Number.isFinite(cxVal)) {
        const cxPx = toPxX(cxVal);
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(cxPx, padT);
        ctx.lineTo(cxPx, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        // Draw intersection markers on each series
        for (let s = 0; s < panel.series.length; s++) {
          const ser = panel.series[s];
          const yAt = interpolateSeriesY(ser, cxVal);
          if (yAt !== null && (!yLog || yAt > 0)) {
            ctx.fillStyle = "#ef4444";
            ctx.strokeStyle = bgCol;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(cxPx, toPxY(yAt), 4.0, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
      }
    } else {
      dom.curveCursorTag.style.display = "none";
    }

    ctx.restore();
    ctx.restore();

    // Update HTML legend
    dom.curveLegend.innerHTML = "";
    for (let s = 0; s < panel.series.length; s++) {
      const ser = panel.series[s];
      const item = document.createElement("span");
      item.className = "legend-item";
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch " + (ser.style || "line");
      swatch.style.background = ser.color || "#2563eb";
      swatch.style.color = ser.color || "#2563eb";
      const txt = document.createElement("span");
      txt.textContent = ser.name;
      item.appendChild(swatch);
      item.appendChild(txt);
      dom.curveLegend.appendChild(item);
    }
  }

  function interpolateSeriesY(ser, xVal) {
    const xs = ser.x;
    const ys = ser.y;
    if (!xs || xs.length === 0) return null;
    if (xs.length === 1) return ys[0];
    // Find bracketing interval or nearest point
    for (let i = 0; i < xs.length - 1; i++) {
      const x0 = xs[i];
      const x1 = xs[i + 1];
      if ((x0 <= xVal && xVal <= x1) || (x1 <= xVal && xVal <= x0)) {
        const denom = x1 - x0;
        const alpha = Math.abs(denom) < 1e-12 ? 0 : (xVal - x0) / denom;
        return ys[i] + (ys[i + 1] - ys[i]) * alpha;
      }
    }
    // Nearest endpoint if cursor slightly outside
    let bestI = 0;
    let bestD = Math.abs(xs[0] - xVal);
    for (let i = 1; i < xs.length; i++) {
      const d = Math.abs(xs[i] - xVal);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    return ys[bestI];
  }

  function renderCurveTabs(scene) {
    dom.curveTabs.innerHTML = "";
    const curves = scene.curves || [];
    if (curves.length <= 1) return;
    curves.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn sm" + (idx === state.activeCurveIndex ? " active" : "");
      btn.textContent = c.title || `曲线 ${idx + 1}`;
      btn.addEventListener("click", () => {
        state.activeCurveIndex = idx;
        renderCurveTabs(scene);
        renderCurveChart();
      });
      dom.curveTabs.appendChild(btn);
    });
  }

  // ---------------------------------------------------------------------------
  // 8. Scene Loading & UI Synchronization
  // ---------------------------------------------------------------------------
  function computeFrameCount(scene) {
    let n = 1;
    if (scene.mesh) {
      n = Math.max(n, (scene.mesh.topology_frames || []).length);
      n = Math.max(n, (scene.mesh.disp_frames || []).length);
      n = Math.max(n, (scene.mesh.frame_times || []).length);
      for (const sf of scene.mesh.scalar_fields || []) {
        n = Math.max(n, (sf.frames || []).length);
      }
    }
    if (scene.particles) {
      n = Math.max(n, (scene.particles.frames || []).length);
    }
    return n;
  }

  function mountScene(scene) {
    state.activeScene = scene;
    state.scalarIndex = 0;
    state.activeCurveIndex = 0;
    state.frameIndex = 0;
    state.modalModeIndex = 0;
    state.modalPhase = Math.PI * 0.5;
    state.frameCount = computeFrameCount(scene);
    state.frameAccumulator = 0;

    // Clear old WebGL objects
    meshObject = null;
    meshWireframe = null;
    meshAuxWireframe = null;
    crackSurfaceMesh = null;
    crackFrontLine = null;
    particlePoints = null;
    particleBox = null;
    vectorGroup = null;
    loadGroup = null;
    clearGroup(contentGroup);

    // Bounds & auto deformation scale
    state.sceneBounds = computeSceneBounds(scene);
    state.autoDispUnit = computeAutoDispUnit(scene.mesh, state.sceneBounds.radius);
    state.deformScale = 1.0;
    dom.deformSlider.value = "1";
    dom.deformVal.textContent = "1.0x";

    // Reset clipping planes to 100%
    state.clipPct = [100, 100, 100];
    dom.clipX.value = "100";
    dom.clipY.value = "100";
    dom.clipZ.value = "100";
    dom.clipXVal.textContent = "100%";
    dom.clipYVal.textContent = "100%";
    dom.clipZVal.textContent = "100%";
    updateClippingPlanes();

    // Build 3D/2D objects
    buildHelpers();
    if (scene.mesh) {
      scene.mesh._lastTopoIdx = -1;
      buildMeshObjects(scene.mesh);
    }
    if (scene.particles) buildParticleObjects(scene.particles);
    if (scene.vectors) buildVectorObjects(scene.vectors);
    if (scene.loads) buildLoadOverlayObjects(scene.loads);

    // Scalar selector dropdown
    dom.scalarSelect.innerHTML = "";
    if (scene.mesh && scene.mesh.scalar_fields && scene.mesh.scalar_fields.length > 0) {
      scene.mesh.scalar_fields.forEach((sf, i) => {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = sf.unit ? `${sf.name} (${sf.unit})` : sf.name;
        dom.scalarSelect.appendChild(opt);
      });
      dom.scalarSelect.disabled = false;
    } else if (scene.particles) {
      const opt = document.createElement("option");
      opt.value = "0";
      opt.textContent = scene.particles.scalar_name || "Particle Scalar";
      dom.scalarSelect.appendChild(opt);
      dom.scalarSelect.disabled = true;
    } else if (scene.vectors) {
      const opt = document.createElement("option");
      opt.value = "0";
      opt.textContent = scene.vectors.name || "Velocity |v|";
      dom.scalarSelect.appendChild(opt);
      dom.scalarSelect.disabled = true;
    } else {
      const opt = document.createElement("option");
      opt.value = "0";
      opt.textContent = "无标量场";
      dom.scalarSelect.appendChild(opt);
      dom.scalarSelect.disabled = true;
    }

    // Show/hide deformation & modal controls
    const hasDisp = Boolean(
      scene.mesh &&
        ((scene.mesh.disp_frames && scene.mesh.disp_frames.length > 0) ||
          (scene.mesh.topology_frames && scene.mesh.topology_frames.length > 0))
    );
    dom.deformCtrl.style.display = hasDisp ? "flex" : "none";

    const isModal = Boolean(scene.mesh && scene.mesh.is_modal);
    if (isModal && scene.mesh.disp_frames.length > 1) {
      dom.modeCtrl.style.display = "flex";
      dom.modeSelect.innerHTML = "";
      for (let m = 0; m < scene.mesh.disp_frames.length; m++) {
        const opt = document.createElement("option");
        opt.value = String(m);
        opt.textContent = `Mode ${m + 1}`;
        dom.modeSelect.appendChild(opt);
      }
    } else {
      dom.modeCtrl.style.display = "none";
    }

    // Vectors, Loads & X-ray toggle button visibility
    dom.btnVectors.style.display = scene.vectors ? "inline-flex" : "none";
    if (dom.btnLoads) {
      const hasLoads = Boolean(
        scene.loads &&
          ((scene.loads.origins && scene.loads.origins.length > 0) ||
            (scene.loads.supports && scene.loads.supports.length > 0))
      );
      dom.btnLoads.style.display = hasLoads ? "inline-flex" : "none";
      dom.btnLoads.classList.toggle("active", state.showLoads);
      updateLoadLegendHud();
    }
    dom.btnWireframe.style.display = scene.mesh ? "inline-flex" : "none";
    const hasCrackOv = Boolean(
      scene.mesh &&
        ((scene.mesh.crack_overlay_frames && scene.mesh.crack_overlay_frames.length > 0) ||
          scene.mesh.crack_overlay)
    );
    if (dom.btnXray) {
      dom.btnXray.style.display = hasCrackOv ? "inline-flex" : "none";
      state.xraySolid = hasCrackOv;
      dom.btnXray.classList.toggle("active", state.xraySolid);
      applyXrayMaterialState();
    }

    // Animation bar visibility
    const showAnim = Boolean(scene.is_transient || state.frameCount > 1 || isModal);
    if (showAnim) {
      dom.animBar.classList.remove("hidden");
      dom.frameSlider.min = "0";
      dom.frameSlider.max = isModal ? "60" : String(Math.max(0, state.frameCount - 1));
      dom.frameSlider.value = isModal ? "15" : "0";
      state.isPlaying = true;
      dom.btnPlay.textContent = "⏸ 暂停";
    } else {
      dom.animBar.classList.add("hidden");
      state.isPlaying = false;
      dom.btnPlay.textContent = "▶ 播放";
    }

    // Orbit hint text for 2D vs 3D
    dom.orbitHint.textContent =
      scene.dimension === 2
        ? "2D 视图 (XY 俯视): 右键/Shift 拖拽平移 · 滚轮缩放 · 左键可选 3D 倾斜 · 双击重置"
        : "3D 视图: 左键拖拽旋转 · 右键/Shift 拖拽平移 · 滚轮缩放 · 双击重置视角";

    // Update right-side summary panel
    const summary = scene.summary || {};
    dom.subtitle.textContent = `${scene.title} · ${scene.dimension}D ${scene.category}${
      isModal ? " · 模态振型动画" : showAnim ? ` · 瞬态 (${state.frameCount} 帧)` : ""
    }`;
    dom.sumTitle.textContent = scene.title;
    dom.sumBadges.innerHTML = "";
    const addBadge = (text, cls) => {
      if (!text) return;
      const span = document.createElement("span");
      span.className = "tag " + (cls || "");
      span.textContent = text;
      dom.sumBadges.appendChild(span);
    };
    addBadge(scene.category, "");
    addBadge(`${scene.dimension}D`, scene.dimension === 3 ? "dim3" : "");
    if (isModal) addBadge("模态振荡", "trans");
    else if (showAnim) addBadge(`瞬态 ${state.frameCount} 帧`, "trans");
    addBadge(summary.badge, "ok");

    dom.sumModel.textContent = summary.model || "—";
    dom.sumComputed.textContent = summary.computed || "—";
    dom.sumReference.textContent = summary.reference || "—";
    dom.sumCmd.textContent = summary.example_cmd || "—";

    if (summary.vtu_file) {
      dom.btnVtuDownload.href = `scenes/${summary.vtu_file}`;
      dom.btnVtuDownload.setAttribute("download", summary.vtu_file);
      dom.btnVtuDownload.classList.remove("disabled");
      dom.btnVtuDownload.textContent = `下载 ${summary.vtu_file} (ParaView)`;
    } else {
      dom.btnVtuDownload.href = "#";
      dom.btnVtuDownload.classList.add("disabled");
      dom.btnVtuDownload.textContent = "无 .vtu / .vtp 文件";
    }

    // Update browser URL query param without reloading
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("case", scene.id);
      window.history.replaceState(null, "", url.toString());
    } catch (_) {
      // Ignore history errors on restricted origins
    }

    renderCurveTabs(scene);
    applyCameraPreset("reset", true);
    applyCurrentFrameToWebGL();
    highlightActiveCaseInList(scene.id);
  }

  async function loadSceneById(caseId) {
    if (!state.manifest || !state.manifest.scenes || state.manifest.scenes.length === 0) return;
    const entry =
      state.manifest.scenes.find((s) => s.id === caseId) || state.manifest.scenes[0];
    if (!entry) return;

    const sceneFile = entry.file || `${entry.id}.json`;
    state.activeSceneFile = sceneFile;
    showOverlay("正在加载算例…", `正在获取 scenes/${sceneFile} …`, null);

    try {
      const resp = await fetch(`scenes/${sceneFile}`, { cache: "no-cache" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      const scene = await resp.json();
      hideOverlay();
      mountScene(scene);
    } catch (err) {
      showOverlay(
        "无法加载算例 JSON",
        `读取 scenes/${sceneFile} 失败 (${err.message})。若使用 file:// 直接打开，浏览器会拦截 fetch，请在仓库根目录运行本地静态服务：`,
        "python3 -m http.server -d docs/viz 8080\n# 然后打开 http://localhost:8080/"
      );
    }
  }

  async function loadManifest() {
    showOverlay("正在初始化可视化器…", "正在加载 scenes/manifest.json …", null);
    try {
      const resp = await fetch("scenes/manifest.json", { cache: "no-cache" });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      state.manifest = await resp.json();
      hideOverlay();
      renderCaseCatalog();

      const params = new URLSearchParams(window.location.search);
      const requested = params.get("case");
      const firstId =
        requested && state.manifest.scenes.some((s) => s.id === requested)
          ? requested
          : state.manifest.scenes[0]
          ? state.manifest.scenes[0].id
          : null;
      if (firstId) {
        await loadSceneById(firstId);
      } else {
        showOverlay("暂无算例", "scenes/manifest.json 中尚未注册任何算例。", null);
      }
    } catch (err) {
      showOverlay(
        "无法加载 scenes/manifest.json",
        `获取算例清单失败 (${err.message})。请通过静态 Pages 站点或本地 HTTP 服务器打开本页面：`,
        "python3 -m http.server -d docs/viz 8080\n# 然后访问 http://localhost:8080/"
      );
    }
  }

  // ---------------------------------------------------------------------------
  // 9. Case Filtering & Sidebar Rendering
  // ---------------------------------------------------------------------------
  function matchesCategory(entry, cat) {
    if (cat === "all") return true;
    if (cat === "3d") return entry.dimension === 3;
    if (cat === "transient") {
      return Boolean(entry.is_transient || entry.is_modal || (entry.frame_count || 1) > 1);
    }
    const ec = (entry.category || "").toUpperCase();
    const target = cat.toUpperCase();
    if (target === "L2-L3") return ec.startsWith("L2") || ec.startsWith("L3");
    return ec === target || ec.startsWith(target + "-") || ec.startsWith(target + " ");
  }

  function renderCaseCatalog() {
    if (!state.manifest || !state.manifest.scenes) return;
    const entries = state.manifest.scenes.filter((e) =>
      matchesCategory(e, state.activeCategory)
    );
    state.filteredEntries = entries;
    dom.caseCountTag.textContent = `${entries.length} / ${state.manifest.scenes.length} 项`;

    dom.caseDropdown.innerHTML = "";
    dom.caseList.innerHTML = "";

    if (entries.length === 0) {
      const opt = document.createElement("option");
      opt.textContent = "该分类下暂无算例";
      dom.caseDropdown.appendChild(opt);
      dom.caseList.innerHTML = '<div class="empty-note">该分类下暂无算例</div>';
      return;
    }

    const activeId = state.activeScene ? state.activeScene.id : null;
    entries.forEach((entry) => {
      const opt = document.createElement("option");
      opt.value = entry.id;
      opt.textContent = `[${entry.dimension}D · ${entry.category}] ${entry.title}`;
      if (entry.id === activeId) opt.selected = true;
      dom.caseDropdown.appendChild(opt);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "case-item" + (entry.id === activeId ? " active" : "");
      btn.dataset.id = entry.id;

      const titleDiv = document.createElement("div");
      titleDiv.className = "case-item-title";
      titleDiv.textContent = entry.title;

      const metaDiv = document.createElement("div");
      metaDiv.className = "case-item-meta";
      metaDiv.innerHTML =
        `<span class="tag">${escapeHtml(entry.category)}</span>` +
        `<span class="tag ${entry.dimension === 3 ? "dim3" : ""}">${entry.dimension}D</span>` +
        (entry.is_modal
          ? '<span class="tag trans">模态</span>'
          : entry.is_transient || (entry.frame_count || 1) > 1
          ? `<span class="tag trans">瞬态 ${entry.frame_count || ""}帧</span>`
          : "") +
        (entry.badge ? `<span class="tag ok">${escapeHtml(entry.badge)}</span>` : "");

      btn.appendChild(titleDiv);
      btn.appendChild(metaDiv);
      btn.addEventListener("click", () => loadSceneById(entry.id));
      dom.caseList.appendChild(btn);
    });
  }

  function highlightActiveCaseInList(caseId) {
    dom.caseDropdown.value = caseId;
    const buttons = dom.caseList.querySelectorAll(".case-item");
    buttons.forEach((b) => {
      b.classList.toggle("active", b.dataset.id === caseId);
    });
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------------------------------------------------------------------
  // 10. Animation Loop
  // ---------------------------------------------------------------------------
  function animateLoop(ts) {
    requestAnimationFrame(animateLoop);
    if (!renderer || !threeScene || !camera) return;

    const dt = state.lastAnimTs ? Math.min((ts - state.lastAnimTs) / 1000, 0.1) : 0;
    state.lastAnimTs = ts;

    if (state.isPlaying && state.activeScene) {
      const isModal = Boolean(state.activeScene.mesh && state.activeScene.mesh.is_modal);
      if (isModal) {
        state.modalPhase = (state.modalPhase + dt * 3.2 * state.playSpeed) % (Math.PI * 2);
        applyCurrentFrameToWebGL();
      } else if (state.frameCount > 1) {
        const baseFps = state.frameCount <= 12 ? 2.5 : 12;
        const fps = baseFps * state.playSpeed;
        state.frameAccumulator += dt * fps;
        if (state.frameAccumulator >= 1.0) {
          const step = Math.floor(state.frameAccumulator);
          state.frameAccumulator -= step;
          state.frameIndex = (state.frameIndex + step) % state.frameCount;
          applyCurrentFrameToWebGL();
        }
      }
    }

    updateCameraTransform(false);
    renderer.render(threeScene, camera);
  }

  // ---------------------------------------------------------------------------
  // 11. UI Event Bindings
  // ---------------------------------------------------------------------------
  function bindUiEvents() {
    // Theme toggle
    const savedTheme = (() => {
      try {
        return localStorage.getItem("rustulation_viz_theme");
      } catch (_) {
        return null;
      }
    })();
    if (savedTheme === "light" || savedTheme === "dark") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
    const updateThemeLabel = () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      dom.themeToggle.textContent = isDark ? "切换浅色" : "切换深色";
    };
    updateThemeLabel();
    dom.themeToggle.addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("rustulation_viz_theme", next);
      } catch (_) {
        // ignore storage errors
      }
      updateThemeLabel();
      syncThreeBackground();
      renderCurveChart();
    });

    // Camera preset buttons
    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyCameraPreset(btn.getAttribute("data-cam"), false);
      });
    });

    // Display toggles
    dom.btnWireframe.addEventListener("click", () => {
      state.showWireframe = !state.showWireframe;
      dom.btnWireframe.classList.toggle("active", state.showWireframe);
      if (meshWireframe) meshWireframe.visible = state.showWireframe;
      if (meshAuxWireframe) meshAuxWireframe.visible = state.showWireframe;
    });

    dom.btnAxes.addEventListener("click", () => {
      state.showAxes = !state.showAxes;
      dom.btnAxes.classList.toggle("active", state.showAxes);
      if (helperGroup) helperGroup.visible = state.showAxes;
    });

    if (dom.btnXray) {
      dom.btnXray.addEventListener("click", () => {
        state.xraySolid = !state.xraySolid;
        dom.btnXray.classList.toggle("active", state.xraySolid);
        applyXrayMaterialState();
      });
    }

    dom.btnVectors.addEventListener("click", () => {
      state.showVectors = !state.showVectors;
      dom.btnVectors.classList.toggle("active", state.showVectors);
      if (vectorGroup) vectorGroup.visible = state.showVectors;
    });

    if (dom.btnLoads) {
      dom.btnLoads.addEventListener("click", () => {
        state.showLoads = !state.showLoads;
        dom.btnLoads.classList.toggle("active", state.showLoads);
        if (loadGroup) loadGroup.visible = state.showLoads;
        updateLoadLegendHud();
      });
    }

    // Scalar field & colormap
    dom.scalarSelect.addEventListener("change", () => {
      state.scalarIndex = Number(dom.scalarSelect.value) || 0;
      applyCurrentFrameToWebGL();
    });

    dom.colormapSelect.addEventListener("change", () => {
      state.colormap = dom.colormapSelect.value;
      // Rebuild vector arrow colors if vectors exist
      if (state.activeScene && state.activeScene.vectors && vectorGroup) {
        contentGroup.remove(vectorGroup);
        vectorGroup.traverse((obj) => {
          if (obj.geometry) obj.geometry.dispose();
          if (obj.material) obj.material.dispose();
        });
        vectorGroup = null;
        buildVectorObjects(state.activeScene.vectors);
      }
      applyCurrentFrameToWebGL();
    });

    // Deformation scale
    dom.deformSlider.addEventListener("input", () => {
      state.deformScale = parseFloat(dom.deformSlider.value) || 0;
      dom.deformVal.textContent = `${state.deformScale.toFixed(1)}x`;
      applyCurrentFrameToWebGL();
    });

    // Modal mode selector
    dom.modeSelect.addEventListener("change", () => {
      state.modalModeIndex = Number(dom.modeSelect.value) || 0;
      applyCurrentFrameToWebGL();
    });

    // XYZ Clipping planes
    const bindClip = (slider, labelEl, axisIdx) => {
      slider.addEventListener("input", () => {
        const val = parseInt(slider.value, 10);
        state.clipPct[axisIdx] = val;
        labelEl.textContent = `${val}%`;
        updateClippingPlanes();
      });
    };
    bindClip(dom.clipX, dom.clipXVal, 0);
    bindClip(dom.clipY, dom.clipYVal, 1);
    bindClip(dom.clipZ, dom.clipZVal, 2);

    dom.btnClipReset.addEventListener("click", () => {
      state.clipPct = [100, 100, 100];
      dom.clipX.value = "100";
      dom.clipY.value = "100";
      dom.clipZ.value = "100";
      dom.clipXVal.textContent = "100%";
      dom.clipYVal.textContent = "100%";
      dom.clipZVal.textContent = "100%";
      updateClippingPlanes();
    });

    // Animation controls
    dom.btnPlay.addEventListener("click", () => {
      state.isPlaying = !state.isPlaying;
      dom.btnPlay.textContent = state.isPlaying ? "⏸ 暂停" : "▶ 播放";
    });

    dom.btnPrevFrame.addEventListener("click", () => {
      state.isPlaying = false;
      dom.btnPlay.textContent = "▶ 播放";
      if (state.activeScene && state.activeScene.mesh && state.activeScene.mesh.is_modal) {
        state.modalPhase = (state.modalPhase - Math.PI / 15 + Math.PI * 2) % (Math.PI * 2);
      } else if (state.frameCount > 1) {
        state.frameIndex = (state.frameIndex - 1 + state.frameCount) % state.frameCount;
      }
      applyCurrentFrameToWebGL();
    });

    dom.btnNextFrame.addEventListener("click", () => {
      state.isPlaying = false;
      dom.btnPlay.textContent = "▶ 播放";
      if (state.activeScene && state.activeScene.mesh && state.activeScene.mesh.is_modal) {
        state.modalPhase = (state.modalPhase + Math.PI / 15) % (Math.PI * 2);
      } else if (state.frameCount > 1) {
        state.frameIndex = (state.frameIndex + 1) % state.frameCount;
      }
      applyCurrentFrameToWebGL();
    });

    dom.frameSlider.addEventListener("input", () => {
      state.isPlaying = false;
      dom.btnPlay.textContent = "▶ 播放";
      const val = parseInt(dom.frameSlider.value, 10) || 0;
      if (state.activeScene && state.activeScene.mesh && state.activeScene.mesh.is_modal) {
        state.modalPhase = (val / 60) * Math.PI * 2;
      } else {
        state.frameIndex = Math.max(0, Math.min(state.frameCount - 1, val));
      }
      applyCurrentFrameToWebGL();
    });

    dom.speedSelect.addEventListener("change", () => {
      state.playSpeed = parseFloat(dom.speedSelect.value) || 1.0;
    });

    // Category filter pills
    dom.catPills.querySelectorAll(".pill-btn").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.activeCategory = pill.getAttribute("data-cat") || "all";
        dom.catPills.querySelectorAll(".pill-btn").forEach((p) => {
          p.classList.toggle("active", p === pill);
        });
        renderCaseCatalog();
      });
    });

    dom.caseDropdown.addEventListener("change", () => {
      if (dom.caseDropdown.value) loadSceneById(dom.caseDropdown.value);
    });

    // Copy CLI command & deep link
    dom.btnCopyCmd.addEventListener("click", () => {
      copyTextWithFeedback(dom.sumCmd.textContent, dom.btnCopyCmd, "已复制");
    });
    dom.btnCopyLink.addEventListener("click", () => {
      copyTextWithFeedback(window.location.href, dom.btnCopyLink, "已复制链接");
    });

    // Spacebar toggles play/pause when not typing in an input
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) {
        if (!dom.animBar.classList.contains("hidden")) {
          e.preventDefault();
          state.isPlaying = !state.isPlaying;
          dom.btnPlay.textContent = state.isPlaying ? "⏸ 暂停" : "▶ 播放";
        }
      }
    });
  }

  function copyTextWithFeedback(text, btn, okLabel) {
    const orig = btn.textContent;
    const finish = () => {
      btn.textContent = okLabel;
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(finish).catch(() => {});
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        finish();
      } catch (_) {
        // ignore
      }
      document.body.removeChild(ta);
    }
  }

  // ---------------------------------------------------------------------------
  // 12. Bootstrap
  // ---------------------------------------------------------------------------
  function main() {
    bindUiEvents();
    if (initWebGL()) {
      loadManifest();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", main);
  } else {
    main();
  }
})();
