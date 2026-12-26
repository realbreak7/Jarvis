/* Jarvis Core — holographic reactor (cyan instrument face; lattice mind heritage). */
function initCore() {
  const host = byId("coreCanvas");
  const fallback = byId("coreFallback");
  const statusLabel = byId("coreStatusLabel");
  const wordmark = document.querySelector(".core-wordmark");
  const labels = {
    boot: "Initialisiert",
    idle: "Bereit",
    listening: "Hört zu",
    transcribing: "Transkribiert",
    thinking: "Denkt nach",
    speaking: "Spricht",
    error: "Fehler",
  };

  function syncStatus() {
    const state = document.body.dataset.state || "idle";
    if (statusLabel) statusLabel.textContent = labels[state] || labels.idle;
  }
  syncStatus();
  const statusObserver = new MutationObserver(syncStatus);
  statusObserver.observe(document.body, { attributes: true, attributeFilter: ["data-state"] });

  function showFallback() {
    if (fallback) fallback.hidden = false;
    if (host) host.hidden = true;
  }

  if (!window.THREE) {
    showFallback();
    toast("Three.js konnte nicht geladen werden — CSS-Fallback aktiv.");
    return;
  }

  try {
    const R = 3.2;
    const CYAN = 0x19d3e6;
    const TEAL = 0x0a7f95;
    const HI = 0xaef4ff;
    const DEEP = 0x061018;
    const WARN = 0xe26d76;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 80);
    camera.position.set(0, 0, 11.2);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
    host.append(renderer.domElement);
    if (renderer.outputColorSpace !== undefined) renderer.outputColorSpace = THREE.SRGBColorSpace;

    const root = new THREE.Group();
    scene.add(root);

    const additive = (color, opacity) =>
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
    const lineMat = (color, opacity) =>
      new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });

    const reduceMotion =
      typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
    const timeScale = reduceMotion ? 0.4 : 1;

    // —— Central energy core (IcosahedronGeometry — contract) ——
    const coreR = 0.42;
    const ico = new THREE.IcosahedronGeometry(coreR, 1);
    const energyCore = new THREE.Mesh(
      ico,
      new THREE.MeshBasicMaterial({
        color: CYAN,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      })
    );
    root.add(energyCore);

    // Opaque center plate: keeps reactor lines from washing through the HTML wordmark.
    const wordPlate = new THREE.Mesh(
      new THREE.CircleGeometry(0.72, 48),
      new THREE.MeshBasicMaterial({
        color: 0x020508,
        transparent: true,
        opacity: 0.9,
        depthWrite: true,
      })
    );
    wordPlate.position.z = 0.52;
    root.add(wordPlate);

    const coreLattice = new THREE.LineSegments(
      new THREE.EdgesGeometry(ico, 18),
      lineMat(HI, 0.55)
    );
    root.add(coreLattice);

    const coreGlow = new THREE.Mesh(
      new THREE.SphereGeometry(coreR * 1.15, 32, 24),
      additive(CYAN, 0.1)
    );
    root.add(coreGlow);

    // —— Radial tick band (blockCount — contract; fine geometric markings) ——
    const blockCount = 72;
    const tickR = 1.05;
    const tickGeo = new THREE.BoxGeometry(0.012, 0.055, 0.008);
    const ticks = new THREE.Group();
    root.add(ticks);
    const tickMeshes = [];
    for (let i = 0; i < blockCount; i++) {
      const major = i % 6 === 0;
      const mesh = new THREE.Mesh(
        tickGeo,
        additive(major ? HI : CYAN, major ? 0.55 : 0.28)
      );
      const a = (i / blockCount) * Math.PI * 2;
      const len = major ? 1.35 : 1;
      mesh.scale.set(1, len, 1);
      mesh.position.set(Math.cos(a) * tickR, Math.sin(a) * tickR, 0);
      mesh.rotation.z = a + Math.PI / 2;
      ticks.add(mesh);
      tickMeshes.push({ mesh, major, base: major ? 0.55 : 0.28 });
    }

    // —— Concentric precision rings (independent speeds) ——
    const ringDefs = [
      { r: 0.72, tube: 0.006, speed: 0.08, tilt: 0.0, opacity: 0.45 },
      { r: 1.28, tube: 0.005, speed: -0.05, tilt: 0.08, opacity: 0.38 },
      { r: 1.72, tube: 0.0045, speed: 0.035, tilt: -0.05, opacity: 0.32 },
      { r: 2.15, tube: 0.004, speed: -0.022, tilt: 0.12, opacity: 0.26 },
      { r: 2.55, tube: 0.0035, speed: 0.015, tilt: -0.1, opacity: 0.2 },
    ];
    const rings = ringDefs.map((def) => {
      const mesh = new THREE.Mesh(
        new THREE.TorusGeometry(def.r, def.tube, 8, 128),
        additive(CYAN, def.opacity)
      );
      mesh.rotation.x = Math.PI / 2 + def.tilt;
      root.add(mesh);
      return { mesh, def, speed: def.speed };
    });

    // Thin hairline discs for silhouette
    const hairlines = [0.95, 1.48, 2.35].map((r, i) => {
      const disc = new THREE.Mesh(
        new THREE.RingGeometry(r - 0.008, r + 0.008, 96),
        additive(TEAL, 0.14 - i * 0.02)
      );
      disc.rotation.x = -Math.PI / 2;
      disc.material.opacity = 0;
      root.add(disc);
      return { mesh: disc, base: 0.14 - i * 0.02 };
    });

    // —— Independent arc segments (arcDefs — contract) ——
    const arcs = new THREE.Group();
    root.add(arcs);
    const arcDefs = [
      { radius: 1.55, start: 0.2, length: 1.1, speed: 0.22, z: 0.02 },
      { radius: 1.9, start: 2.4, length: 0.9, speed: -0.16, z: -0.02 },
      { radius: 2.25, start: 4.0, length: 1.3, speed: 0.11, z: 0.03 },
      { radius: 2.45, start: 1.1, length: 0.7, speed: -0.28, z: -0.01 },
    ];
    const arcMeshes = arcDefs.map((def) => {
      const curve = new THREE.EllipseCurve(0, 0, def.radius, def.radius, def.start, def.start + def.length, false, 0);
      const pts = curve.getPoints(48);
      const geo = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(p.x, p.y, def.z)));
      const mesh = new THREE.Line(geo, lineMat(HI, 0.5));
      arcs.add(mesh);
      return { mesh, def };
    });

    // —— Sparse radial spokes (precision, not glow bars) ——
    const spokeCount = 12;
    const spokePos = [];
    for (let i = 0; i < spokeCount; i++) {
      const a = (i / spokeCount) * Math.PI * 2 + 0.08;
      spokePos.push(Math.cos(a) * 0.55, Math.sin(a) * 0.55, 0, Math.cos(a) * 2.05, Math.sin(a) * 2.05, 0);
    }
    const spokeGeo = new THREE.BufferGeometry();
    spokeGeo.setAttribute("position", new THREE.Float32BufferAttribute(spokePos, 3));
    const spokes = new THREE.LineSegments(spokeGeo, lineMat(TEAL, 0.18));
    root.add(spokes);

    // —— Inner HUD micro-arc ——
    const micro = new THREE.Mesh(
      new THREE.TorusGeometry(0.58, 0.004, 6, 64, Math.PI * 1.2),
      additive(HI, 0.4)
    );
    micro.rotation.x = Math.PI / 2;
    root.add(micro);

    // —— Thinking impulses only (particle-system: sparse, purposeful — not a cloud) ——
    function hash01(n) {
      const s = Math.sin(n) * 43758.5453;
      return s - Math.floor(s);
    }
    const impulseCount = reduceMotion ? 48 : 96;
    const impulsePos = new Float32Array(impulseCount * 3);
    const impulseSeed = new Float32Array(impulseCount);
    const impulseSpeed = new Float32Array(impulseCount);
    for (let i = 0; i < impulseCount; i++) {
      const a = hash01(i * 3.1) * Math.PI * 2;
      const elev = (hash01(i * 7.7) - 0.5) * 0.7;
      const rr = 1.4 + hash01(i * 11.3) * 1.3;
      impulsePos[i * 3] = Math.cos(a) * rr;
      impulsePos[i * 3 + 1] = Math.sin(a) * rr * 0.92;
      impulsePos[i * 3 + 2] = elev;
      impulseSeed[i] = hash01(i * 19.1);
      impulseSpeed[i] = 0.5 + hash01(i * 23.9) * 0.9;
    }
    const impulseGeo = new THREE.BufferGeometry();
    impulseGeo.setAttribute("position", new THREE.BufferAttribute(impulsePos, 3));
    impulseGeo.setAttribute("a_seed", new THREE.BufferAttribute(impulseSeed, 1));
    impulseGeo.setAttribute("a_speed", new THREE.BufferAttribute(impulseSpeed, 1));
    const impulseUniforms = {
      u_time: { value: 0 },
      u_size: { value: reduceMotion ? 3.5 : 4.5 },
      u_converge: { value: 0 },
      u_energy: { value: 0.4 },
      u_color: { value: new THREE.Color(CYAN) },
      u_hi: { value: new THREE.Color(HI) },
    };
    const impulseMat = new THREE.ShaderMaterial({
      uniforms: impulseUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        attribute float a_seed;
        attribute float a_speed;
        uniform float u_time;
        uniform float u_size;
        uniform float u_converge;
        uniform float u_energy;
        varying float vAlpha;
        varying float vSeed;
        void main() {
          vSeed = a_seed;
          float life = fract(a_seed + u_time * 0.12 * a_speed);
          vec3 home = position;
          vec3 core = home * 0.08;
          float ang = u_time * (0.4 + a_seed) * a_speed;
          vec3 drift = home + vec3(sin(ang) * 0.04, cos(ang * 0.8) * 0.03, sin(ang * 1.2) * 0.02);
          vec3 p = mix(drift, core, clamp(u_converge, 0.0, 1.0));
          // Traveling impulse along radial when thinking
          float pulse = step(0.55, u_converge) * (1.0 - life);
          p = mix(p, home * (0.15 + life * 0.85), pulse * 0.35);
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_PointSize = u_size * (8.0 / max(1.2, -mv.z)) * (0.55 + a_seed * 0.5 + u_converge * 0.4);
          vAlpha = (0.08 + u_energy * 0.2 + u_converge * 0.45) * (0.4 + 0.6 * sin(life * 3.14159));
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: `
        precision mediump float;
        uniform vec3 u_color;
        uniform vec3 u_hi;
        varying float vAlpha;
        varying float vSeed;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          float soft = smoothstep(0.5, 0.12, d);
          vec3 col = mix(u_color, u_hi, vSeed * 0.5);
          gl_FragColor = vec4(col, soft * vAlpha);
        }
      `,
    });
    const impulses = new THREE.Points(impulseGeo, impulseMat);
    impulses.visible = false;
    root.add(impulses);

    // —— Holographic scan ring (shader-glsl: fresnel shell for state / presentation) ——
    const holoUniforms = {
      u_time: { value: 0 },
      u_energy: { value: 0.45 },
      u_audio: { value: 0 },
      u_state: { value: 0 },
      u_color: { value: new THREE.Color(CYAN) },
      u_hi: { value: new THREE.Color(HI) },
    };
    const holoMat = new THREE.ShaderMaterial({
      uniforms: holoUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewDir;
        varying vec3 vWorldPos;
        uniform float u_time;
        uniform float u_energy;
        uniform float u_audio;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          float w = sin(u_time * 1.2 + position.y * 6.0) * (0.008 + 0.012 * u_energy + 0.02 * u_audio);
          vec3 pos = position + normal * w;
          vec4 world = modelMatrix * vec4(pos, 1.0);
          vWorldPos = world.xyz;
          vViewDir = normalize(cameraPosition - world.xyz);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
        }
      `,
      fragmentShader: `
        precision highp float;
        varying vec3 vNormal;
        varying vec3 vViewDir;
        varying vec3 vWorldPos;
        uniform float u_time;
        uniform float u_energy;
        uniform float u_audio;
        uniform float u_state;
        uniform vec3 u_color;
        uniform vec3 u_hi;
        float hash21(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p){
          vec2 i = floor(p), f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(mix(hash21(i), hash21(i+vec2(1.0,0.0)), u.x),
                     mix(hash21(i+vec2(0.0,1.0)), hash21(i+vec2(1.0,1.0)), u.x), u.y);
        }
        float fbm(vec2 p){
          float v = 0.0, a = 0.5;
          mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
          for (int i = 0; i < 4; i++) { v += a * noise(p); p = rot * p * 2.05; a *= 0.5; }
          return v;
        }
        void main() {
          vec3 n = normalize(vNormal);
          vec3 v = normalize(vViewDir);
          float fres = pow(1.0 - max(dot(n, v), 0.0), 2.6);
          float scan = 0.5 + 0.5 * sin(vWorldPos.y * 14.0 + u_time * (1.5 + u_energy));
          float bands = fbm(vWorldPos.xy * 2.0 + u_time * 0.12);
          float speak = step(2.5, u_state) * step(u_state, 3.5);
          float err = step(3.5, u_state);
          vec3 col = mix(u_color, u_hi, fres * 0.65 + bands * 0.15);
          col = mix(col, vec3(0.89, 0.43, 0.46), err * 0.5);
          float alpha = fres * (0.12 + 0.2 * u_energy) + bands * 0.06 * scan
            + speak * u_audio * fres * 0.35;
          gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.55));
        }
      `,
    });
    const holoShell = new THREE.Mesh(new THREE.IcosahedronGeometry(2.7, 2), holoMat);
    holoShell.visible = false;
    root.add(holoShell);

    // Listening breath halo
    const breathRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.35, 0.008, 8, 96),
      additive(HI, 0)
    );
    breathRing.rotation.x = Math.PI / 2;
    root.add(breathRing);

    const ease = (current, target, dt, ms) => {
      const k = 1 - Math.exp((-dt * 1000) / Math.max(ms, 1));
      return current + (target - current) * k;
    };

    let brightness = 0.55;
    let corePulse = 0.5;
    let breath = 1;
    let rotBoost = 1;
    let energy = 0.45;
    let converge = 0;
    let audioSmooth = 0;
    let micSmooth = 0;
    let lastState = "";
    let transitionImpulse = 0;
    let bootT = 0;
    let visualBootDone = false;
    let wordmarkOpacity = 0;
    let readyPulse = 0;
    let failAmount = 0;
    let elapsed = 0;
    let last = performance.now();
    let alive = true;
    const stateCode = { idle: 0, boot: 0, listening: 1, transcribing: 1, thinking: 2, speaking: 3, error: 4 };

    // Boot: start nearly black — reactor assembles against dark field.
    energyCore.material.opacity = 0;
    coreLattice.material.opacity = 0;
    coreGlow.material.opacity = 0;
    ticks.visible = false;
    arcs.visible = false;
    holoShell.visible = false;
    impulses.visible = false;
    rings.forEach((r) => {
      r.mesh.material.opacity = 0;
      r.mesh.scale.setScalar(1.45);
    });
    if (wordmark) wordmark.style.opacity = "0";

    function applyBootReveal(t) {
      // Cinematic assembly (visual only — never gates backend READY).
      // 0–0.7: faint core ignition
      // 0.7–2.4: mechanical rings collapse inward, independent spin
      // 2.4–3.6: ticks/arcs lock, energy rises
      // 3.6–4.8: wordmark materializes; shell + impulses
      const smooth = (a, b, x) => {
        const u = Math.max(0, Math.min(1, (x - a) / Math.max(1e-6, b - a)));
        return u * u * (3 - 2 * u);
      };

      if (t < 0.7) {
        const p = smooth(0, 0.7, t);
        energyCore.material.opacity = 0.08 * p;
        coreLattice.material.opacity = 0.2 * p;
        coreGlow.material.opacity = 0.04 * p;
        wordPlate.material.opacity = 0.55 + 0.35 * p;
      } else if (t < 2.4) {
        energyCore.material.opacity = 0.14 + 0.08 * smooth(0.7, 2.4, t);
        coreLattice.material.opacity = 0.35 + 0.2 * smooth(0.7, 2.4, t);
        coreGlow.material.opacity = 0.06 + 0.04 * smooth(0.7, 2.4, t);
        ticks.visible = true;
        const p = smooth(0.7, 2.4, t);
        rings.forEach((r, i) => {
          const local = Math.max(0, Math.min(1, p * rings.length - i));
          const assembled = local * local * (3 - 2 * local);
          r.mesh.material.opacity = assembled * r.def.opacity;
          r.mesh.scale.setScalar(1.45 - 0.45 * assembled);
        });
        hairlines.forEach((h, i) => {
          h.mesh.material.opacity = Math.max(0, (p * 3 - i) * 0.35) * h.base;
        });
        tickMeshes.forEach((item, i) => {
          item.mesh.material.opacity = i / blockCount < p ? item.base * p : 0;
        });
      } else if (t < 3.6) {
        energyCore.material.opacity = 0.22;
        coreLattice.material.opacity = 0.55;
        coreGlow.material.opacity = 0.1;
        arcs.visible = true;
        const p = smooth(2.4, 3.6, t);
        rings.forEach((r) => {
          r.mesh.material.opacity = r.def.opacity;
          r.mesh.scale.setScalar(1);
        });
        hairlines.forEach((h) => {
          h.mesh.material.opacity = h.base;
        });
        tickMeshes.forEach((item) => {
          item.mesh.material.opacity = item.base;
        });
        arcs.children.forEach((child, i) => {
          if (child.material) child.material.opacity = Math.max(0, (p * 4 - i) * 0.18);
        });
        wordmarkOpacity = Math.max(wordmarkOpacity, Math.min(1, smooth(2.8, 3.6, t)));
      } else {
        holoShell.visible = true;
        impulses.visible = true;
        const p = Math.min(1, smooth(3.6, 4.6, t));
        holoMat.opacity = p * 0.9;
        impulseMat.opacity = p;
        wordmarkOpacity = Math.max(wordmarkOpacity, Math.min(1, smooth(3.2, 4.2, t)));
        rings.forEach((r) => {
          r.mesh.scale.setScalar(1);
          r.mesh.material.opacity = r.def.opacity;
        });
        if (t >= 4.8) visualBootDone = true;
      }
    }

    function render(now) {
      if (!alive) return;
      requestAnimationFrame(render);

      const onCore = document.body.dataset.view === "core";
      const pageVisible = document.visibilityState !== "hidden";
      if (!onCore || !pageVisible) return;

      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      elapsed += dt * timeScale;

      const state = document.body.dataset.state || "idle";
      // Real Bridge levels only — no synthetic substitutes (report if silent TTS).
      const micRaw = state === "listening" || state === "transcribing"
        ? (typeof microphoneLevel === "number" ? microphoneLevel : 0)
        : 0;
      const playRaw = state === "speaking"
        ? (typeof playbackLevel === "number" ? playbackLevel : 0)
        : 0;
      micSmooth = ease(micSmooth, micRaw, dt, micRaw > micSmooth ? 50 : 160);
      audioSmooth = ease(audioSmooth, playRaw, dt, playRaw > audioSmooth ? 40 : 180);

      if (state !== lastState) {
        transitionImpulse = 1;
        lastState = state;
      }
      transitionImpulse = ease(transitionImpulse, 0, dt, 420);

      let targetBright = 0.55;
      let targetPulse = 0.5;
      let targetBreath = 1;
      let targetBoost = 1;
      let targetEnergy = 0.45;
      let targetConverge = 0;

      // Backend-driven cinematic flags (never fake READY).
      if (document.body.dataset.bootPulse === "1") {
        readyPulse = 1;
        document.body.dataset.bootPulse = "0";
      }
      if (document.body.dataset.bootFail === "1") {
        failAmount = 1;
        document.body.dataset.bootFail = "0";
      }
      readyPulse = ease(readyPulse, 0, dt, 520);
      failAmount = ease(failAmount, state === "error" ? 1 : 0, dt, 380);

      if (state === "boot") {
        bootT += dt;
        applyBootReveal(bootT);
        targetBright = 0.28 + 0.35 * Math.min(1, bootT / 4.8);
        targetBoost = 1.35 + 0.45 * Math.min(1, bootT / 4.8);
        targetEnergy = 0.35 + 0.35 * Math.min(1, bootT / 4.8);
        targetConverge = 0.08;
        targetPulse = 0.4 + 0.2 * Math.min(1, bootT / 4.8);
      } else if (state === "listening" || state === "transcribing") {
        targetBright = 0.7 + micSmooth * 0.25;
        targetPulse = 0.55 + micSmooth * 0.35;
        targetBreath = 1 + micSmooth * 0.085;
        targetBoost = 1.15;
        targetEnergy = 0.55 + micSmooth * 0.4;
        targetConverge = 0.05;
        wordmarkOpacity = ease(wordmarkOpacity, 1, dt, 360);
      } else if (state === "thinking") {
        targetBright = 0.88;
        targetPulse = 0.78 + 0.12 * Math.sin(elapsed * 2.2);
        targetBreath = 1.02;
        targetBoost = 1.85;
        targetEnergy = 0.92;
        targetConverge = 0.85;
        wordmarkOpacity = ease(wordmarkOpacity, 1, dt, 360);
      } else if (state === "speaking") {
        targetBright = 0.65 + audioSmooth * 0.32;
        targetPulse = 0.5 + audioSmooth * 0.55;
        targetBreath = 1 + audioSmooth * 0.04;
        targetBoost = 1.2;
        targetEnergy = 0.55 + audioSmooth * 0.4;
        targetConverge = 0.12 + audioSmooth * 0.15;
        wordmarkOpacity = ease(wordmarkOpacity, 1, dt, 360);
      } else if (state === "error") {
        targetBright = 0.28;
        targetPulse = 0.22;
        targetBreath = 1;
        targetBoost = 0.25;
        targetEnergy = 0.18;
        targetConverge = 0;
        wordmarkOpacity = ease(wordmarkOpacity, 1, dt, 360);
        // Desync rings on failure — restrained, no orange.
        rings.forEach((r, i) => {
          r.mesh.rotation.z += dt * (0.35 + i * 0.12) * failAmount;
          r.mesh.material.color.setHex(failAmount > 0.2 ? WARN : CYAN);
        });
        energyCore.material.color.setHex(failAmount > 0.15 ? WARN : CYAN);
      } else {
        if (!visualBootDone && bootT < 4.8) {
          bootT = 4.8;
          applyBootReveal(bootT);
          visualBootDone = true;
        }
        // IDLE: calm continuous motion (+ optional one-shot ready pulse)
        targetBright = 0.52 + 0.04 * Math.sin(elapsed * 0.55) + readyPulse * 0.55;
        targetPulse = 0.48 + 0.06 * Math.sin(elapsed * 0.9) + readyPulse * 0.7;
        targetBreath = 1 + 0.012 * Math.sin(elapsed * 0.45) + readyPulse * 0.08;
        targetBoost = 1 + readyPulse * 1.4;
        targetEnergy = 0.42 + 0.05 * Math.sin(elapsed * 0.35) + readyPulse * 0.75;
        targetConverge = 0.04 + readyPulse * 0.35;
        wordmarkOpacity = ease(wordmarkOpacity, 1, dt, 480);
        if (readyPulse > 0.02) {
          energyCore.material.color.setHex(HI);
          coreGlow.material.opacity = 0.1 + readyPulse * 0.35;
        } else {
          energyCore.material.color.setHex(CYAN);
        }
      }

      brightness = ease(brightness, targetBright, dt, 380);
      corePulse = ease(corePulse, targetPulse, dt, 360);
      breath = ease(breath, targetBreath, dt, 280);
      rotBoost = ease(rotBoost, targetBoost, dt, 500);
      energy = ease(energy, targetEnergy, dt, 400);
      converge = ease(converge, targetConverge, dt, 480);

      if (wordmark) wordmark.style.opacity = String(wordmarkOpacity);

      const scale = breath * (1 + transitionImpulse * 0.035);
      root.scale.setScalar(scale);

      // Central core pulse
      const coreScale = 0.92 + corePulse * 0.22 + transitionImpulse * 0.08;
      energyCore.scale.setScalar(coreScale);
      coreLattice.scale.setScalar(coreScale);
      coreGlow.scale.setScalar(coreScale * (1.05 + corePulse * 0.1 + readyPulse * 0.2));
      // Keep the center quieter so the wordmark plate stays legible.
      if (!(state === "boot" && !visualBootDone)) {
        energyCore.material.opacity = 0.08 + brightness * 0.12 + corePulse * 0.08 + readyPulse * 0.2;
        coreLattice.material.opacity = 0.18 + brightness * 0.2;
        coreGlow.material.opacity = 0.06 + corePulse * 0.14 + (state === "thinking" ? 0.08 : 0) + readyPulse * 0.25;
      }
      wordPlate.material.opacity = 0.82 + (1 - Math.min(1, wordmarkOpacity)) * 0.08;
      coreLattice.material.color.setHex(state === "error" ? WARN : HI);
      if (state === "error") energyCore.material.color.setHex(WARN);
      else if (readyPulse <= 0.02) energyCore.material.color.setHex(CYAN);
      energyCore.rotation.y += 0.25 * dt * rotBoost;
      energyCore.rotation.x += 0.09 * dt * rotBoost;
      coreLattice.rotation.copy(energyCore.rotation);

      // Rings: independent speeds, never restart on state change
      const assembling = state === "boot" && !visualBootDone;
      rings.forEach((r) => {
        const spinMul = assembling ? 3.2 : 1;
        r.mesh.rotation.z += r.speed * rotBoost * spinMul * dt;
        if (assembling) return; // opacity/scale owned by applyBootReveal
        const listenLift = state === "listening" ? micSmooth * 0.12 : 0;
        const speakLift = state === "speaking" ? audioSmooth * 0.08 : 0;
        r.mesh.material.opacity = r.def.opacity * (0.75 + brightness * 0.4) + listenLift + speakLift + transitionImpulse * 0.15;
        r.mesh.scale.setScalar(1 + (state === "listening" ? micSmooth * 0.04 : 0) + (state === "speaking" ? audioSmooth * 0.02 : 0) + readyPulse * 0.06);
        if (state !== "error") r.mesh.material.color.setHex(CYAN);
      });

      // Ticks: occasional traveling light impulse (idle / thinking)
      const travel = (elapsed * 0.7) % 1;
      tickMeshes.forEach((item, i) => {
        const u = i / blockCount;
        let op = item.base * (0.7 + brightness * 0.5);
        if (state === "idle" || state === "thinking") {
          const d = Math.abs(((u - travel + 1) % 1) - 0);
          const near = d < 0.04 || d > 0.96;
          if (near) op += state === "thinking" ? 0.45 : 0.25;
        }
        if (state === "listening") op += micSmooth * (0.15 + 0.1 * Math.sin(i * 0.4 + elapsed * 3));
        if (state === "speaking") op += audioSmooth * 0.2 * Math.abs(Math.sin(i * 0.35));
        item.mesh.material.opacity = Math.min(0.95, op + transitionImpulse * 0.2);
      });
      ticks.rotation.z += 0.04 * dt * rotBoost;

      // Arcs
      arcMeshes.forEach((item, i) => {
        item.mesh.rotation.z += item.def.speed * rotBoost * dt;
        let op = 0.35 + brightness * 0.25;
        if (state === "thinking") op += 0.2 * Math.max(0, Math.sin(elapsed * 3 - i));
        item.mesh.material.opacity = Math.min(0.85, op + transitionImpulse * 0.25);
      });
      micro.rotation.z -= 0.35 * dt * rotBoost;

      breathRing.scale.setScalar(1 + (state === "listening" ? micSmooth * 0.25 : 0));
      breathRing.material.opacity =
        state === "listening" || state === "transcribing"
          ? 0.15 + micSmooth * 0.4
          : ease(breathRing.material.opacity, 0, dt, 300);

      // Impulses + holo shell
      impulseUniforms.u_time.value = elapsed;
      impulseUniforms.u_converge.value = converge;
      impulseUniforms.u_energy.value = energy;
      impulses.visible = visualBootDone && (converge > 0.08 || state === "thinking");
      impulses.rotation.z += 0.08 * dt * (state === "thinking" ? 1.5 : 0.4);

      holoUniforms.u_time.value = elapsed;
      holoUniforms.u_energy.value = energy;
      holoUniforms.u_audio.value = Math.max(audioSmooth, micSmooth);
      holoUniforms.u_state.value = stateCode[state] ?? 0;
      holoShell.scale.setScalar(1 + (state === "listening" ? micSmooth * 0.03 : 0) + transitionImpulse * 0.02);
      holoShell.rotation.y += 0.04 * dt;
      holoShell.rotation.x = Math.sin(elapsed * 0.2) * 0.04;

      // Subtle camera depth
      camera.position.x = Math.sin(elapsed * 0.12) * 0.12;
      camera.position.y = Math.cos(elapsed * 0.09) * 0.08;
      camera.lookAt(0, 0, 0);

      renderer.render(scene, camera);
    }

    function resize() {
      const width = host.clientWidth;
      const height = host.clientHeight;
      if (!width || !height) return;
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    }

    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();
    requestAnimationFrame(render);

    renderer.domElement.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      alive = false;
      showFallback();
      toast("GPU-Kontext verloren. CSS-Fallback aktiv — Oberfläche bleibt nutzbar.");
    });
    renderer.domElement.addEventListener("webglcontextrestored", () => {
      alive = true;
      if (fallback) fallback.hidden = true;
      if (host) host.hidden = false;
      requestAnimationFrame(render);
    });
    window.addEventListener("beforeunload", () => {
      alive = false;
      observer.disconnect();
      statusObserver.disconnect();
      renderer.setAnimationLoop?.(null);
      root.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) m.dispose();
        }
      });
      renderer.dispose();
    });
  } catch (error) {
    showFallback();
    toast(`Core-3D nicht verfügbar: ${error.message || error}`);
  }
}
