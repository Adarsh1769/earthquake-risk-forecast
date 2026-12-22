(() => {
  const START_YEAR = 1990;
  const END_YEAR = 2026;
  const SPEED_STEPS = [
    { label: "1×", ms: 1300 },
    { label: "2×", ms: 680 },
    { label: "4×", ms: 340 },
    { label: "0.5×", ms: 2400 },
  ];

  // Application state
  const state = {
    metrics: null,
    riskGrid: [],
    earthquakesByYear: {},
    yearlyTop: {},
    majorQuakes: [],
    cumulativeByYear: {},
    activeYear: 2004, // Start on an iconic year so spikes + callout shine immediately
    isPlaying: true,
    speedIdx: 0,
    showHeatmap: true,
    autoRotate: true,
    userInteracting: false,
    codeLineIdx: 0,
    maxRisk: 0.9,
  };

  let globe = null;
  let heatmapMesh = null;
  let orbitProgressMesh = null;
  let orbitGroup = null;
  let playTimer = null;
  let codeTimer = null;
  let calloutRaf = null;
  let currentCallouts = [];

  // DOM refs
  const els = {
    globeStage: document.getElementById("globeStage"),
    globeViz: document.getElementById("globeViz"),
    calloutSvg: document.getElementById("calloutSvg"),
    calloutLayer: document.getElementById("calloutLayer"),
    loadingOverlay: document.getElementById("loadingOverlay"),
    activeYear: document.getElementById("activeYear"),
    yearQuakeCount: document.getElementById("yearQuakeCount"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    playIcon: document.getElementById("playIcon"),
    playLabel: document.getElementById("playLabel"),
    prevYearBtn: document.getElementById("prevYearBtn"),
    nextYearBtn: document.getElementById("nextYearBtn"),
    speedBtn: document.getElementById("speedBtn"),
    yearScrubber: document.getElementById("yearScrubber"),
    toggleHeatmapBtn: document.getElementById("toggleHeatmapBtn"),
    toggleRotateBtn: document.getElementById("toggleRotateBtn"),
    resetViewBtn: document.getElementById("resetViewBtn"),
    legendTitle: document.getElementById("legendTitle"),
    legendTicks: document.getElementById("legendTicks"),
    statQuakes: document.getElementById("statQuakes"),
    statTestYears: document.getElementById("statTestYears"),
    statCaught: document.getElementById("statCaught"),
    modelAuc: document.getElementById("modelAuc"),
    baseAuc: document.getElementById("baseAuc"),
    modelTop5: document.getElementById("modelTop5"),
    baseTop5: document.getElementById("baseTop5"),
    evalFootnote: document.getElementById("evalFootnote"),
    runningTag: document.getElementById("runningTag"),
    forecastCode: document.getElementById("forecastCode"),
    activityChart: document.getElementById("activityChart"),
    chartActiveInfo: document.getElementById("chartActiveInfo"),
  };

  // --- Color Helpers (blue -> cyan -> yellow -> orange -> red) ---
  function riskToRgba(norm) {
    const t = Math.max(0, Math.min(1, norm));
    // Piecewise stops matching the vertical legend
    const stops = [
      { p: 0.0, r: 15, g: 38, b: 120, a: 0.0 },
      { p: 0.14, r: 29, g: 78, b: 216, a: 0.42 },
      { p: 0.36, r: 6, g: 182, b: 212, a: 0.68 },
      { p: 0.62, r: 250, g: 204, b: 21, a: 0.80 },
      { p: 0.82, r: 249, g: 115, b: 22, a: 0.90 },
      { p: 1.0, r: 239, g: 68, b: 68, a: 0.96 },
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const a = stops[i];
      const b = stops[i + 1];
      if (t >= a.p && t <= b.p) {
        const f = (t - a.p) / (b.p - a.p);
        return [
          Math.round(a.r + (b.r - a.r) * f),
          Math.round(a.g + (b.g - a.g) * f),
          Math.round(a.b + (b.b - a.b) * f),
          a.a + (b.a - a.a) * f,
        ];
      }
    }
    return [239, 68, 68, 0.96];
  }

  function quakeColor(mag) {
    if (mag >= 8.0) return "#ffffff";
    if (mag >= 7.2) return "#ff5533";
    if (mag >= 6.5) return "#fb923c";
    if (mag >= 6.0) return "#facc15";
    return "#f97316";
  }

  function ringColorFn(mag) {
    if (mag >= 8.0) return (t) => `rgba(255, 255, 255, ${Math.max(0, 1 - t)})`;
    if (mag >= 7.2) return (t) => `rgba(255, 78, 52, ${Math.max(0, 0.95 - t)})`;
    return (t) => `rgba(251, 146, 60, ${Math.max(0, 0.78 - t)})`;
  }

  // --- Data Loading ---
  async function loadData() {
    const [metricsRes, riskRes, eqRes] = await Promise.all([
      fetch("public/data/metrics.json"),
      fetch("public/data/risk_grid.json"),
      fetch("public/data/earthquakes_by_year.json"),
    ]);

    if (!metricsRes.ok || !riskRes.ok || !eqRes.ok) {
      throw new Error("Failed to fetch forecast JSON assets from public/data/.");
    }

    state.metrics = await metricsRes.json();
    state.riskGrid = await riskRes.json();
    const eqPayload = await eqRes.json();

    state.earthquakesByYear = eqPayload.years || {};
    state.yearlyTop = eqPayload.yearly_top || {};
    state.majorQuakes = eqPayload.major_quakes || [];

    // Precompute cumulative quake counts
    let running = 0;
    for (let y = START_YEAR; y <= END_YEAR; y++) {
      const list = state.earthquakesByYear[String(y)] || [];
      running += list.length;
      state.cumulativeByYear[y] = running;
    }

    // Calibrate color scale upper bound cleanly against model max
    const observedMax = state.metrics.risk_summary?.max || 0.9;
    state.maxRisk = Math.max(0.2, Math.min(0.95, observedMax));
  }

  // --- Populate Metrics & Legend ---
  function renderMetricsUI() {
    const m = state.metrics;
    if (!m) return;

    const forecastYear = m.forecast_year || 2026;
    els.legendTitle.textContent = `risk in ${forecastYear}`;

    const topPct = Math.round(state.maxRisk * 100);
    const midHigh = Math.round(state.maxRisk * 50);
    const midLow = Math.round(state.maxRisk * 20);
    els.legendTicks.innerHTML = `
      <span>${topPct}%</span>
      <span>${midHigh}%</span>
      <span>${midLow}%</span>
      <span>0%</span>
    `;

    els.statTestYears.textContent = `${m.test_years[0]} to ${m.test_years[1]}`;
    els.statCaught.textContent = `${m.model.top5_capture_pct.toFixed(1)}% in top 5% of map`;
    els.modelAuc.textContent = m.model.roc_auc.toFixed(4);
    els.baseAuc.textContent = m.baseline.roc_auc.toFixed(4);
    els.modelTop5.textContent = `${m.model.top5_capture_pct.toFixed(1)}%`;
    els.baseTop5.textContent = `${m.baseline.top5_capture_pct.toFixed(1)}%`;

    const aucDelta = m.model.roc_auc - m.baseline.roc_auc;
    const capDelta = m.model.top5_capture_pct - m.baseline.top5_capture_pct;
    const aucSign = aucDelta >= 0 ? "+" : "";
    const capSign = capDelta >= 0 ? "+" : "";
    els.evalFootnote.textContent = `Delta vs. baseline (${m.baseline.name}): ${aucSign}${aucDelta.toFixed(4)} AUC, ${capSign}${capDelta.toFixed(1)} pp Top 5%. Partial 2026 excluded from test metrics.`;
  }

  // --- Build Smooth Equirectangular Heatmap Canvas Texture ---
  function createHeatmapOverlayTexture() {
    // 2°×2° native resolution = 180×90; render smoothly onto 720×360 with soft blur
    const gridW = 180;
    const gridH = 90;
    const rawGrid = new Float32Array(gridW * gridH);

    for (const cell of state.riskGrid) {
      const col = Math.max(0, Math.min(gridW - 1, Math.floor((cell.lng + 180) / 2)));
      // Canvas Y=0 is north pole (+90°), Y=89 is south pole (-90°)
      const row = Math.max(0, Math.min(gridH - 1, Math.floor((90 - cell.lat) / 2)));
      rawGrid[row * gridW + col] = Math.max(rawGrid[row * gridW + col], cell.risk);
    }

    // Small native-grid canvas with crisp cell values
    const small = document.createElement("canvas");
    small.width = gridW;
    small.height = gridH;
    const sctx = small.getContext("2d");
    const imgData = sctx.createImageData(gridW, gridH);

    const maxR = state.maxRisk;
    for (let i = 0; i < gridW * gridH; i++) {
      const rVal = rawGrid[i];
      if (rVal <= 0.002) continue;
      // Nonlinear stretch so subtle tectonic zones (blue/cyan) and hot zones (orange/red) both read clearly
      const norm = Math.pow(Math.min(1, rVal / maxR), 0.72);
      const [r, g, b, a] = riskToRgba(norm);
      const off = i * 4;
      imgData.data[off] = r;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = b;
      imgData.data[off + 3] = Math.round(a * 255);
    }
    sctx.putImageData(imgData, 0, 0);

    // Upscale onto high-res equirectangular texture with gentle Gaussian glow
    const hiW = 1024;
    const hiH = 512;
    const canvas = document.createElement("canvas");
    canvas.width = hiW;
    canvas.height = hiH;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, hiW, hiH);

    // Soft bloom pass + sharper core pass
    ctx.filter = "blur(6px)";
    ctx.globalAlpha = 0.75;
    ctx.drawImage(small, 0, 0, hiW, hiH);
    ctx.filter = "blur(2px)";
    ctx.globalAlpha = 0.9;
    ctx.drawImage(small, 0, 0, hiW, hiH);
    ctx.filter = "none";
    ctx.globalAlpha = 1;

    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.ClampToEdgeWrapping;
    texture.needsUpdate = true;
    return texture;
  }

  // --- Decorative Orbital Ring & Progress Arc ---
  function addOrbitalRing() {
    const scene = globe.scene();
    const radius = globe.getGlobeRadius() * 1.18;

    orbitGroup = new THREE.Group();
    orbitGroup.rotation.x = THREE.MathUtils.degToRad(68);
    orbitGroup.rotation.y = THREE.MathUtils.degToRad(-18);

    // Faint full background orbital ring
    const trackGeo = new THREE.TorusGeometry(radius, 0.22, 8, 180);
    const trackMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.16,
    });
    orbitGroup.add(new THREE.Mesh(trackGeo, trackMat));

    // Secondary subtle dashed outer ring
    const outerGeo = new THREE.TorusGeometry(radius * 1.045, 0.12, 6, 180);
    const outerMat = new THREE.MeshBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.14,
    });
    orbitGroup.add(new THREE.Mesh(outerGeo, outerMat));

    scene.add(orbitGroup);
    updateOrbitProgress(state.activeYear);
  }

  function updateOrbitProgress(year) {
    if (!orbitGroup) return;
    if (orbitProgressMesh) {
      orbitGroup.remove(orbitProgressMesh);
      orbitProgressMesh.geometry.dispose();
      orbitProgressMesh.material.dispose();
      orbitProgressMesh = null;
    }
    const progress = Math.max(0.02, (year - START_YEAR) / (END_YEAR - START_YEAR));
    const arcAngle = progress * Math.PI * 2;
    const radius = globe.getGlobeRadius() * 1.18;

    const arcGeo = new THREE.TorusGeometry(radius, 0.52, 8, Math.max(16, Math.round(160 * progress)), arcAngle);
    const arcMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.85,
    });
    orbitProgressMesh = new THREE.Mesh(arcGeo, arcMat);
    orbitGroup.add(orbitProgressMesh);
  }

  // --- Initialize 3D Globe ---
  async function initGlobe() {
    const width = els.globeStage.clientWidth || window.innerWidth - 352;
    const height = els.globeStage.clientHeight || window.innerHeight - 44;

    globe = Globe()(els.globeViz)
      .width(width)
      .height(height)
      .backgroundColor("rgba(0,0,0,0)")
      .showAtmosphere(true)
      .atmosphereColor("#38bdf8")
      .atmosphereAltitude(0.14)
      .showGraticules(true)
      .pointsData([])
      .pointLat("lat")
      .pointLng("lng")
      .pointAltitude((d) => {
        // Exponential magnitude scaling so M8+ spikes dramatically tower
        const norm = Math.max(0, d.mag - 5.3);
        return 0.015 + Math.pow(norm, 1.9) * 0.032;
      })
      .pointRadius((d) => 0.16 + Math.pow(Math.max(0, d.mag - 5.4), 1.35) * 0.14)
      .pointColor((d) => quakeColor(d.mag))
      .pointResolution(10)
      .pointLabel((d) => `
        <div class="globe-tooltip">
          <div style="color:${quakeColor(d.mag)};font-weight:700;">M${d.mag.toFixed(1)} · ${d.year}</div>
          <div>${escapeHtml(d.place)}</div>
          <div style="color:#94a3b8;font-size:10px;margin-top:2px;">depth ${d.depth} km · ${d.time.slice(0, 10)}</div>
        </div>
      `)
      .ringsData([])
      .ringLat("lat")
      .ringLng("lng")
      .ringMaxRadius((d) => 1.8 + Math.max(0, d.mag - 5.5) * 2.4)
      .ringPropagationSpeed((d) => 1.6 + Math.max(0, d.mag - 6.0) * 0.9)
      .ringRepeatPeriod((d) => (d.mag >= 7.5 ? 700 : 1200))
      .ringColor((d) => ringColorFn(d.mag));

    // Deep dark ocean material
    const globeMat = globe.globeMaterial();
    globeMat.color = new THREE.Color("#071020");
    globeMat.emissive = new THREE.Color("#040a14");
    globeMat.emissiveIntensity = 0.55;
    globeMat.shininess = 0.35;

    // Tune graticule appearance
    const scene = globe.scene();
    scene.traverse((obj) => {
      if (obj.isLineSegments && obj.material) {
        obj.material.color = new THREE.Color("#1e293b");
        obj.material.opacity = 0.25;
        obj.material.transparent = true;
      }
    });

    // Subtle lighting
    const ambient = new THREE.AmbientLight(0xcbd5e1, 1.35);
    const dir = new THREE.DirectionalLight(0x93c5fd, 0.9);
    dir.position.set(180, 140, 220);
    scene.add(ambient, dir);

    // Add AI risk heatmap sphere overlay slightly above ocean surface
    const radius = globe.getGlobeRadius();
    const hmGeo = new THREE.SphereGeometry(radius * 1.003, 96, 64);
    const hmTex = createHeatmapOverlayTexture();
    const hmMat = new THREE.MeshBasicMaterial({
      map: hmTex,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      blending: THREE.NormalBlending,
    });
    heatmapMesh = new THREE.Mesh(hmGeo, hmMat);
    // Align Three.js SphereGeometry UV seam with globe.gl lat/lng convention
    heatmapMesh.rotation.y = -Math.PI / 2;
    scene.add(heatmapMesh);

    // Add orbital ring
    addOrbitalRing();

    // Load crisp subtle continent outlines (world-atlas TopoJSON with local fallback)
    try {
      let worldRes = null;
      try {
        worldRes = await fetch("https://unpkg.com/world-atlas@2/countries-110m.json");
      } catch (_) {
        worldRes = null;
      }
      if (!worldRes || !worldRes.ok) {
        worldRes = await fetch("public/vendor/countries-110m.json");
      }
      if (worldRes && worldRes.ok) {
        const topology = await worldRes.json();
        const countries = topojson.feature(topology, topology.objects.countries).features;
        globe
          .polygonsData(countries)
          .polygonCapColor(() => "rgba(18, 28, 46, 0.28)")
          .polygonSideColor(() => "rgba(0, 0, 0, 0)")
          .polygonStrokeColor(() => "rgba(148, 163, 184, 0.36)")
          .polygonAltitude(0.0055);
      }
    } catch (err) {
      console.warn("Continent outlines unavailable:", err);
    }

    // Configure OrbitControls for silky auto-rotation that pauses on user drag/hover
    const controls = globe.controls();
    controls.autoRotate = state.autoRotate;
    controls.autoRotateSpeed = 0.55;
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 155;
    controls.maxDistance = 480;

    // Initial camera centered over the Ring of Fire / Indian Ocean so heatmap pops
    globe.pointOfView({ lat: 8, lng: 112, altitude: 2.05 }, 0);

    // Pause rotation during drag or hover
    els.globeViz.addEventListener("pointerdown", () => {
      state.userInteracting = true;
      controls.autoRotate = false;
    });
    window.addEventListener("pointerup", () => {
      if (state.userInteracting) {
        state.userInteracting = false;
        controls.autoRotate = state.autoRotate;
      }
    });
    els.globeViz.addEventListener("mouseenter", () => {
      controls.autoRotate = false;
    });
    els.globeViz.addEventListener("mouseleave", () => {
      if (!state.userInteracting) controls.autoRotate = state.autoRotate;
    });

    // Responsive resizing
    const handleResize = () => {
      const w = els.globeStage.clientWidth;
      const h = els.globeStage.clientHeight;
      if (w > 0 && h > 0) globe.width(w).height(h);
    };
    window.addEventListener("resize", handleResize);

    // Start floating callout projection loop
    startCalloutLoop();
  }

  // --- Floating Callout Cards with Thin White Leader Lines ---
  function shortenPlace(place) {
    if (!place) return "Unknown region";
    // Trim overly verbose distance prefix when helpful
    return place.length > 34 ? place.slice(0, 32).trim() + "…" : place;
  }

  function rebuildCalloutElements(quakes) {
    els.calloutLayer.innerHTML = "";
    currentCallouts = quakes.map((q, idx) => {
      const card = document.createElement("div");
      card.className = "callout-card";
      card.style.opacity = "0";
      card.innerHTML = `
        <div class="callout-card-top">
          <span class="callout-mag">M${q.mag.toFixed(1)}</span> · ${q.year}
        </div>
        <div class="callout-card-place">${escapeHtml(shortenPlace(q.place))}</div>
      `;
      els.calloutLayer.appendChild(card);
      return { quake: q, card, idx };
    });
  }

  function startCalloutLoop() {
    const vec = new THREE.Vector3();
    const camDir = new THREE.Vector3();
    const pointDir = new THREE.Vector3();

    function tick() {
      calloutRaf = requestAnimationFrame(tick);
      if (!globe || !currentCallouts.length) {
        els.calloutSvg.innerHTML = "";
        return;
      }

      const camera = globe.camera();
      const width = els.globeStage.clientWidth;
      const height = els.globeStage.clientHeight;
      if (!width || !height) return;

      camDir.copy(camera.position).normalize();
      let svgContent = "";

      for (const item of currentCallouts) {
        const q = item.quake;
        const alt = 0.025 + Math.pow(Math.max(0, q.mag - 5.3), 1.9) * 0.032;
        const coords = globe.getCoords(q.lat, q.lng, alt);
        vec.set(coords.x, coords.y, coords.z);
        pointDir.copy(vec).normalize();

        // Check front hemisphere visibility
        const facing = pointDir.dot(camDir);
        if (facing < 0.08) {
          item.card.style.opacity = "0";
          continue;
        }

        // Project 3D tip to 2D viewport coords
        vec.project(camera);
        const sx = (vec.x * 0.5 + 0.5) * width;
        const sy = (-vec.y * 0.5 + 0.5) * height;

        // Place callout radially outward from screen center so it doesn't crowd the globe center
        const cx = width * 0.5;
        const cy = height * 0.5;
        const onRight = sx >= cx;
        const dx = (onRight ? 1 : -1) * (54 + item.idx * 18);
        const dy = (sy >= cy ? 28 : -34) + (item.idx === 1 ? 42 : 0);

        const lx = Math.max(185, Math.min(width - 210, sx + dx));
        const ly = Math.max(88, Math.min(height - 90, sy + dy));
        const elbowX = onRight ? lx - 14 : lx + 14;

        item.card.classList.toggle("align-left", !onRight);
        item.card.style.left = `${lx}px`;
        item.card.style.top = `${ly}px`;
        item.card.style.opacity = String(Math.min(1, (facing - 0.08) * 3.5));

        svgContent += `
          <polyline points="${sx.toFixed(1)},${sy.toFixed(1)} ${elbowX.toFixed(1)},${ly.toFixed(1)} ${lx.toFixed(1)},${ly.toFixed(1)}"
            fill="none" stroke="rgba(255,255,255,0.72)" stroke-width="1" />
          <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="2.8" fill="#ffffff" />
        `;
      }

      els.calloutSvg.innerHTML = svgContent;
    }

    tick();
  }

  // --- Annual Activity SVG Bar Chart ---
  function renderActivityChart() {
    const counts = state.metrics?.yearly_counts || {};
    const years = [];
    let maxVal = 1;
    for (let y = START_YEAR; y <= END_YEAR; y++) {
      const c = counts[String(y)] ?? (state.earthquakesByYear[String(y)]?.length || 0);
      years.push({ year: y, count: c });
      if (c > maxVal) maxVal = c;
    }

    const svgW = 320;
    const svgH = 96;
    const padB = 4;
    const usableH = svgH - padB - 6;
    const step = svgW / years.length;
    const barW = Math.max(3, step - 2.1);

    let markup = `
      <defs>
        <linearGradient id="eqBarGrad" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#f97316" stop-opacity="0.85" />
          <stop offset="100%" stop-color="#ef4444" stop-opacity="1" />
        </linearGradient>
        <linearGradient id="eqBarActive" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#fbbf24" />
          <stop offset="100%" stop-color="#ffffff" />
        </linearGradient>
      </defs>
    `;

    years.forEach((d, idx) => {
      const h = Math.max(3, (d.count / maxVal) * usableH);
      const x = idx * step + 1;
      const y = svgH - padB - h;
      const isCurrent = d.year === state.activeYear;
      const isPast = d.year <= state.activeYear;
      const fill = isCurrent ? "url(#eqBarActive)" : isPast ? "url(#eqBarGrad)" : "#1f2937";
      const opacity = isCurrent ? 1 : isPast ? 0.9 : 0.45;
      markup += `<rect class="chart-bar" data-year="${d.year}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${fill}" opacity="${opacity}"><title>${d.year}: ${d.count} M5.5+ events</title></rect>`;
    });

    els.activityChart.innerHTML = markup;
    els.activityChart.querySelectorAll(".chart-bar").forEach((bar) => {
      bar.addEventListener("click", () => {
        setYear(Number(bar.dataset.year));
      });
    });
  }

  // --- Update Active Year View ---
  function setYear(year) {
    const clamped = Math.max(START_YEAR, Math.min(END_YEAR, year));
    state.activeYear = clamped;

    const events = state.earthquakesByYear[String(clamped)] || [];
    const cumCount = state.cumulativeByYear[clamped] || 0;

    els.activeYear.textContent = String(clamped);
    els.yearQuakeCount.textContent = events.length.toLocaleString();
    els.yearScrubber.value = String(clamped);
    els.statQuakes.textContent = `${cumCount.toLocaleString()} (thru ${clamped})`;
    els.chartActiveInfo.textContent = `${clamped} · ${events.length} events`;

    if (globe) {
      globe.pointsData(events);
      // Show pulsing ripple rings on notable M6.3+ quakes so animation feels crisp and legible
      const rings = [...events]
        .sort((a, b) => b.mag - a.mag)
        .filter((q) => q.mag >= 6.3)
        .slice(0, 14);
      globe.ringsData(rings);

      // Build floating callout(s) for largest earthquake(s) in active year
      const sorted = [...events].sort((a, b) => b.mag - a.mag);
      const topList = sorted.length > 0 ? [sorted[0]] : [];
      if (sorted.length > 1 && sorted[1].mag >= 8.0) {
        topList.push(sorted[1]);
      }
      rebuildCalloutElements(topList);
      updateOrbitProgress(clamped);
    }

    renderActivityChart();
  }

  // --- Playback & Animated Code Highlight ---
  function startPlayback() {
    stopPlayback();
    state.isPlaying = true;
    els.playIcon.textContent = "❚❚";
    els.playLabel.textContent = "Pause";
    els.playPauseBtn.classList.remove("paused");
    els.runningTag.textContent = "(running)";

    const stepMs = SPEED_STEPS[state.speedIdx].ms;
    playTimer = setInterval(() => {
      const next = state.activeYear >= END_YEAR ? START_YEAR : state.activeYear + 1;
      setYear(next);
    }, stepMs);
  }

  function stopPlayback() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    state.isPlaying = false;
    els.playIcon.textContent = "▶";
    els.playLabel.textContent = "Play";
    els.playPauseBtn.classList.add("paused");
    els.runningTag.textContent = "(paused)";
  }

  function startCodeLineHighlight() {
    const lines = els.forecastCode.querySelectorAll(".code-line");
    if (!lines.length) return;
    lines[0].classList.add("active");
    codeTimer = setInterval(() => {
      lines.forEach((l) => l.classList.remove("active"));
      state.codeLineIdx = (state.codeLineIdx + 1) % lines.length;
      lines[state.codeLineIdx].classList.add("active");
    }, 950);
  }

  // --- Wire UI Events ---
  function bindEvents() {
    els.playPauseBtn.addEventListener("click", () => {
      if (state.isPlaying) stopPlayback();
      else startPlayback();
    });

    els.prevYearBtn.addEventListener("click", () => {
      setYear(state.activeYear > START_YEAR ? state.activeYear - 1 : END_YEAR);
    });

    els.nextYearBtn.addEventListener("click", () => {
      setYear(state.activeYear < END_YEAR ? state.activeYear + 1 : START_YEAR);
    });

    els.speedBtn.addEventListener("click", () => {
      state.speedIdx = (state.speedIdx + 1) % SPEED_STEPS.length;
      els.speedBtn.textContent = SPEED_STEPS[state.speedIdx].label;
      if (state.isPlaying) startPlayback();
    });

    els.yearScrubber.addEventListener("input", (e) => {
      setYear(Number(e.target.value));
    });

    document.querySelectorAll(".jump-link").forEach((btn) => {
      btn.addEventListener("click", () => {
        setYear(Number(btn.dataset.year));
      });
    });

    els.toggleHeatmapBtn.addEventListener("click", () => {
      state.showHeatmap = !state.showHeatmap;
      els.toggleHeatmapBtn.classList.toggle("active", state.showHeatmap);
      if (heatmapMesh) heatmapMesh.visible = state.showHeatmap;
    });

    els.toggleRotateBtn.addEventListener("click", () => {
      state.autoRotate = !state.autoRotate;
      els.toggleRotateBtn.classList.toggle("active", state.autoRotate);
      if (globe) globe.controls().autoRotate = state.autoRotate && !state.userInteracting;
    });

    els.resetViewBtn.addEventListener("click", () => {
      if (globe) globe.pointOfView({ lat: 8, lng: 112, altitude: 2.05 }, 900);
    });

    // Keyboard shortcuts: Space for play/pause, Left/Right arrows for year
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (state.isPlaying) stopPlayback();
        else startPlayback();
      } else if (e.code === "ArrowRight") {
        setYear(state.activeYear < END_YEAR ? state.activeYear + 1 : START_YEAR);
      } else if (e.code === "ArrowLeft") {
        setYear(state.activeYear > START_YEAR ? state.activeYear - 1 : END_YEAR);
      }
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // --- Bootstrap ---
  async function init() {
    try {
      await loadData();
      renderMetricsUI();
      bindEvents();
      setYear(2004); // Iconic opening frame: M9.1 Sumatra-Andaman Islands
      startCodeLineHighlight();
      await initGlobe();
      setYear(2004); // Push 2004 points, rings, callout, and orbit arc onto globe
      startPlayback();
      els.loadingOverlay.classList.add("hidden");
    } catch (err) {
      console.error("Dashboard initialization failed:", err);
      const textEl = els.loadingOverlay.querySelector(".loading-text");
      if (textEl) {
        textEl.textContent = `Error: ${err.message} (make sure you ran train_model.py and opened via HTTP server).`;
        textEl.style.color = "#f87171";
      }
    }
  }

  init();
})();
