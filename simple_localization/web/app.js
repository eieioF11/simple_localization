(() => {
  "use strict";

  const CURRENT_VIEWER_ID = "simple_localization";
  const DEFAULT_VIEWERS = [
    { id: "simple_slam",         label: "simple_slam",         description: "SLAM / Mapping",             defaultPort: 8080 },
    { id: "mpc_navigation",      label: "mpc_navigation",      description: "Navigation / MPC",           defaultPort: 8081 },
    { id: "simple_localization", label: "simple_localization", description: "Localization / Initial Pose", defaultPort: 8082 },
  ];

  // =========================================================================
  // Application State
  // =========================================================================
  const state = {
    ws: null,
    connected: false,
    activeView: "3d",
    posePickMode: false,
    dragPoseStart: null,
    dragPoseCur: null,
    seed: { x: 0, y: 0, z: 0, yaw: 0, has: false },
    robot: { x: 0, y: 0, z: 0, yaw: 0, hasTf: false, localized: false },
    mapPts: new Float32Array(0),
    scanPts: new Float32Array(0),
    particles: new Float32Array(0), // [x,y,z,yaw,w_norm,inlier] * N
    gridMap: null, // {w,h,res,ox,oy,oz,data:Int8Array}
    show: { map: true, scan: true, particles: true, seed: true },
    maps: [],
    selectedMap: "",
    configs: [],
    activeConfigFile: "",
    configParams: [],
    configRaw: "",
    rosbags: [],
    selectedBags: new Set(),
    logs: [],
    system: {
      launchFiles: [],
      loc: { running: false, launch_file: "", uptime_sec: 0 },
      rosbag: { recording: false, output_path: "", duration_sec: 0, default_dir: "~/rosbag" },
      defaultLaunchFile: "",
      pendingLaunchFile: "",
      activeMode: "none",
      conflict: { active: false, peer_id: "simple_slam", peer_label: "simple_slam", launch_file: "", managed_by_peer: false, nodes: [] },
      topics: [],
      selectedTopics: new Set(),
      metrics: null,
      viewers: { rosPeers: new Map(), probeState: new Map(), probeSeq: 0 },
      diag: { items: [], staleTimeoutSec: 5.0, filterLevel: "ALL", search: "" },
    },
  };

  // =========================================================================
  // Utilities & Toasts
  // =========================================================================
  const $ = (id) => document.getElementById(id);

  function showToast(msg, ok = true) {
    const box = $("toast-container");
    if (!box) return;
    const el = document.createElement("div");
    el.className = "toast " + (ok ? "ok" : "err");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  function formatBytes(b) {
    if (!b) return "0 B";
    if (b >= 1024 * 1024 * 1024) return (b / (1024 ** 3)).toFixed(2) + " GB";
    if (b >= 1024 * 1024) return (b / (1024 ** 2)).toFixed(1) + " MB";
    if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
    return b + " B";
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${r < 10 ? "0" : ""}${r}`;
  }

  function buildViewerUrl(port) {
    const proto = location.protocol === "https:" ? "https:" : "http:";
    const rawHost = location.hostname || "localhost";
    const host = rawHost.includes(":") && !rawHost.startsWith("[") ? `[${rawHost}]` : rawHost;
    return `${proto}//${host}:${port}/`;
  }

  function getNavigationViewerUrl() {
    const ros = state.system.viewers.rosPeers.get("mpc_navigation");
    const port = (ros && ros.port) ? ros.port : 8081;
    return buildViewerUrl(port);
  }

  function navigateToNavigation() {
    window.location.href = getNavigationViewerUrl();
  }

  // =========================================================================
  // WebSocket Connection
  // =========================================================================
  function sendAction(id, payload = {}) {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      showToast("WebSocket not connected", false);
      return;
    }
    state.ws.send(JSON.stringify({ type: "action", id, ...payload }));
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      state.connected = true;
      $("conn-dot").classList.add("connected");
      $("conn-label").textContent = "Connected";
      sendAction("map_list", { dir: $("map-dir-input").value || "~/map" });
      sendAction("config_list", {});
    };

    ws.onclose = () => {
      state.connected = false;
      $("conn-dot").classList.remove("connected");
      $("conn-label").textContent = "Reconnecting...";
      setTimeout(connectWs, 1500);
    };

    ws.onerror = () => ws.close();

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        handleBinaryFrame(ev.data);
      } else {
        try {
          handleJsonMessage(JSON.parse(ev.data));
        } catch (e) {
          console.warn("Bad JSON:", e);
        }
      }
    };
  }

  function handleBinaryFrame(buf) {
    if (buf.byteLength < 8) return;
    const dv = new DataView(buf);
    const type = dv.getUint8(0);
    if (type === 0x01) {
      const cnt = dv.getUint32(4, true);
      state.mapPts = new Float32Array(buf, 8, cnt * 3);
      $("hud-map-pts").textContent = String(cnt);
      scene3d.uploadMap(state.mapPts);
      updateGuideOverlay();
    } else if (type === 0x02) {
      const cnt = dv.getUint32(4, true);
      state.scanPts = new Float32Array(buf, 8, cnt * 3);
      $("hud-scan-pts").textContent = String(cnt);
      scene3d.uploadScan(state.scanPts);
    } else if (type === 0x03 && buf.byteLength >= 28) {
      const w = dv.getUint32(4, true);
      const h = dv.getUint32(8, true);
      const res = dv.getFloat32(12, true);
      const ox = dv.getFloat32(16, true);
      const oy = dv.getFloat32(20, true);
      const oz = dv.getFloat32(24, true);
      const data = new Int8Array(buf, 28, w * h);
      state.gridMap = { w, h, res, ox, oy, oz, data };
      draw2D();
    } else if (type === 0x04) {
      const cnt = dv.getUint32(4, true);
      state.particles = new Float32Array(buf, 8, cnt * 6);
      $("hud-pf-pts").textContent = String(cnt);
      scene3d.uploadParticles(state.particles);
      draw2D();
    }
  }

  function handleJsonMessage(msg) {
    switch (msg.type) {
      case "pose":
        state.robot.hasTf = Boolean(msg.has_tf);
        state.robot.localized = Boolean(msg.localized);
        if (msg.robot) {
          state.robot.x = msg.robot.x;
          state.robot.y = msg.robot.y;
          state.robot.z = msg.robot.z;
          state.robot.yaw = msg.robot.yaw;
        }
        if (msg.seed && !state.dragPoseStart) {
          state.seed.x = msg.seed.x;
          state.seed.y = msg.seed.y;
          state.seed.z = msg.seed.z;
          state.seed.yaw = msg.seed.yaw;
          state.seed.has = true;
        }
        if (msg.selected_map) state.selectedMap = msg.selected_map;
        updatePoseHud();
        draw2D();
        break;
      case "localization_status":
        updateLocalizationStatus(msg.data || {});
        break;
      case "alignment_result":
        handleAlignmentResult(msg.data || {});
        break;
      case "system_state":
        handleSystemState(msg);
        break;
      case "launch_conflict":
        if (msg.conflict) state.system.conflict = msg.conflict;
        openConflictModal(msg.target_launch || $("loc-launch-select").value || "", state.system.conflict);
        updateConflictUi();
        break;
      case "diagnostics":
        handleDiagnostics(msg);
        break;
      case "map_list":
        state.maps = Array.isArray(msg.maps) ? msg.maps : [];
        if (msg.dir) $("map-dir-input").value = msg.dir;
        renderMaps();
        break;
      case "rosbag_list":
        state.rosbags = Array.isArray(msg.bags) ? msg.bags : [];
        renderRosbags();
        break;
      case "config_list":
        state.configs = Array.isArray(msg.files) ? msg.files : [];
        renderConfigDropdown();
        break;
      case "config_data":
        state.activeConfigFile = msg.file || "";
        state.configParams = Array.isArray(msg.params) ? msg.params : [];
        state.configRaw = msg.raw || "";
        renderConfigEditor();
        break;
      case "log":
        appendLog(msg);
        break;
      case "log_history":
        if (Array.isArray(msg.entries)) {
          state.logs = [];
          $("log-box").innerHTML = "";
          msg.entries.forEach(appendLog);
        }
        break;
      case "action_result":
        if (msg.id === "run_align") {
          setAlignBusy(false);
        }
        if (msg.id === "loc_start" || msg.id === "stop_peer_launch") {
          if ($("btn-conflict-stop-only")) $("btn-conflict-stop-only").disabled = false;
          if ($("btn-conflict-stop-start")) $("btn-conflict-stop-start").disabled = false;
          if ($("btn-loc-stop-peer")) $("btn-loc-stop-peer").disabled = false;
          if ($("btn-lock-stop-peer")) $("btn-lock-stop-peer").disabled = false;
          if (msg.success) closeConflictModal();
        }
        if (msg.message) showToast(msg.message, Boolean(msg.success));
        break;
      case "viewer_reset":
        state.mapPts = new Float32Array(0);
        state.scanPts = new Float32Array(0);
        state.particles = new Float32Array(0);
        state.gridMap = null;
        scene3d.uploadMap(state.mapPts);
        updateGuideOverlay();
        scene3d.uploadScan(state.scanPts);
        scene3d.uploadParticles(state.particles);
        draw2D();
        break;
    }
  }

  // =========================================================================
  // Alignment Banners & Localization Status
  // =========================================================================
  function setAlignBusy(busy) {
    $("btn-run-align").disabled = busy;
    $("btn-align-pf-top").disabled = busy;
    $("btn-run-align").textContent = busy ? "位置合わせ計算中..." : "⚙ PF で位置合わせ";
    $("btn-align-pf-top").textContent = busy ? "計算中..." : "⚙ PF 位置合わせ";
  }

  function handleAlignmentResult(d) {
    setAlignBusy(false);
    const warnBan = $("align-warning-banner");
    const okBan = $("align-success-banner");

    if (d.converged) {
      warnBan.classList.add("hidden");
      const inl = ((d.inlier_ratio || 0) * 100).toFixed(1);
      const rmse = Number(d.rmse || 0).toFixed(3);
      const ms = Number(d.elapsed_ms || 0).toFixed(0);
      $("align-success-msg").textContent =
        `Inlier: ${inl}% | RMSE: ${rmse} m | Particles: ${d.particle_count || 0} (${ms} ms)`;
      okBan.classList.remove("hidden");
      if (d.pose) {
        syncPoseInputs(d.pose.x, d.pose.y, d.pose.z, d.pose.yaw);
      }
      showToast("初期位置合わせが完了しました！Navigation に戻れます。", true);
    } else {
      okBan.classList.add("hidden");
      $("align-warning-msg").textContent =
        d.message || "一致度が基準に達しませんでした。大体の初期位置や探索範囲を調整して再実行してください。";
      warnBan.classList.remove("hidden");
      showToast("警告: 初期位置合わせに失敗しました", false);
    }
  }

  function updateLocalizationStatus(d) {
    const stEl = $("loc-stat-state");
    const badge = $("hud-loc-badge");
    if (!d.map_loaded) {
      stEl.textContent = "マップ未読込";
      badge.textContent = "NO MAP";
      badge.className = "badge-wait";
    } else if (!d.initialized) {
      stEl.textContent = "初期位置待ち";
      badge.textContent = "NEED INIT POSE";
      badge.className = "badge-wait";
    } else if (d.degenerate || (d.attempted && !d.accepted)) {
      stEl.textContent = d.reject_reason || "照合スキップ (LIO追従中)";
      badge.textContent = "ODOM FALLBACK";
      badge.className = "badge-wait";
    } else {
      stEl.textContent = "追従中 (OK)";
      badge.textContent = "LOCALIZED";
      badge.className = "badge-ok";
    }
    $("loc-stat-inlier").textContent = d.attempted ? `${(d.inlier_ratio * 100).toFixed(1)} % (${d.num_inliers}/${d.total_eval_points})` : "-- %";
    $("loc-stat-rmse").textContent = d.attempted ? `${Number(d.rmse).toFixed(3)} m` : "-- m";
    $("loc-stat-ms").textContent = d.attempted ? `${Number(d.solve_ms).toFixed(1)} ms` : "-- ms";
    if (d.pose) {
      const deg = (d.pose.yaw * 180 / Math.PI).toFixed(1);
      $("loc-stat-pose").textContent = `(${d.pose.x.toFixed(2)}, ${d.pose.y.toFixed(2)}, ${d.pose.z.toFixed(2)}) ${deg}°`;
    }
  }

  function updatePoseHud() {
    if (state.robot.hasTf && state.robot.localized) {
      const deg = (state.robot.yaw * 180 / Math.PI).toFixed(1);
      $("loc-stat-pose").textContent = `(${state.robot.x.toFixed(2)}, ${state.robot.y.toFixed(2)}, ${state.robot.z.toFixed(2)}) ${deg}°`;
    }
  }

  function syncPoseInputs(x, y, z, yawRad) {
    $("pose-x").value = Number(x).toFixed(2);
    $("pose-y").value = Number(y).toFixed(2);
    $("pose-z").value = Number(z).toFixed(2);
    $("pose-yaw").value = (Number(yawRad) * 180 / Math.PI).toFixed(1);
    state.seed = { x: Number(x), y: Number(y), z: Number(z), yaw: Number(yawRad), has: true };
  }

  function readPoseFromInputs() {
    return {
      x: parseFloat($("pose-x").value) || 0,
      y: parseFloat($("pose-y").value) || 0,
      z: parseFloat($("pose-z").value) || 0,
      yaw: (parseFloat($("pose-yaw").value) || 0) * Math.PI / 180,
    };
  }

  function sendSeedPose(p) {
    syncPoseInputs(p.x, p.y, p.z, p.yaw);
    sendAction("set_initial_pose", p);
  }

  function triggerAlign() {
    const p = readPoseFromInputs();
    // Ensure latest numeric seed pose is published first
    sendSeedPose(p);
    setAlignBusy(true);
    $("align-warning-banner").classList.add("hidden");
    $("align-success-banner").classList.add("hidden");
    setTimeout(() => {
      sendAction("run_align", {
        method: $("est-method-select").value || "particle_filter",
        search_xy: parseFloat($("pf-search-xy").value) || 2.5,
        search_z: parseFloat($("pf-search-z").value) || 0.4,
        search_yaw_deg: parseFloat($("pf-search-yaw").value) || 45,
        num_particles: parseInt($("pf-num-particles").value, 10) || 300,
      });
    }, 80);
  }

  // =========================================================================
  // 3D WebGL Scene (Zero External Dependencies)
  // =========================================================================
  class LocalizationScene3D {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
      this.cam = { tx: 0, ty: 0, tz: 0, dist: 18, yaw: -Math.PI / 2, pitch: 0.95 };
      this.mapCount = 0;
      this.scanCount = 0;
      this.particleVertCount = 0;
      if (!this.gl) return;
      this.initShaders();
      this.mapBuf = this.gl.createBuffer();
      this.scanBuf = this.gl.createBuffer();
      this.particleBuf = this.gl.createBuffer();
      this.lineBuf = this.gl.createBuffer();
      this.buildGridBuffer();
      this.resize();
      window.addEventListener("resize", () => this.resize());
      this.loop();
    }

    initShaders() {
      const gl = this.gl;
      const compile = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      };
      const link = (vs, fs) => {
        const p = gl.createProgram();
        gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
        gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
        gl.linkProgram(p);
        return p;
      };

      // Point cloud shader (Z-height coloring or uniform override)
      this.ptProg = link(
        `attribute vec3 aPos;
         uniform mat4 uMvp;
         uniform float uPtSize;
         uniform float uMode;
         varying vec4 vCol;
         vec3 turboZ(float z) {
           float t = clamp((z + 1.0) / 4.0, 0.0, 1.0);
           return vec3(0.25 + 0.65 * t, 0.45 + 0.35 * sin(t * 3.14159), 0.90 - 0.65 * t);
         }
         void main() {
           gl_Position = uMvp * vec4(aPos, 1.0);
           gl_PointSize = uPtSize;
           vCol = (uMode < 0.5) ? vec4(turboZ(aPos.z), 0.85) : vec4(0.10, 0.95, 1.0, 0.98);
         }`,
        `precision mediump float; varying vec4 vCol; void main() { gl_FragColor = vCol; }`
      );

      // Colored line shader (grid, axes, seed arrow, search circle, particles)
      this.lineProg = link(
        `attribute vec3 aPos;
         attribute vec4 aCol;
         uniform mat4 uMvp;
         varying vec4 vCol;
         void main() { gl_Position = uMvp * vec4(aPos, 1.0); vCol = aCol; }`,
        `precision mediump float; varying vec4 vCol; void main() { gl_FragColor = vCol; }`
      );
    }

    buildGridBuffer() {
      const gl = this.gl;
      const verts = [];
      const pushLine = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
        verts.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
      };
      for (let i = -30; i <= 30; i += 2) {
        const c = (i === 0) ? 0.32 : 0.16;
        pushLine(i, -30, 0, i, 30, 0, c, c + 0.04, c + 0.1, 0.8);
        pushLine(-30, i, 0, 30, i, 0, c, c + 0.04, c + 0.1, 0.8);
      }
      this.gridCount = verts.length / 7;
      this.gridBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    }

    uploadMap(xyz) {
      if (!this.gl) return;
      this.mapCount = xyz.length / 3;
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.mapBuf);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, xyz, this.gl.STATIC_DRAW);
    }

    uploadScan(xyz) {
      if (!this.gl) return;
      this.scanCount = xyz.length / 3;
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.scanBuf);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, xyz, this.gl.DYNAMIC_DRAW);
    }

    uploadParticles(arr) {
      if (!this.gl) return;
      const n = arr.length / 6;
      const verts = new Float32Array(n * 2 * 7);
      let o = 0;
      for (let i = 0; i < n; i++) {
        const x = arr[i * 6], y = arr[i * 6 + 1], z = arr[i * 6 + 2] + 0.06;
        const yaw = arr[i * 6 + 3], w = Math.max(0, Math.min(1, arr[i * 6 + 4]));
        const len = 0.25 + 0.45 * w;
        const ex = x + Math.cos(yaw) * len;
        const ey = y + Math.sin(yaw) * len;
        // Color ramp: red (low weight) -> yellow -> bright green (high weight)
        const r = w < 0.5 ? 1.0 : 1.0 - (w - 0.5) * 1.8;
        const g = w < 0.5 ? 0.25 + w * 1.5 : 1.0;
        const b = w > 0.75 ? (w - 0.75) * 2.0 : 0.1;
        const a = 0.35 + 0.65 * w;
        verts[o++] = x;  verts[o++] = y;  verts[o++] = z; verts[o++] = r; verts[o++] = g; verts[o++] = b; verts[o++] = a;
        verts[o++] = ex; verts[o++] = ey; verts[o++] = z; verts[o++] = r; verts[o++] = g; verts[o++] = b; verts[o++] = a;
      }
      this.particleVertCount = n * 2;
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.particleBuf);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, verts, this.gl.DYNAMIC_DRAW);
    }

    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = this.canvas.getBoundingClientRect();
      this.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      this.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      if (this.gl) this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    getMatrices() {
      const aspect = this.canvas.width / Math.max(1, this.canvas.height);
      const f = 1.0 / Math.tan((45 * Math.PI / 180) / 2);
      const near = 0.1, far = 400.0;
      const proj = new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) / (near - far), -1,
        0, 0, (2 * far * near) / (near - far), 0,
      ]);

      const cp = Math.cos(this.cam.pitch), sp = Math.sin(this.cam.pitch);
      const cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
      const ex = this.cam.tx + this.cam.dist * cp * cy;
      const ey = this.cam.ty + this.cam.dist * cp * sy;
      const ez = this.cam.tz + this.cam.dist * sp;

      const fx = this.cam.tx - ex, fy = this.cam.ty - ey, fz = this.cam.tz - ez;
      const fl = Math.hypot(fx, fy, fz) || 1;
      const zx = -fx / fl, zy = -fy / fl, zz = -fz / fl;

      let ux = 0, uy = 0, uz = 1;
      if (Math.abs(zz) > 0.999) { ux = -cy; uy = -sy; uz = 0; }
      let sx = uy * zz - uz * zy, sy2 = uz * zx - ux * zz, sz = ux * zy - uy * zx;
      const sl = Math.hypot(sx, sy2, sz) || 1;
      sx /= sl; sy2 /= sl; sz /= sl;
      const vx = zy * sz - zz * sy2, vy = zz * sx - zx * sz, vz = zx * sy2 - zy * sx;

      const view = new Float32Array([
        sx, vx, zx, 0,
        sy2, vy, zy, 0,
        sz, vz, zz, 0,
        -(sx * ex + sy2 * ey + sz * ez),
        -(vx * ex + vy * ey + vz * ez),
        -(zx * ex + zy * ey + zz * ez),
        1,
      ]);
      const mvp = mulMat4(proj, view);
      return { proj, view, mvp, eye: [ex, ey, ez] };
    }

    screenToGroundPlane(clientX, clientY, planeZ = 0) {
      const rect = this.canvas.getBoundingClientRect();
      const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
      const { mvp } = this.getMatrices();
      const inv = invMat4(mvp);
      if (!inv) return null;
      const p0 = unproject(inv, nx, ny, -1);
      const p1 = unproject(inv, nx, ny, 1);
      const dz = p1[2] - p0[2];
      if (Math.abs(dz) < 1e-6) return null;
      const t = (planeZ - p0[2]) / dz;
      if (t < 0) return null;
      return { x: p0[0] + t * (p1[0] - p0[0]), y: p0[1] + t * (p1[1] - p0[1]), z: planeZ };
    }

    buildOverlayLines() {
      const v = [];
      const addLine = (x1, y1, z1, x2, y2, z2, r, g, b, a = 1) => {
        v.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
      };
      const addArrow = (x, y, z, yaw, len, r, g, b) => {
        const ex = x + Math.cos(yaw) * len;
        const ey = y + Math.sin(yaw) * len;
        addLine(x, y, z, ex, ey, z, r, g, b);
        const h = len * 0.28;
        addLine(ex, ey, z, ex - Math.cos(yaw - 0.5) * h, ey - Math.sin(yaw - 0.5) * h, z, r, g, b);
        addLine(ex, ey, z, ex - Math.cos(yaw + 0.5) * h, ey - Math.sin(yaw + 0.5) * h, z, r, g, b);
      };
      const addCircle = (cx, cy, cz, rad, r, g, b, a) => {
        const seg = 48;
        for (let i = 0; i < seg; i++) {
          const a0 = (i / seg) * Math.PI * 2;
          const a1 = ((i + 1) / seg) * Math.PI * 2;
          addLine(cx + Math.cos(a0) * rad, cy + Math.sin(a0) * rad, cz,
                  cx + Math.cos(a1) * rad, cy + Math.sin(a1) * rad, cz, r, g, b, a);
        }
      };

      // Origin axes
      addLine(0, 0, 0.01, 1.0, 0, 0.01, 1, 0.2, 0.2);
      addLine(0, 0, 0.01, 0, 1.0, 0.01, 0.2, 1, 0.2);
      addLine(0, 0, 0.01, 0, 0, 1.01, 0.2, 0.5, 1);

      // Seed pose + search radius circle
      if (state.show.seed && state.seed.has) {
        const s = state.seed;
        const rad = parseFloat($("pf-search-xy").value) || 2.5;
        addArrow(s.x, s.y, s.z + 0.12, s.yaw, 1.2, 1.0, 0.72, 0.1);
        addCircle(s.x, s.y, s.z + 0.08, rad, 1.0, 0.72, 0.1, 0.75);
      }

      // Drag preview arrow while placing approximate pose
      if (state.dragPoseStart && state.dragPoseCur) {
        const a = state.dragPoseStart, b = state.dragPoseCur;
        const yaw = Math.atan2(b.y - a.y, b.x - a.x);
        addArrow(a.x, a.y, a.z + 0.16, yaw, Math.max(0.8, Math.hypot(b.x - a.x, b.y - a.y)), 1.0, 0.9, 0.2);
      }

      // Localized robot pose
      if (state.robot.hasTf) {
        const r = state.robot;
        addArrow(r.x, r.y, r.z + 0.15, r.yaw, 1.1, 0.15, 0.95, 0.45);
        addCircle(r.x, r.y, r.z + 0.1, 0.35, 0.15, 0.95, 0.45, 0.9);
      }
      return new Float32Array(v);
    }

    drawLines(buf, count, mvp) {
      if (count === 0) return;
      const gl = this.gl;
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uMvp"), false, mvp);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      const aPos = gl.getAttribLocation(this.lineProg, "aPos");
      const aCol = gl.getAttribLocation(this.lineProg, "aCol");
      gl.enableVertexAttribArray(aPos);
      gl.enableVertexAttribArray(aCol);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(aCol, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.LINES, 0, count);
    }

    render() {
      const gl = this.gl;
      if (!gl || state.activeView !== "3d") return;
      gl.clearColor(0.043, 0.059, 0.086, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      const { mvp } = this.getMatrices();
      this.drawLines(this.gridBuf, this.gridCount, mvp);

      // Prior 3D map
      if (state.show.map && this.mapCount > 0) {
        gl.useProgram(this.ptProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.ptProg, "uMvp"), false, mvp);
        gl.uniform1f(gl.getUniformLocation(this.ptProg, "uPtSize"), 2.2);
        gl.uniform1f(gl.getUniformLocation(this.ptProg, "uMode"), 0.0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.mapBuf);
        const aPos = gl.getAttribLocation(this.ptProg, "aPos");
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, this.mapCount);
      }

      // Live LiDAR scan
      if (state.show.scan && this.scanCount > 0) {
        gl.useProgram(this.ptProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.ptProg, "uMvp"), false, mvp);
        gl.uniform1f(gl.getUniformLocation(this.ptProg, "uPtSize"), 3.4);
        gl.uniform1f(gl.getUniformLocation(this.ptProg, "uMode"), 1.0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.scanBuf);
        const aPos = gl.getAttribLocation(this.ptProg, "aPos");
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, this.scanCount);
      }

      // Debug particles
      if (state.show.particles && this.particleVertCount > 0) {
        this.drawLines(this.particleBuf, this.particleVertCount, mvp);
      }

      // Dynamic overlays (axes, seed, search circle, robot)
      const ov = this.buildOverlayLines();
      if (ov.length > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, ov, gl.DYNAMIC_DRAW);
        this.drawLines(this.lineBuf, ov.length / 7, mvp);
      }
    }

    loop() {
      this.render();
      requestAnimationFrame(() => this.loop());
    }
  }

  function mulMat4(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  function invMat4(m) {
    const inv = new Float32Array(16);
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    const det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (Math.abs(det) < 1e-9) return null;
    for (let i = 0; i < 16; i++) inv[i] /= det;
    return inv;
  }

  function unproject(inv, nx, ny, nz) {
    const x = inv[0]*nx + inv[4]*ny + inv[8]*nz + inv[12];
    const y = inv[1]*nx + inv[5]*ny + inv[9]*nz + inv[13];
    const z = inv[2]*nx + inv[6]*ny + inv[10]*nz + inv[14];
    const w = inv[3]*nx + inv[7]*ny + inv[11]*nz + inv[15];
    return [x / w, y / w, z / w];
  }

  const scene3d = new LocalizationScene3D($("canvas-3d"));

  // =========================================================================
  // 3D Camera & Approximate Pose Placement Controls
  // =========================================================================
  function setPosePickMode(on) {
    state.posePickMode = on;
    $("btn-set-pose-mode").classList.toggle("active", on);
    $("btn-set-pose-side").classList.toggle("active", on);
    $("pose-mode-hint").classList.toggle("hidden", !on);
    if (!on) {
      state.dragPoseStart = null;
      state.dragPoseCur = null;
    }
  }

  {
    const c = $("canvas-3d");
    let dragMode = null, lastX = 0, lastY = 0;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      lastX = e.clientX; lastY = e.clientY;
      if (state.posePickMode && e.button === 0) {
        const z = parseFloat($("pose-z").value) || 0;
        const hit = scene3d.screenToGroundPlane(e.clientX, e.clientY, z);
        if (hit) {
          state.dragPoseStart = hit;
          state.dragPoseCur = hit;
          dragMode = "pose";
        }
        return;
      }
      dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    });
    c.addEventListener("pointermove", (e) => {
      if (!dragMode) return;
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      if (dragMode === "pose") {
        const z = parseFloat($("pose-z").value) || 0;
        const hit = scene3d.screenToGroundPlane(e.clientX, e.clientY, z);
        if (hit) state.dragPoseCur = hit;
      } else if (dragMode === "orbit") {
        scene3d.cam.yaw -= dx * 0.007;
        scene3d.cam.pitch = Math.max(0.05, Math.min(1.55, scene3d.cam.pitch + dy * 0.007));
      } else if (dragMode === "pan") {
        const scale = scene3d.cam.dist * 0.0018;
        const cy = Math.cos(scene3d.cam.yaw), sy = Math.sin(scene3d.cam.yaw);
        scene3d.cam.tx += (-sy * dx - cy * dy) * scale;
        scene3d.cam.ty += (cy * dx - sy * dy) * scale;
      }
    });
    c.addEventListener("pointerup", () => {
      if (dragMode === "pose" && state.dragPoseStart && state.dragPoseCur) {
        const a = state.dragPoseStart, b = state.dragPoseCur;
        const yaw = (Math.hypot(b.x - a.x, b.y - a.y) > 0.08) ? Math.atan2(b.y - a.y, b.x - a.x) : (parseFloat($("pose-yaw").value) || 0) * Math.PI / 180;
        sendSeedPose({ x: a.x, y: a.y, z: a.z, yaw });
        setPosePickMode(false);
      }
      dragMode = null;
    });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      scene3d.cam.dist = Math.max(2.0, Math.min(150.0, scene3d.cam.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });
  }

  // =========================================================================
  // 2D Map Canvas
  // =========================================================================
  const cam2d = { cx: 0, cy: 0, scale: 35 };
  function draw2D() {
    if (state.activeView !== "2d") return;
    const c = $("canvas-2d");
    const rect = c.getBoundingClientRect();
    c.width = Math.max(1, Math.floor(rect.width));
    c.height = Math.max(1, Math.floor(rect.height));
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#0b0f16";
    ctx.fillRect(0, 0, c.width, c.height);

    const w2s = (wx, wy) => [c.width / 2 + (wx - cam2d.cx) * cam2d.scale, c.height / 2 - (wy - cam2d.cy) * cam2d.scale];

    // Grid map if present
    if (state.gridMap) {
      const gm = state.gridMap;
      const off = document.createElement("canvas");
      off.width = gm.w; off.height = gm.h;
      const octx = off.getContext("2d");
      const img = octx.createImageData(gm.w, gm.h);
      for (let y = 0; y < gm.h; y++) {
        for (let x = 0; x < gm.w; x++) {
          const v = gm.data[y * gm.w + x];
          const p = ((gm.h - 1 - y) * gm.w + x) * 4;
          if (v < 0) { img.data[p] = 28; img.data[p+1] = 36; img.data[p+2] = 48; img.data[p+3] = 255; }
          else if (v >= 65) { img.data[p] = 235; img.data[p+1] = 242; img.data[p+2] = 255; img.data[p+3] = 255; }
          else { img.data[p] = 15; img.data[p+1] = 22; img.data[p+2] = 32; img.data[p+3] = 255; }
        }
      }
      octx.putImageData(img, 0, 0);
      const [x0, y0] = w2s(gm.ox, gm.oy + gm.h * gm.res);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, x0, y0, gm.w * gm.res * cam2d.scale, gm.h * gm.res * cam2d.scale);
    } else if (state.mapPts.length > 0) {
      ctx.fillStyle = "rgba(120,175,255,0.6)";
      const stride = Math.max(1, Math.floor(state.mapPts.length / 3 / 25000));
      for (let i = 0; i < state.mapPts.length; i += stride * 3) {
        const [sx, sy] = w2s(state.mapPts[i], state.mapPts[i + 1]);
        ctx.fillRect(sx, sy, 2, 2);
      }
    }

    // Live scan
    if (state.show.scan && state.scanPts.length > 0) {
      ctx.fillStyle = "#22d3ee";
      for (let i = 0; i < state.scanPts.length; i += 3) {
        const [sx, sy] = w2s(state.scanPts[i], state.scanPts[i + 1]);
        ctx.fillRect(sx - 1, sy - 1, 2.5, 2.5);
      }
    }

    // Debug particles
    if (state.show.particles && state.particles.length > 0) {
      for (let i = 0; i < state.particles.length; i += 6) {
        const x = state.particles[i], y = state.particles[i + 1], yaw = state.particles[i + 3], w = state.particles[i + 4];
        const [sx, sy] = w2s(x, y);
        const [ex, ey] = w2s(x + Math.cos(yaw) * (0.3 + 0.4 * w), y + Math.sin(yaw) * (0.3 + 0.4 * w));
        ctx.strokeStyle = w > 0.6 ? "#4ade80" : (w > 0.25 ? "#facc15" : "rgba(248,113,113,0.55)");
        ctx.lineWidth = w > 0.6 ? 2 : 1;
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
      }
    }

    // Seed pose
    if (state.show.seed && state.seed.has) {
      const [sx, sy] = w2s(state.seed.x, state.seed.y);
      const [ex, ey] = w2s(state.seed.x + Math.cos(state.seed.yaw), state.seed.y + Math.sin(state.seed.yaw));
      const radPx = (parseFloat($("pf-search-xy").value) || 2.5) * cam2d.scale;
      ctx.strokeStyle = "rgba(245,158,11,0.75)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(sx, sy, radPx, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    }

    // Robot pose
    if (state.robot.hasTf) {
      const [sx, sy] = w2s(state.robot.x, state.robot.y);
      const [ex, ey] = w2s(state.robot.x + Math.cos(state.robot.yaw), state.robot.y + Math.sin(state.robot.yaw));
      ctx.fillStyle = "#22c55e";
      ctx.beginPath(); ctx.arc(sx, sy, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
    }
  }

  {
    const c2 = $("canvas-2d");
    let d2 = null, lx = 0, ly = 0;
    const s2w = (e) => {
      const r = c2.getBoundingClientRect();
      return { x: cam2d.cx + (e.clientX - r.left - r.width / 2) / cam2d.scale,
               y: cam2d.cy - (e.clientY - r.top - r.height / 2) / cam2d.scale,
               z: parseFloat($("pose-z").value) || 0 };
    };
    c2.addEventListener("pointerdown", (e) => {
      c2.setPointerCapture(e.pointerId);
      lx = e.clientX; ly = e.clientY;
      if (state.posePickMode) { d2 = "pose"; state.dragPoseStart = s2w(e); state.dragPoseCur = state.dragPoseStart; }
      else d2 = "pan";
    });
    c2.addEventListener("pointermove", (e) => {
      if (!d2) return;
      if (d2 === "pan") {
        cam2d.cx -= (e.clientX - lx) / cam2d.scale;
        cam2d.cy += (e.clientY - ly) / cam2d.scale;
        lx = e.clientX; ly = e.clientY;
      } else { state.dragPoseCur = s2w(e); }
      draw2D();
    });
    c2.addEventListener("pointerup", () => {
      if (d2 === "pose" && state.dragPoseStart && state.dragPoseCur) {
        const a = state.dragPoseStart, b = state.dragPoseCur;
        const yaw = (Math.hypot(b.x - a.x, b.y - a.y) > 0.08) ? Math.atan2(b.y - a.y, b.x - a.x) : 0;
        sendSeedPose({ x: a.x, y: a.y, z: a.z, yaw });
        setPosePickMode(false);
      }
      d2 = null;
      draw2D();
    });
    c2.addEventListener("wheel", (e) => {
      e.preventDefault();
      cam2d.scale = Math.max(4, Math.min(200, cam2d.scale * (1 - e.deltaY * 0.001)));
      draw2D();
    }, { passive: false });
  }

  // =========================================================================
  // Viewer Switcher (simple_slam <-> simple_localization <-> mpc_navigation)
  // =========================================================================
  function getViewerEntries() {
    const vw = state.system.viewers;
    const entries = [];
    const seen = new Set();
    const makeEntry = (id, label, desc, defPort) => {
      const ros = vw.rosPeers.get(id);
      const probe = vw.probeState.get(id);
      const current = id === CURRENT_VIEWER_ID;
      const port = current ? (Number(location.port) || defPort) : (ros ? ros.port : (probe && probe.port) || defPort);
      const status = current ? "current" : ((ros && ros.online) || (probe && probe.status === "online") ? "online" : (probe && probe.status) || "offline");
      const launchRunning = Boolean(ros && ros.launch_running);
      const launchFile = (ros && ros.launch_file) || "";
      return { id, label, desc, port, current, status, launchRunning, launchFile };
    };
    for (const d of DEFAULT_VIEWERS) {
      seen.add(d.id);
      entries.push(makeEntry(d.id, d.label, d.description, d.defaultPort));
    }
    for (const [id, ros] of vw.rosPeers.entries()) {
      if (seen.has(id)) continue;
      seen.add(id);
      entries.push(makeEntry(id, ros.label, ros.description, ros.port || 8080));
    }
    return entries;
  }

  async function probeViewerHealth(port) {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 900);
    try {
      const r = await fetch(`${buildViewerUrl(port)}api/health`, { cache: "no-store", signal: ctrl.signal });
      return { ok: r.ok };
    } catch { return { ok: false }; }
    finally { clearTimeout(t); }
  }

  function probePeerViewers() {
    const vw = state.system.viewers;
    const seq = ++vw.probeSeq;
    for (const e of getViewerEntries()) {
      if (e.current || e.status === "online") continue;
      probeViewerHealth(e.port).then((res) => {
        if (vw.probeSeq !== seq) return;
        vw.probeState.set(e.id, { status: res.ok ? "online" : "offline", port: e.port });
        renderViewerSwitcher();
      });
    }
    renderViewerSwitcher();
  }

  function renderViewerSwitcher() {
    const list = $("viewer-switcher-list");
    list.innerHTML = "";
    for (const e of getViewerEntries()) {
      const isSlamRun = (e.id === "simple_slam") && (e.launchRunning || state.system.activeMode === "slam");
      const isLocRun = (e.id === "simple_localization") && (e.launchRunning || state.system.activeMode === "localization");
      const a = document.createElement("a");
      a.className = "viewer-item" + (e.current ? " current" : "") + (isSlamRun ? " running-slam" : "") + (isLocRun ? " running-loc" : "");
      a.href = e.current ? "#" : buildViewerUrl(e.port);
      if (e.current) a.onclick = (ev) => { ev.preventDefault(); closeAllPopovers(); };
      const runPill = isSlamRun
        ? `<span class="viewer-pill running-slam">実行中</span>`
        : (isLocRun ? `<span class="viewer-pill running-loc">実行中</span>` : "");
      const subExtra = (isSlamRun || isLocRun) && e.launchFile ? ` • ${e.launchFile}` : "";
      a.innerHTML = `<div><div><strong>${e.label}</strong></div><div class="viewer-item-sub">${e.desc} (:${e.port})${subExtra}</div></div>
                     <div style="display:flex;align-items:center;">${runPill}<span class="viewer-pill ${e.current || e.status === "online" ? "online" : "offline"}">${e.current ? "Current" : e.status}</span></div>`;
      list.appendChild(a);
    }
  }

  function updateActiveModeBadge() {
    const badge = $("active-mode-badge");
    const lbl = $("active-mode-label");
    if (!badge || !lbl) return;
    const mode = state.system.activeMode || "none";
    badge.className = "active-mode-badge " + (mode === "slam" ? "slam" : (mode === "localization" ? "localization" : "idle"));
    lbl.textContent = mode === "slam" ? "SLAM 実行中" : (mode === "localization" ? "Localization 実行中" : "待機中");
  }

  // =========================================================================
  // Diagnostics (/diagnostics) - 3D Pill & Manage Sensor Panel
  // =========================================================================
  function diagLevelKey(lvl) { return lvl === 0 ? "OK" : (lvl === 1 ? "WARN" : (lvl === 2 ? "ERROR" : "STALE")); }
  function diagLevelClass(lvl) { return lvl === 0 ? "ok" : (lvl === 1 ? "warn" : (lvl === 2 ? "error" : "stale")); }
  function diagSeverity(lvl) { return lvl === 2 ? 0 : (lvl === 1 ? 1 : (lvl === 3 ? 2 : 3)); }

  function handleDiagnostics(msg) {
    state.system.diag.items = Array.isArray(msg.items) ? msg.items : [];
    renderDiagPill();
    renderDiagPanel();
  }

  function renderDiagPill() {
    const pill = $("sensor-status-pill");
    const txt = $("sensor-pill-text");
    const items = state.system.diag.items;
    if (!items.length) {
      pill.className = "sensor-pill waiting";
      txt.textContent = "Sensors: --";
      return;
    }
    const sorted = [...items].sort((a, b) => diagSeverity(a.level) - diagSeverity(b.level));
    const worst = sorted[0];
    const errs = items.filter((i) => i.level === 2);
    const warns = items.filter((i) => i.level === 1);
    const stales = items.filter((i) => i.level === 3);

    if (errs.length > 0) {
      pill.className = "sensor-pill error";
      txt.textContent = `${errs[0].name}: ERROR` + (errs.length > 1 ? ` (+${errs.length - 1})` : "");
    } else if (warns.length > 0) {
      pill.className = "sensor-pill warn";
      txt.textContent = `${warns[0].name}: WARN` + (warns.length > 1 ? ` (+${warns.length - 1})` : "");
    } else if (stales.length > 0) {
      pill.className = "sensor-pill stale";
      txt.textContent = `${stales[0].name}: STALE`;
    } else {
      pill.className = "sensor-pill ok";
      txt.textContent = `Sensors OK (${items.length})`;
    }
    pill.title = `${worst.name}: ${worst.message || diagLevelKey(worst.level)} (Click for details)`;
  }

  function renderDiagPanel() {
    const d = state.system.diag;
    const list = $("diag-list");
    const sum = $("diag-summary");
    if (!d.items.length) {
      sum.textContent = "Waiting for /diagnostics topic...";
      list.innerHTML = `<div class="item-meta">/diagnostics トピックからのメッセージを待機しています...</div>`;
      return;
    }
    const cnt = { OK: 0, WARN: 0, ERROR: 0, STALE: 0 };
    d.items.forEach((i) => cnt[diagLevelKey(i.level)]++);
    sum.textContent = `Total: ${d.items.length} | OK: ${cnt.OK} | WARN: ${cnt.WARN} | ERROR: ${cnt.ERROR} | STALE: ${cnt.STALE}`;

    const sorted = [...d.items].sort((a, b) => diagSeverity(a.level) - diagSeverity(b.level));
    list.innerHTML = "";
    for (const it of sorted) {
      const lk = diagLevelKey(it.level);
      if (d.filterLevel !== "ALL" && lk !== d.filterLevel) continue;
      const hay = `${it.name} ${it.hardware_id} ${it.message}`.toLowerCase();
      if (d.search && !hay.includes(d.search)) continue;
      const cls = diagLevelClass(it.level);
      const card = document.createElement("div");
      card.className = `diag-card ${cls}`;
      let kvHtml = "";
      if (Array.isArray(it.values) && it.values.length) {
        kvHtml = `<div class="diag-kv-grid">` + it.values.map((kv) =>
          `<div class="diag-kv-row"><span class="diag-kv-key">${kv.key}</span><span class="diag-kv-val">${kv.value}</span></div>`
        ).join("") + `</div>`;
      }
      card.innerHTML = `<div class="diag-card-head">
          <div><span class="diag-level-badge ${cls}">${lk}</span> <strong>${it.name}</strong> <span class="item-meta">${it.hardware_id || ""}</span></div>
          <span class="item-meta">${Number(it.age_sec || 0).toFixed(1)}s ago</span>
        </div>
        <div class="item-meta">${it.message || lk}</div>${kvHtml}`;
      list.appendChild(card);
    }
  }

  // =========================================================================
  // Saved Maps, YAML Config Editor, System State, Rosbags, Logs
  // =========================================================================
  function renderMaps() {
    const sel = $("quick-map-select");
    const gsel = $("guide-map-select");
    const list = $("saved-map-list");
    sel.innerHTML = "";
    if (gsel) gsel.innerHTML = "";
    list.innerHTML = "";
    if (!state.maps.length) {
      sel.innerHTML = `<option value="">(マップが見つかりません)</option>`;
      if (gsel) gsel.innerHTML = `<option value="">(保存済みマップが見つかりません)</option>`;
      list.innerHTML = `<div class="item-meta">指定ディレクトリに保存済みマップがありません。</div>`;
      return;
    }
    for (const m of state.maps) {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = `${m.name} (${formatBytes(m.size_bytes)})`;
      if (m.name === state.selectedMap) opt.selected = true;
      sel.appendChild(opt);
      if (gsel) {
        const gopt = document.createElement("option");
        gopt.value = m.name;
        gopt.textContent = `${m.name} (${formatBytes(m.size_bytes)})`;
        if (m.name === state.selectedMap) gopt.selected = true;
        gsel.appendChild(gopt);
      }

      const card = document.createElement("div");
      card.className = "item-card" + (m.name === state.selectedMap ? " selected" : "");
      card.innerHTML = `<div>
          <div><strong>${m.name}</strong> ${m.has_3d ? '<span class="tag t3d">3D PCD</span>' : ''} ${m.has_2d ? '<span class="tag t2d">2D PGM</span>' : ''}</div>
          <div class="item-meta">${m.modified || ""} | ${formatBytes(m.size_bytes)}</div>
        </div>
        <button class="solid-btn primary">このマップを読込</button>`;
      card.querySelector("button").onclick = () => {
        state.selectedMap = m.name;
        sel.value = m.name;
        sendAction("map_load", { dir: $("map-dir-input").value || "~/map", name: m.name });
        switchView("3d");
        renderMaps();
      };
      list.appendChild(card);
    }
  }

  function renderConfigDropdown() {
    const sel = $("cfg-file-select");
    const prev = sel.value || state.activeConfigFile;
    sel.innerHTML = "";
    for (const f of state.configs) {
      const opt = document.createElement("option");
      opt.value = f.rel_path;
      opt.textContent = f.rel_path;
      sel.appendChild(opt);
    }
    if (prev && state.configs.some((f) => f.rel_path === prev)) sel.value = prev;
    if (sel.value && sel.value !== state.activeConfigFile) {
      sendAction("config_read", { file: sel.value });
    }
  }

  function renderConfigEditor() {
    const tbl = $("cfg-params-table");
    const raw = $("cfg-raw-editor");
    raw.value = state.configRaw;
    tbl.innerHTML = "";
    for (const p of state.configParams) {
      const row = document.createElement("div");
      row.className = "param-row";
      row.innerHTML = `<div class="param-key">${p.display_key}</div>
                       <input type="text" data-param-key="${p.key}" value="${String(p.value).replace(/"/g, "&quot;")}" />
                       <div class="param-comment">${p.comment || ""}</div>`;
      tbl.appendChild(row);
    }
  }

  function openConflictModal(targetLaunch, conflict) {
    state.system.pendingLaunchFile = targetLaunch || "";
    const modal = $("modal-launch-conflict");
    if (!modal) return;
    const peerName = (conflict && conflict.peer_label) || "simple_slam";
    const infoParts = [];
    if (conflict && conflict.launch_file) infoParts.push(`Launch: ${conflict.launch_file}`);
    if (conflict && Array.isArray(conflict.nodes) && conflict.nodes.length) infoParts.push(`Nodes: ${conflict.nodes.join(", ")}`);
    $("conflict-warn-text").textContent = `現在 ${peerName} が起動中です。SLAM と Localization は同時に起動できません。`;
    $("conflict-detail-text").textContent = infoParts.length
      ? `${infoParts.join(" / ")} — 先に停止してから Localization を起動してください。`
      : `先に ${peerName} を停止してから Localization を起動してください。`;
    modal.classList.remove("hidden");
  }

  function closeConflictModal() {
    const modal = $("modal-launch-conflict");
    if (modal) modal.classList.add("hidden");
  }

  function updateConflictUi() {
    const c = state.system.conflict || { active: false };
    const ban = $("loc-conflict-banner");
    const txt = $("loc-conflict-text");
    if (ban && txt) {
      if (c.active) {
        const extra = c.launch_file ? ` (${c.launch_file})` : (c.nodes && c.nodes.length ? ` (${c.nodes.join(", ")})` : "");
        txt.textContent = `⚠ simple_slam が起動中です${extra}。同時起動不可`;
        ban.classList.remove("hidden");
      } else {
        ban.classList.add("hidden");
      }
    }

    // Center full-workspace lock overlay when simple_slam is running
    const lockOverlay = $("peer-lock-overlay");
    if (lockOverlay) {
      if (c.active) {
        const parts = [];
        if (c.launch_file) parts.push(`Launch: ${c.launch_file}`);
        if (Array.isArray(c.nodes) && c.nodes.length) parts.push(`Nodes: ${c.nodes.join(", ")}`);
        if ($("peer-lock-detail")) $("peer-lock-detail").textContent = parts.join(" / ");
        lockOverlay.classList.remove("hidden");
        if (state.posePickMode) setPosePickMode(false);
      } else {
        lockOverlay.classList.add("hidden");
      }
    }
    if ($("btn-set-pose-mode")) $("btn-set-pose-mode").disabled = Boolean(c.active);
    if ($("btn-align-pf-top")) $("btn-align-pf-top").disabled = Boolean(c.active);
    updateGuideOverlay();
  }

  function updateGuideOverlay() {
    const overlay = $("loc-guide-overlay");
    const cardNotStarted = $("loc-guide-not-started");
    const cardNoMap = $("loc-guide-no-map");
    if (!overlay || !cardNotStarted || !cardNoMap) return;

    const slamActive = Boolean(state.system.conflict && state.system.conflict.active);
    const inMapView = (state.activeView === "3d" || state.activeView === "2d");
    const loc = state.system.loc || {};
    const locActive = Boolean(loc.running || loc.nodes_active);
    const hasMap = (state.mapPts && state.mapPts.length > 0) || Boolean(loc.map_loaded);

    if (slamActive || !inMapView) {
      overlay.classList.add("hidden");
      cardNotStarted.classList.add("hidden");
      cardNoMap.classList.add("hidden");
      return;
    }

    if (!locActive) {
      overlay.classList.remove("hidden");
      cardNotStarted.classList.remove("hidden");
      cardNoMap.classList.add("hidden");
    } else if (!hasMap) {
      overlay.classList.remove("hidden");
      cardNotStarted.classList.add("hidden");
      cardNoMap.classList.remove("hidden");
    } else {
      overlay.classList.add("hidden");
      cardNotStarted.classList.add("hidden");
      cardNoMap.classList.add("hidden");
    }
  }

  function handleSystemState(msg) {
    state.system.launchFiles = msg.launch_files || [];
    state.system.defaultLaunchFile = msg.default_launch_file || "";
    state.system.loc = msg.loc || state.system.loc;
    state.system.conflict = msg.conflict || state.system.conflict;
    if (typeof msg.active_mode === "string") {
      state.system.activeMode = msg.active_mode;
    } else {
      state.system.activeMode = state.system.conflict.active ? "slam" : ((state.system.loc.running || state.system.loc.nodes_active) ? "localization" : "none");
    }
    updateActiveModeBadge();
    state.system.rosbag = msg.rosbag || state.system.rosbag;
    state.system.topics = msg.topics || [];
    state.system.metrics = msg.metrics || null;

    // Update launch dropdown (both popover & center guide)
    const lsel = $("loc-launch-select");
    const glsel = $("guide-launch-select");
    const prevL = lsel.value;
    lsel.innerHTML = "";
    if (glsel) glsel.innerHTML = "";
    for (const f of state.system.launchFiles) {
      const opt = document.createElement("option");
      opt.value = f.name;
      opt.textContent = f.name;
      lsel.appendChild(opt);
      if (glsel) {
        const gopt = document.createElement("option");
        gopt.value = f.name;
        gopt.textContent = f.name;
        glsel.appendChild(gopt);
      }
    }
    if (prevL && state.system.launchFiles.some((f) => f.name === prevL)) lsel.value = prevL;
    else if (state.system.defaultLaunchFile && state.system.launchFiles.some((f) => f.name === state.system.defaultLaunchFile)) {
      lsel.value = state.system.defaultLaunchFile;
    } else {
      const pref = state.system.launchFiles.find((f) => f.name.includes("no_viewer"));
      if (pref) lsel.value = pref.name;
    }
    if (glsel && lsel.value) glsel.value = lsel.value;

    // Launch status & conflict banner
    const loc = state.system.loc;
    $("dot-loc").className = "mini-dot" + (loc.running ? " running" : "");
    $("dot-loc-banner").className = "mini-dot" + (loc.running ? " running" : "");
    $("label-loc-btn").textContent = loc.running ? `Loc (${formatDuration(loc.uptime_sec)})` : "Loc Launch";
    $("loc-launch-status-text").textContent = loc.running ? `RUNNING: ${loc.launch_file}` : "IDLE";
    $("btn-loc-start").disabled = loc.running;
    $("btn-loc-stop").disabled = !loc.running;
    updateConflictUi();

    // Rosbag status
    const bag = state.system.rosbag;
    $("dot-rosbag").className = "mini-dot" + (bag.recording ? " recording" : "");
    $("dot-bag-banner").className = "mini-dot" + (bag.recording ? " recording" : "");
    $("label-rosbag-btn").textContent = bag.recording ? `REC ${formatDuration(bag.duration_sec)}` : "Rosbag";
    $("bag-status-text").textContent = bag.recording ? `RECORDING -> ${bag.output_path}` : "IDLE";
    $("btn-bag-start").disabled = bag.recording;
    $("btn-bag-stop").disabled = !bag.recording;
    renderTopicList();

    // Metrics
    if (msg.metrics) {
      const m = msg.metrics;
      $("label-sysmon-btn").textContent = `CPU ${Math.round(m.cpu_pct)}%`;
      $("sysmon-cpu-val").textContent = `${m.cpu_pct.toFixed(1)} %`;
      $("sysmon-mem-val").textContent = `${m.mem_used_gb.toFixed(2)} / ${m.mem_total_gb.toFixed(2)} GB (${m.mem_pct.toFixed(0)}%)`;
      $("sysmon-disk-val").textContent = `${m.disk_free_gb.toFixed(1)} GB free`;
      $("sysmon-temp-val").textContent = m.has_temp ? `${m.temp_c.toFixed(1)} °C` : "-- °C";
      $("sysmon-load-val").textContent = `${m.load1.toFixed(2)} / ${m.load5.toFixed(2)} / ${m.load15.toFixed(2)}`;
    }

    // Sibling viewers
    if (Array.isArray(msg.viewers)) {
      const mp = new Map();
      msg.viewers.forEach((v) => { if (v && v.id) mp.set(v.id, v); });
      state.system.viewers.rosPeers = mp;
      if (!$("popover-viewer-switcher").classList.contains("hidden")) renderViewerSwitcher();
    }
  }

  function renderTopicList() {
    const q = ($("bag-topic-search").value || "").toLowerCase();
    const box = $("bag-topic-list");
    box.innerHTML = "";
    let selCnt = 0;
    for (const t of state.system.topics) {
      if (state.system.selectedTopics.has(t.name)) selCnt++;
      if (q && !t.name.toLowerCase().includes(q)) continue;
      const row = document.createElement("label");
      row.className = "topic-row";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.system.selectedTopics.has(t.name);
      cb.onchange = () => {
        if (cb.checked) state.system.selectedTopics.add(t.name);
        else state.system.selectedTopics.delete(t.name);
        $("bag-topic-count").textContent = `${state.system.selectedTopics.size} / ${state.system.topics.length}`;
      };
      row.appendChild(cb);
      row.appendChild(document.createTextNode(t.name));
      box.appendChild(row);
    }
    $("bag-topic-count").textContent = `${selCnt} / ${state.system.topics.length}`;
  }

  function renderRosbags() {
    const list = $("rosbag-list");
    list.innerHTML = "";
    if (!state.rosbags.length) {
      list.innerHTML = `<div class="item-meta">Rosbag がありません。</div>`;
      return;
    }
    for (const b of state.rosbags) {
      const card = document.createElement("div");
      card.className = "item-card";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.disabled = Boolean(b.active);
      cb.checked = state.selectedBags.has(b.name);
      cb.onchange = () => { if (cb.checked) state.selectedBags.add(b.name); else state.selectedBags.delete(b.name); };
      card.innerHTML = `<div style="flex:1;"><strong>${b.name}</strong> ${b.active ? '<span class="tag t2d">RECORDING</span>' : ''}
        <div class="item-meta">${b.modified || ""} | ${formatBytes(b.size_bytes)} | ${b.format || ""}</div></div>`;
      card.prepend(cb);
      list.appendChild(card);
    }
  }

  function appendLog(e) {
    state.logs.push(e);
    if (state.logs.length > 400) state.logs.shift();
    renderLogs();
  }

  function renderLogs() {
    const q = ($("log-filter").value || "").toLowerCase();
    const box = $("log-box");
    box.innerHTML = "";
    for (const l of state.logs) {
      const line = `[${l.level}] [${l.node}] ${l.msg}`;
      if (q && !line.toLowerCase().includes(q)) continue;
      const div = document.createElement("div");
      div.className = `log-line ${l.level}`;
      div.textContent = line;
      box.appendChild(div);
    }
    box.scrollTop = box.scrollHeight;
  }

  // =========================================================================
  // UI Navigation & Event Bindings
  // =========================================================================
  function closeAllPopovers() {
    document.querySelectorAll(".top-popover").forEach((p) => p.classList.add("hidden"));
  }

  function togglePopover(id) {
    const el = $(id);
    const wasHidden = el.classList.contains("hidden");
    closeAllPopovers();
    if (wasHidden) el.classList.remove("hidden");
  }

  function switchView(name) {
    state.activeView = name;
    document.querySelectorAll(".view-tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
    document.querySelectorAll(".view-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${name}`));
    if (name === "3d") scene3d.resize();
    if (name === "2d") draw2D();
    updateGuideOverlay();
    if (name === "manage") {
      sendAction("map_list", { dir: $("map-dir-input").value || "~/map" });
      sendAction("config_list", {});
      sendAction("rosbag_list", { dir: $("bag-mgr-dir-input").value || "~/rosbag" });
    }
  }

  function switchSubtab(name) {
    document.querySelectorAll(".subtab").forEach((t) => t.classList.toggle("active", t.dataset.subtab === name));
    document.querySelectorAll(".subpane").forEach((p) => p.classList.toggle("active", p.id === `subpane-${name}`));
  }

  // Bind tabs
  document.querySelectorAll(".view-tab").forEach((b) => b.onclick = () => switchView(b.dataset.view));
  document.querySelectorAll(".subtab").forEach((b) => b.onclick = () => switchSubtab(b.dataset.subtab));
  document.querySelectorAll("[data-close-popover]").forEach((b) => b.onclick = () => closeAllPopovers());

  // Viewer switcher & Return to Navigation
  $("btn-viewer-switcher").onclick = () => { togglePopover("popover-viewer-switcher"); probePeerViewers(); };
  $("btn-viewer-refresh").onclick = () => probePeerViewers();
  $("btn-return-nav-top").onclick = navigateToNavigation;
  $("btn-return-nav-banner").onclick = navigateToNavigation;
  $("btn-close-warn-banner").onclick = () => $("align-warning-banner").classList.add("hidden");
  $("btn-close-ok-banner").onclick = () => $("align-success-banner").classList.add("hidden");

  // Diagnostics pill -> jump directly to Manage -> Sensors
  $("sensor-status-pill").onclick = () => { switchView("manage"); switchSubtab("sensors"); };
  document.querySelectorAll("#diag-level-filters .filter-chip").forEach((chip) => {
    chip.onclick = () => {
      state.system.diag.filterLevel = chip.dataset.diagLevel || "ALL";
      document.querySelectorAll("#diag-level-filters .filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
      renderDiagPanel();
    };
  });
  $("diag-search").oninput = (e) => { state.system.diag.search = e.target.value.toLowerCase(); renderDiagPanel(); };
  $("btn-diag-clear").onclick = () => sendAction("diagnostics_clear", {});

  // Localization controls
  $("btn-set-pose-mode").onclick = () => setPosePickMode(!state.posePickMode);
  $("btn-set-pose-side").onclick = () => setPosePickMode(!state.posePickMode);
  $("btn-align-pf-top").onclick = triggerAlign;
  $("btn-run-align").onclick = triggerAlign;
  $("btn-apply-direct").onclick = () => sendAction("apply_direct_pose", readPoseFromInputs());
  $("btn-reset-loc").onclick = () => {
    $("align-warning-banner").classList.add("hidden");
    $("align-success-banner").classList.add("hidden");
    sendAction("reset_localization", {});
  };

  // Numeric pose inputs sync seed immediately on change
  ["pose-x", "pose-y", "pose-z", "pose-yaw"].forEach((id) => {
    $(id).onchange = () => sendSeedPose(readPoseFromInputs());
  });

  // Display checkboxes & camera buttons
  $("chk-show-map").onchange = (e) => { state.show.map = e.target.checked; draw2D(); };
  $("chk-show-scan").onchange = (e) => { state.show.scan = e.target.checked; draw2D(); };
  $("chk-show-particles").onchange = (e) => { state.show.particles = e.target.checked; draw2D(); };
  $("chk-show-seed").onchange = (e) => { state.show.seed = e.target.checked; draw2D(); };
  $("btn-cam-top").onclick = () => { scene3d.cam.pitch = 1.54; scene3d.cam.yaw = -Math.PI / 2; };
  $("btn-cam-reset").onclick = () => { scene3d.cam = { tx: 0, ty: 0, tz: 0, dist: 18, yaw: -Math.PI / 2, pitch: 0.95 }; };
  $("btn-toggle-side").onclick = () => {
    const p = $("side-panel");
    p.classList.toggle("collapsed");
    $("btn-toggle-side").textContent = p.classList.contains("collapsed") ? "▶" : "◀";
  };

  // Quick Map load
  $("btn-quick-map-refresh").onclick = () => sendAction("map_list", { dir: $("map-dir-input").value || "~/map" });
  $("btn-map-list-refresh").onclick = () => sendAction("map_list", { dir: $("map-dir-input").value || "~/map" });
  $("btn-quick-map-load").onclick = () => {
    const name = $("quick-map-select").value;
    if (!name) return showToast("マップを選択してください", false);
    state.selectedMap = name;
    sendAction("map_load", { dir: $("map-dir-input").value || "~/map", name });
  };

  // Popovers & System actions
  $("btn-loc-panel").onclick = () => togglePopover("popover-loc");
  $("btn-rosbag-panel").onclick = () => togglePopover("popover-rosbag");
  $("btn-sysmon-panel").onclick = () => togglePopover("popover-sysmon");
  $("btn-clear-view").onclick = () => sendAction("viewer_reset", {});

  $("btn-apply-launch-dir").onclick = () => sendAction("refresh_launch_files", { launch_dir: $("loc-launch-dir-input").value });
  $("btn-refresh-launch").onclick = () => sendAction("refresh_launch_files", { launch_dir: $("loc-launch-dir-input").value });
  $("btn-loc-start").onclick = () => {
    const file = $("loc-launch-select").value;
    if (!file) return showToast("Launch ファイルを選択してください", false);
    if (state.system.conflict && state.system.conflict.active) {
      openConflictModal(file, state.system.conflict);
      return;
    }
    sendAction("loc_start", { launch_file: file });
  };
  $("btn-loc-stop").onclick = () => sendAction("loc_stop", {});
  $("btn-loc-stop-peer").onclick = () => {
    $("btn-loc-stop-peer").disabled = true;
    sendAction("stop_peer_launch", {});
  };
  $("btn-conflict-close").onclick = closeConflictModal;
  $("btn-conflict-cancel").onclick = closeConflictModal;
  $("btn-conflict-stop-only").onclick = () => {
    $("btn-conflict-stop-only").disabled = true;
    sendAction("stop_peer_launch", {});
  };
  $("btn-conflict-stop-start").onclick = () => {
    const file = state.system.pendingLaunchFile || $("loc-launch-select").value;
    if (!file) return;
    $("btn-conflict-stop-start").disabled = true;
    sendAction("loc_start", { launch_file: file, stop_peer: true });
  };
  $("btn-lock-goto-peer").onclick = () => {
    const port = (state.system.conflict && state.system.conflict.peer_port) || 8080;
    window.location.href = buildViewerUrl(port);
  };
  $("btn-lock-stop-peer").onclick = () => {
    $("btn-lock-stop-peer").disabled = true;
    sendAction("stop_peer_launch", {});
  };

  // Center Setup Guide overlay actions
  if ($("guide-launch-select")) {
    $("guide-launch-select").onchange = (e) => {
      if ($("loc-launch-select")) $("loc-launch-select").value = e.target.value;
    };
  }
  if ($("guide-map-select")) {
    $("guide-map-select").onchange = (e) => {
      state.selectedMap = e.target.value;
      if ($("quick-map-select")) $("quick-map-select").value = e.target.value;
    };
  }
  $("btn-guide-start-loc").onclick = () => {
    const file = ($("guide-launch-select") && $("guide-launch-select").value) || $("loc-launch-select").value;
    if (!file) return showToast("Launch ファイルを選択してください", false);
    if ($("loc-launch-select")) $("loc-launch-select").value = file;
    if (state.system.conflict && state.system.conflict.active) {
      openConflictModal(file, state.system.conflict);
      return;
    }
    sendAction("loc_start", { launch_file: file });
  };
  $("btn-guide-map-refresh").onclick = () => sendAction("map_list", { dir: $("map-dir-input").value || "~/map" });
  $("btn-guide-load-map").onclick = () => {
    const name = ($("guide-map-select") && $("guide-map-select").value) || $("quick-map-select").value;
    if (!name) return showToast("マップを選択してください", false);
    state.selectedMap = name;
    if ($("quick-map-select")) $("quick-map-select").value = name;
    sendAction("map_load", { dir: $("map-dir-input").value || "~/map", name });
  };
  $("btn-guide-open-manage").onclick = () => {
    switchView("manage");
    switchSubtab("maps");
  };

  $("btn-topics-all").onclick = () => { state.system.topics.forEach((t) => state.system.selectedTopics.add(t.name)); renderTopicList(); };
  $("btn-topics-none").onclick = () => { state.system.selectedTopics.clear(); renderTopicList(); };
  $("btn-topics-refresh").onclick = () => sendAction("refresh_topics", {});
  $("bag-topic-search").oninput = renderTopicList;
  $("btn-bag-start").onclick = () => sendAction("rosbag_start", {
    dir: $("bag-dir-input").value || "~/rosbag",
    name: $("bag-name-input").value || "",
    topics: [...state.system.selectedTopics],
  });
  $("btn-bag-stop").onclick = () => sendAction("rosbag_stop", {});
  $("btn-bag-list-refresh").onclick = () => sendAction("rosbag_list", { dir: $("bag-mgr-dir-input").value || "~/rosbag" });
  $("btn-bag-delete-sel").onclick = () => {
    const names = [...state.selectedBags];
    if (!names.length) return showToast("削除する Rosbag を選択してください", false);
    if (!confirm(`${names.length} 件の Rosbag を削除しますか？`)) return;
    sendAction("rosbag_delete", { dir: $("bag-mgr-dir-input").value || "~/rosbag", names, confirm: true });
    state.selectedBags.clear();
  };

  // YAML Config Editor
  $("cfg-file-select").onchange = (e) => sendAction("config_read", { file: e.target.value });
  $("btn-cfg-refresh").onclick = () => sendAction("config_list", {});
  $("chk-cfg-raw").onchange = (e) => {
    $("cfg-params-table").classList.toggle("hidden", e.target.checked);
    $("cfg-raw-editor").classList.toggle("hidden", !e.target.checked);
  };
  $("btn-cfg-save").onclick = () => {
    const file = $("cfg-file-select").value;
    if (!file) return;
    if ($("chk-cfg-raw").checked) {
      sendAction("config_save_raw", { file, raw: $("cfg-raw-editor").value });
    } else {
      const keys = [], values = [];
      $("cfg-params-table").querySelectorAll("input[data-param-key]").forEach((inp) => {
        keys.push(inp.dataset.paramKey);
        values.push(inp.value);
      });
      sendAction("config_save_params", { file, keys, values });
    }
  };

  // Logs & Shutdown
  $("log-filter").oninput = renderLogs;
  $("btn-log-clear").onclick = () => { state.logs = []; $("log-box").innerHTML = ""; };
  $("btn-shutdown-open").onclick = () => $("modal-shutdown").classList.remove("hidden");
  $("btn-shutdown-close").onclick = () => $("modal-shutdown").classList.add("hidden");
  $("btn-shutdown-cancel").onclick = () => $("modal-shutdown").classList.add("hidden");
  $("btn-shutdown-confirm").onclick = () => {
    $("modal-shutdown").classList.add("hidden");
    sendAction("system_shutdown", { confirm: true });
  };

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "Escape") { setPosePickMode(false); closeAllPopovers(); }
    if (e.key === "p" || e.key === "P") setPosePickMode(!state.posePickMode);
  });

  connectWs();
})();
