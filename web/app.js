const DEFAULT_SAMPLE = {
  genomics: {
    positions: Array.from({ length: 128 }, (_, i) => 10500 + i * 145),
    dosages: Array.from({ length: 128 }, (_, i) => (i % 5 === 0 ? (i * 7) % 3 : 0.0)),
  },
  imaging: {
    patches: Array.from({ length: 8 }, (_, i) =>
      Array.from({ length: 32 }, (_, j) => Number((((i + j) % 11 - 5) / 5.0).toFixed(3)))
    ),
  },
  ehr: [
    { code_id: 102, value: 0.45, hours_from_admission: 0.5 },
    { code_id: 318, value: -0.8, hours_from_admission: 4.0 },
    { code_id: 512, value: 1.35, hours_from_admission: 12.0 },
    { code_id: 204, value: 0.1, hours_from_admission: 24.0 },
    { code_id: 890, value: -0.25, hours_from_admission: 36.0 },
  ],
};

const payloadEl = document.getElementById("payload-input");
const horizonSlider = document.getElementById("horizon-slider");
const horizonVal = document.getElementById("horizon-val");
const statusBadge = document.getElementById("api-status-badge");

function buildFilteredPayload() {
  let base;
  try {
    base = JSON.parse(payloadEl.value);
  } catch (err) {
    base = structuredClone(DEFAULT_SAMPLE);
  }
  const req = {
    rollout_horizon_months: Number(horizonSlider.value),
  };
  if (document.getElementById("use-genomics").checked && base.genomics) {
    req.genomics = base.genomics;
  }
  if (document.getElementById("use-imaging").checked && base.imaging) {
    req.imaging = base.imaging;
  }
  if (document.getElementById("use-ehr").checked && base.ehr) {
    req.ehr = base.ehr;
  }
  return req;
}

function resetSample() {
  payloadEl.value = JSON.stringify(DEFAULT_SAMPLE, null, 2);
}

horizonSlider.addEventListener("input", () => {
  horizonVal.textContent = horizonSlider.value;
});

document.getElementById("btn-load-sample").addEventListener("click", resetSample);

function localFallbackPredict(req) {
  const raw = JSON.stringify(req);
  let hash = 2166136261;
  for (let i = 0; i < raw.length; i++) {
    hash ^= raw.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const seed = Math.abs(hash % 1000) / 1000;
  const horizonFactor = 1 + (req.rollout_horizon_months || 0) / 120;
  const baseHazard = (0.018 + 0.03 * seed) * horizonFactor;

  let surv = 1.0;
  const curve = [];
  const months = [];
  for (let k = 1; k <= 12; k++) {
    surv *= 1.0 - Math.min(0.25, baseHazard * (1 + k * 0.04));
    curve.push(Number(surv.toFixed(4)));
    months.push(k * 3);
  }
  const latent = Array.from({ length: 16 }, (_, i) =>
    Number((Math.sin(seed * 12.3 + i * 0.9) * 0.25).toFixed(4))
  );
  const mahal = Number((7.2 + seed * 6.4 * horizonFactor).toFixed(3));
  return {
    active_modalities: ["genomics", "imaging", "ehr"].filter((k) => Boolean(req[k])),
    latent_preview: latent,
    mahalanobis_distance: mahal,
    in_distribution: mahal <= 18.0,
    risk_score: Number((1.0 - curve[curve.length - 1]).toFixed(4)),
    survival_curve: curve,
    horizon_bins_months: months,
    source: "Browser Preview (Configure Cloud Run URL above for live GCP inference)",
  };
}

function renderSurvivalChart(months, survival) {
  const svg = document.getElementById("survival-svg");
  const w = 460, h = 185, padL = 42, padR = 16, padT = 14, padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const pts = survival.map((s, idx) => {
    const x = padL + (idx / Math.max(1, survival.length - 1)) * plotW;
    const y = padT + (1.0 - Math.max(0, Math.min(1, s))) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const areaPts = `${padL},${padT + plotH} ` + pts.join(" ") + ` ${padL + plotW},${padT + plotH}`;

  svg.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1" />
    <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1" />
    <text x="8" y="${padT + 10}" font-size="10" fill="#64748b">1.0</text>
    <text x="8" y="${padT + plotH / 2}" font-size="10" fill="#64748b">0.5</text>
    <text x="8" y="${padT + plotH}" font-size="10" fill="#64748b">0.0</text>
    <text x="${padL}" y="${h - 6}" font-size="10" fill="#64748b">${months[0]}m</text>
    <text x="${padL + plotW / 2 - 10}" y="${h - 6}" font-size="10" fill="#64748b">18m</text>
    <text x="${padL + plotW - 22}" y="${h - 6}" font-size="10" fill="#64748b">${months[months.length - 1]}m</text>
    <polygon points="${areaPts}" fill="rgba(37, 99, 235, 0.12)" />
    <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${pts.join(" ")}" />
  `;
}

async function runQuery() {
  const req = buildFilteredPayload();
  if (!req.genomics && !req.imaging && !req.ehr) {
    alert("Enable at least one modality checkbox (Genomics, Imaging, or EHR).");
    return;
  }

  const baseUrl = document.getElementById("gcp-url").value.trim().replace(/\/$/, "");
  statusBadge.textContent = "Querying...";
  statusBadge.style.background = "#fef3c7";

  let result;
  if (baseUrl && !baseUrl.includes("placeholder")) {
    try {
      const resp = await fetch(`${baseUrl}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      result = await resp.json();
      statusBadge.textContent = "Connected: Google Cloud Run";
      statusBadge.style.background = "#dcfce7";
    } catch (err) {
      result = localFallbackPredict(req);
      statusBadge.textContent = "Offline Preview Mode (GCP Unreachable)";
      statusBadge.style.background = "#fee2e2";
    }
  } else {
    result = localFallbackPredict(req);
    statusBadge.textContent = "Local Preview (Set Cloud Run URL)";
    statusBadge.style.background = "#e0f2fe";
  }

  document.getElementById("out-risk").textContent = `${(result.risk_score * 100).toFixed(1)}%`;
  document.getElementById("out-mahal").textContent = result.mahalanobis_distance;
  const oodEl = document.getElementById("out-ood");
  oodEl.textContent = result.in_distribution ? "Coherent (In-Manifold)" : "OOD Drift Warning";
  oodEl.style.color = result.in_distribution ? "#15803d" : "#b45309";

  renderSurvivalChart(result.horizon_bins_months, result.survival_curve);
  document.getElementById("out-latent").textContent =
    `Active Modalities: [${result.active_modalities.join(", ")}]\n` +
    `z[:16] = [${result.latent_preview.join(", ")}]`;
}

document.getElementById("btn-run").addEventListener("click", runQuery);
resetSample();
runQuery();
