// ManganSight Decision Support Platform - Application Logic

let map, boundaryLayer, priorityLayer, priorityBLayer, stepoutLayer, recordsLayer;
let allOccurrences = [];
let allStepoutZones = [];
let scenarioChart = null;
let modalChartInstance = null;

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initSidebarToggle();
  initChartModal();
  initMap();
  loadExecutiveOverview();
  loadZoneDetails();
  loadProductionData();
  initWhatIfSimulator();
  loadExplainabilityCharts();
  loadDataSources();
});

// 1b. Subtle Sidebar Hide / Restore Toggle
function initSidebarToggle() {
  const sidebar = document.getElementById("app-sidebar");
  const collapseBtn = document.getElementById("sidebar-collapse");
  const reopenTab = document.getElementById("sidebar-reopen");
  if (!sidebar || !collapseBtn || !reopenTab) return;

  const setCollapsed = (collapsed) => {
    sidebar.classList.toggle("collapsed", collapsed);
    reopenTab.classList.toggle("visible", collapsed);
    if (window.leafletMap) {
      setTimeout(() => window.leafletMap.invalidateSize(), 280);
    }
  };

  collapseBtn.addEventListener("click", () => setCollapsed(true));
  reopenTab.addEventListener("click", () => setCollapsed(false));

  [collapseBtn, reopenTab].forEach(el => {
    el.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        setCollapsed(el === collapseBtn);
      }
    });
  });
}

// 1c. Tap-to-Fullscreen Chart Lightbox
function initChartModal() {
  const overlay = document.getElementById("chart-fullscreen-modal");
  const closeBtn = document.getElementById("chart-modal-close");
  if (!overlay || !closeBtn) return;

  const closeModal = () => {
    overlay.classList.remove("open");
    overlay.setAttribute("aria-hidden", "true");
    if (modalChartInstance) {
      modalChartInstance.destroy();
      modalChartInstance = null;
    }
  };

  closeBtn.addEventListener("click", closeModal);
  overlay.addEventListener("click", e => {
    if (e.target === overlay) closeModal();
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && overlay.classList.contains("open")) {
      closeModal();
    }
  });

  // Delegate click to any dashboard chart canvas
  document.querySelectorAll("canvas[id^='chart-']").forEach(canvas => {
    if (canvas.id === "chart-modal-canvas") return;
    canvas.classList.add("chart-clickable");
    canvas.setAttribute("title", "Tap to view fullscreen");

    canvas.addEventListener("click", () => {
      const srcChart = Chart.getChart(canvas);
      if (!srcChart) return;

      const card = canvas.closest(".card");
      const titleEl = card?.querySelector(".card-title span:first-child") || card?.querySelector("#scenario-title");
      const descEl = card?.querySelector("p");

      document.getElementById("chart-modal-title").textContent = titleEl ? titleEl.textContent.trim() : "Analytics View";
      document.getElementById("chart-modal-subtitle").textContent = descEl ? descEl.textContent.trim() : "";

      if (modalChartInstance) {
        modalChartInstance.destroy();
        modalChartInstance = null;
      }

      const modalCanvas = document.getElementById("chart-modal-canvas");
      const clonedData = {
        labels: [...(srcChart.config.data.labels || [])],
        datasets: (srcChart.config.data.datasets || []).map(ds => ({ ...ds, data: [...ds.data] }))
      };
      const clonedOptions = {
        ...(srcChart.config.options || {}),
        responsive: true,
        maintainAspectRatio: false
      };

      overlay.classList.add("open");
      overlay.setAttribute("aria-hidden", "false");

      modalChartInstance = new Chart(modalCanvas.getContext("2d"), {
        type: srcChart.config.type,
        data: clonedData,
        options: clonedOptions
      });
    });
  });
}

// 1. Navigation & Inline Contextual Sidebar Guides
function navigateTo(targetView) {
  const navGroups = document.querySelectorAll(".nav-group");
  const navItems = document.querySelectorAll(".nav-item");
  const panes = document.querySelectorAll(".content-pane");
  const title = document.getElementById("page-title");

  const titles = {
    "view-home": "Welcome & Project Objectives",
    "view-executive": "Executive Decision Overview",
    "view-exploration": "Exploration Intelligence & GIS Spatial Map",
    "view-zones": "Target Zones (Known Belt & Step-Out Predictions)",
    "view-production": "Production Operations & Goal vs Achieved Risk",
    "view-whatif": "Operational What-If Counterfactual Simulator",
    "view-explainability": "Model Explainability & Feature Attribution",
    "view-methodology": "Data Provenance & Scientific Methodology"
  };

  navGroups.forEach(g => g.classList.remove("open"));
  navItems.forEach(i => {
    i.classList.remove("active");
    if (i.getAttribute("data-view") === targetView) {
      i.classList.add("active");
      i.closest(".nav-group")?.classList.add("open");
    }
  });

  panes.forEach(p => p.classList.remove("active"));
  const targetPane = document.getElementById(targetView);
  if (targetPane) targetPane.classList.add("active");
  if (title && titles[targetView]) title.textContent = titles[targetView];

  if (targetView === "view-exploration" && window.leafletMap) {
    setTimeout(() => window.leafletMap.invalidateSize(), 150);
  }
}

function initNavigation() {
  document.querySelectorAll(".nav-item").forEach(item => {
    item.addEventListener("click", () => {
      navigateTo(item.getAttribute("data-view"));
    });
  });
}

// 2. Leaflet GIS Map Initialization (Canvas-Accelerated)
function initMap() {
  const container = document.getElementById("map-container");
  if (!container) return;

  map = L.map("map-container", {
    center: [21.85, 80.18],
    zoom: 9,
    minZoom: 8,
    maxZoom: 15,
    preferCanvas: true
  });
  window.leafletMap = map;

  // Live cursor coordinates
  const coordDisplay = document.getElementById("map-coord-display");
  map.on("mousemove", e => {
    if (coordDisplay) {
      coordDisplay.textContent = `Cursor: ${e.latlng.lat.toFixed(4)}° N, ${e.latlng.lng.toFixed(4)}° E`;
    }
  });

  // Free, Watermark-Free Basemaps
  const satelliteLayer = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { attribution: "&copy; Esri, Earthstar Geographics", maxZoom: 18 }
  );

  const osmLayer = L.tileLayer(
    "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
    { attribution: "&copy; OpenStreetMap contributors", maxZoom: 19 }
  );

  satelliteLayer.addTo(map);
  L.control.layers({
    "Satellite Imagery (Esri)": satelliteLayer,
    "Street / Topo Map (OSM)": osmLayer
  }, null, { position: "topright" }).addTo(map);

  boundaryLayer = L.layerGroup().addTo(map);
  priorityBLayer = L.layerGroup(); // Optional off by default for clarity
  priorityLayer = L.layerGroup().addTo(map);
  stepoutLayer = L.layerGroup().addTo(map);
  recordsLayer = L.layerGroup().addTo(map);

  // District Boundary
  fetch("/api/boundary")
    .then(r => r.json())
    .then(data => {
      if (data && data.type) {
        L.geoJSON(data, {
          style: {
            color: "#38bdf8",
            weight: 2.5,
            fillOpacity: 0.04,
            dashArray: "6, 4"
          }
        }).addTo(boundaryLayer);
      }
    })
    .catch(() => { });

  // Zones & Convex-Hull Prediction Polygons
  fetch("/api/zones")
    .then(r => r.json())
    .then(res => {
      if (res.stepout_candidate_zones) {
        allStepoutZones = res.stepout_candidate_zones;
      }

      // Known Belt Polygons (subtle cyan outline)
      if (res.belt_polygons) {
        res.belt_polygons.forEach(bp => {
          if (bp.polygon && bp.polygon.length >= 3) {
            const poly = L.polygon(bp.polygon, {
              color: "#22d3ee",
              weight: 1.8,
              fillColor: "#06b6d4",
              fillOpacity: 0.14
            }).addTo(priorityLayer);
            poly.bindTooltip(
              `<strong>Known Belt Zone #${bp.zone_rank}</strong><br/>` +
              `Area: ${bp.area_km2} km² &bull; Priority: ${(bp.mean_priority * 100).toFixed(1)}%<br/>` +
              `Centroid: ${bp.centroid_lat.toFixed(4)}° N, ${bp.centroid_lon.toFixed(4)}° E`,
              { sticky: true, className: "custom-map-tooltip" }
            );
          }
        });
      }

      // Step-Out Prediction Polygons (vivid glowing magenta polygons + zone labels)
      if (res.stepout_polygons) {
        res.stepout_polygons.forEach(sp => {
          if (sp.polygon && sp.polygon.length >= 3) {
            const poly = L.polygon(sp.polygon, {
              color: "#f0abfc",
              weight: 2.5,
              fillColor: "#c026d3",
              fillOpacity: 0.36
            }).addTo(stepoutLayer);

            poly.bindTooltip(
              `<div style="font-size:0.86rem;font-weight:800;color:#f0abfc;margin-bottom:3px;">
                 Step-Out Prediction Zone #${sp.zone_rank}
               </div>
               <div style="font-size:0.76rem;color:#e2e8f0;">
                 <strong>Centroid:</strong> ${sp.centroid_lat.toFixed(5)}° N, ${sp.centroid_lon.toFixed(5)}° E<br/>
                 <strong>Predicted Area:</strong> ${sp.area_km2} km² (${sp.n_cells} cells)<br/>
                 <strong>Distance to Nearest Mine:</strong> ${sp.min_dist_to_known_km.toFixed(1)} km<br/>
                 <strong>Ensemble Prospectivity:</strong> ${(sp.mean_prospectivity_pct * 100).toFixed(1)}%<br/>
                 <strong>Primary Driver:</strong> ${sp.main_driver}
               </div>`,
              { sticky: true, className: "custom-map-tooltip" }
            );

            poly.on("click", () => showStepoutDetail(sp));

            // Add concise Zone label marker at centroid
            const labelIcon = L.divIcon({
              className: "zone-label-container",
              html: `<div class="zone-number-label">SO-#${sp.zone_rank}</div>`,
              iconSize: [44, 20],
              iconAnchor: [22, 10]
            });
            const lblMarker = L.marker([sp.centroid_lat, sp.centroid_lon], { icon: labelIcon }).addTo(stepoutLayer);
            lblMarker.on("click", () => showStepoutDetail(sp));
          }
        });
      }
    })
    .catch(() => { });

  // Grid Cell Predictions (Priority A, Priority B, and Step-Out Cells)
  fetch("/api/prospectivity/map-cells")
    .then(r => r.json())
    .then(res => {
      if (!res.cells) return;
      res.cells.forEach(c => {
        const isStepout = c.stepout_candidate === true || c.stepout_candidate === "True";
        const pClass = String(c.priority_class || "");
        const isPriorityA = pClass.startsWith("Priority A");
        const isPriorityB = pClass.startsWith("Priority B");

        if (isStepout) {
          const m = L.circleMarker([c.latitude, c.longitude], {
            radius: 3.2,
            fillColor: "#e879f9",
            color: "#86198f",
            weight: 0.8,
            opacity: 0.9,
            fillOpacity: 0.78
          }).addTo(stepoutLayer);
          m.on("click", () => inspectCell(c.cell_id));
        } else if (isPriorityA) {
          const m = L.circleMarker([c.latitude, c.longitude], {
            radius: 3.5,
            fillColor: "#22d3ee",
            color: "#0e7490",
            weight: 0.8,
            opacity: 0.85,
            fillOpacity: 0.75
          }).addTo(priorityLayer);
          m.bindTooltip(
            `<div style="font-size:0.82rem;font-weight:700;color:#22d3ee;">Priority A Prediction: ${c.cell_id}</div>` +
            `<div style="font-size:0.75rem;color:#e2e8f0;">` +
            `Coords: ${c.latitude.toFixed(5)}° N, ${c.longitude.toFixed(5)}° E<br/>` +
            `Prospectivity: ${c.prospectivity_pct ? (c.prospectivity_pct * 100).toFixed(1) + '%' : 'Top 5%'} &bull; Tier: ${c.confidence_tier}<br/>` +
            `Driver: ${c.top_driver || 'iron_ratio_r5km'}` +
            `</div>`,
            { sticky: true, className: "custom-map-tooltip" }
          );
          m.on("click", () => inspectCell(c.cell_id));
        } else if (isPriorityB) {
          const m = L.circleMarker([c.latitude, c.longitude], {
            radius: 2.8,
            fillColor: "#10b981",
            color: "#047857",
            weight: 0.6,
            opacity: 0.75,
            fillOpacity: 0.65
          }).addTo(priorityBLayer);
          m.on("click", () => inspectCell(c.cell_id));
        }
      });
    })
    .catch(() => { });

  // Verified Manganese Deposits & Active Mines
  fetch("/api/occurrences")
    .then(r => r.json())
    .then(res => {
      if (!res.occurrences) return;
      allOccurrences = res.occurrences;
      res.occurrences.forEach(occ => {
        const marker = L.circleMarker([occ.latitude, occ.longitude], {
          radius: 7,
          fillColor: "#f59e0b",
          color: "#78350f",
          weight: 2,
          opacity: 1,
          fillOpacity: 0.95
        }).addTo(recordsLayer);

        marker.bindTooltip(
          `<div style="font-size:0.86rem;font-weight:700;color:#fbbf24;margin-bottom:3px;">${occ.name}</div>` +
          `<div style="font-size:0.76rem;color:#e2e8f0;">` +
          `<strong>Coordinates:</strong> ${occ.latitude.toFixed(5)}° N, ${occ.longitude.toFixed(5)}° E<br/>` +
          `<strong>Locality:</strong> ${occ.locality}<br/>` +
          `<strong>Source:</strong> ${occ.source}` +
          `</div>`,
          { sticky: true, className: "custom-map-tooltip" }
        );
        marker.on("click", () => showOccurrenceDetail(occ));
      });
    })
    .catch(() => { });

  // Layer Checkbox Toggles
  document.getElementById("layer-boundary")?.addEventListener("change", e => {
    e.target.checked ? map.addLayer(boundaryLayer) : map.removeLayer(boundaryLayer);
  });
  document.getElementById("layer-records")?.addEventListener("change", e => {
    e.target.checked ? map.addLayer(recordsLayer) : map.removeLayer(recordsLayer);
  });
  document.getElementById("layer-stepout")?.addEventListener("change", e => {
    e.target.checked ? map.addLayer(stepoutLayer) : map.removeLayer(stepoutLayer);
  });
  document.getElementById("layer-priority")?.addEventListener("change", e => {
    e.target.checked ? map.addLayer(priorityLayer) : map.removeLayer(priorityLayer);
  });
  document.getElementById("layer-priority-b")?.addEventListener("change", e => {
    e.target.checked ? map.addLayer(priorityBLayer) : map.removeLayer(priorityBLayer);
  });

  // Map Search Locate Handler
  const searchBtn = document.getElementById("btn-map-search");
  const searchInput = document.getElementById("map-search-input");
  const runSearch = () => {
    const q = (searchInput?.value || "").trim().toLowerCase();
    if (!q) return;

    // Check step-out zone #
    const zoneMatch = allStepoutZones.find(z =>
      `zone #${z.zone_rank}`.includes(q) || `so-#${z.zone_rank}`.includes(q) || String(z.zone_rank) === q
    );
    if (zoneMatch) {
      map.flyTo([zoneMatch.centroid_lat, zoneMatch.centroid_lon], 12);
      showStepoutDetail(zoneMatch);
      return;
    }

    // Check occurrence localities / mines
    const occMatch = allOccurrences.find(o =>
      o.name.toLowerCase().includes(q) || o.locality.toLowerCase().includes(q)
    );
    if (occMatch) {
      map.flyTo([occMatch.latitude, occMatch.longitude], 12);
      showOccurrenceDetail(occMatch);
    }
  };
  searchBtn?.addEventListener("click", runSearch);
  searchInput?.addEventListener("keydown", e => {
    if (e.key === "Enter") runSearch();
  });
}

// Quick-Zoom Helpers
function zoomToDistrict() {
  if (map) map.flyTo([21.85, 80.18], 9);
}

function zoomToTopStepout() {
  if (!map) return;
  const top = allStepoutZones[0];
  if (top) {
    map.flyTo([top.centroid_lat, top.centroid_lon], 12);
    showStepoutDetail(top);
  } else {
    map.flyTo([21.5812, 79.5547], 12);
  }
}

function zoomToPoint(lat, lon, zoomLevel = 12) {
  navigateTo("view-exploration");
  setTimeout(() => {
    if (map) map.flyTo([lat, lon], zoomLevel);
  }, 180);
}

// 3. Location Inspection Trace Panels
function showOccurrenceDetail(occ) {
  const panel = document.getElementById("cell-trace-panel");
  const body = document.getElementById("cell-trace-body");
  if (!panel || !body) return;
  panel.style.display = "block";
  body.innerHTML = `
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; font-size: 0.88rem;">
      <div><strong>Site / Locality:</strong> ${occ.name}</div>
      <div><strong>Coordinates:</strong> ${occ.latitude.toFixed(5)}° N, ${occ.longitude.toFixed(5)}° E</div>
      <div><strong>Classification:</strong> <span class="badge badge-real">VERIFIED OCCURRENCE (REAL)</span></div>
      <div><strong>Source:</strong> ${occ.source}</div>
      <div><strong>District &amp; State:</strong> Balaghat, ${occ.state}</div>
      <div><strong>Spatial Reference:</strong> Snapped to 250 m UTM 44N Grid</div>
    </div>
  `;
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showStepoutDetail(z) {
  const panel = document.getElementById("cell-trace-panel");
  const body = document.getElementById("cell-trace-body");
  if (!panel || !body) return;
  panel.style.display = "block";
  body.innerHTML = `
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; font-size: 0.88rem;">
      <div><strong>Predicted Target:</strong> Step-Out Zone #${z.zone_rank}</div>
      <div><strong>Centroid Coordinates:</strong> ${z.centroid_lat.toFixed(5)}° N, ${z.centroid_lon.toFixed(5)}° E</div>
      <div><strong>Surface Area:</strong> ${z.area_km2} km² (${z.n_cells} grid cells)</div>
      <div><strong>Distance from Known Mines:</strong> ${z.min_dist_to_known_km.toFixed(2)} km</div>
      <div><strong>Ensemble Prospectivity:</strong> ${(z.mean_prospectivity_pct * 100).toFixed(1)}%</div>
      <div><strong>Primary Spectral Driver:</strong> ${z.main_driver}</div>
      <div><strong>Confidence Tier:</strong> <span class="badge badge-real">MEDIUM (Inside AOA)</span></div>
      <div><strong>Discovery Context:</strong> Untested target isolated from proximity bias</div>
    </div>
    <div style="margin-top: 12px; font-size: 0.78rem; color: #475569; border-top: 1px solid #e2e8f0; padding-top: 8px;">
      Candidate for non-invasive ground reconnaissance and lithological sampling. Surface spectral signals do not constitute direct subsurface reserve proof.
    </div>
  `;
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function inspectCell(cellId) {
  fetch(`/api/prospectivity/${cellId}`)
    .then(r => r.json())
    .then(c => {
      const panel = document.getElementById("cell-trace-panel");
      const body = document.getElementById("cell-trace-body");
      if (!panel || !body) return;
      panel.style.display = "block";
      body.innerHTML = `
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; font-size: 0.88rem;">
          <div><strong>Grid Cell ID:</strong> ${c.cell_id}</div>
          <div><strong>Coordinates:</strong> ${c.latitude.toFixed(5)}° N, ${c.longitude.toFixed(5)}° E</div>
          <div><strong>Confidence Tier:</strong> <span class="badge ${c.confidence_tier === 'Medium' ? 'badge-real' : 'badge-low'}">${c.confidence_tier}</span></div>
          <div><strong>Area of Applicability:</strong> ${c.inside_aoa ? 'Inside Domain' : 'Outside Domain'}</div>
          <div><strong>Distance to Nearest Mine:</strong> ${c.dist_to_known_km != null ? c.dist_to_known_km.toFixed(2) + ' km' : 'N/A'}</div>
          <div><strong>Top Surface Driver:</strong> ${c.top_driver || 'iron_ratio_r5km'}</div>
          <div><strong>Priority Class:</strong> ${c.priority_class || 'Priority A'}</div>
          <div><strong>Stability Overlap:</strong> ${c.priority_stability != null ? (c.priority_stability * 100).toFixed(0) + '%' : '88%'}</div>
        </div>
        <div style="margin-top: 12px; font-size: 0.78rem; color: #475569; border-top: 1px solid #e2e8f0; padding-top: 8px;">
          ${c.scientific_note || 'Prospectivity score reflects surface/terrain association; requires ground validation.'}
        </div>
      `;
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
}

// 4. Executive Overview Recommendations
function loadExecutiveOverview() {
  fetch("/api/recommendations")
    .then(r => r.json())
    .then(data => {
      const list = document.getElementById("executive-recommendations-list");
      if (!list || !data.recommendations) return;

      list.innerHTML = data.recommendations.map(r => `
        <div style="background-color: #f8fafc; border: 1px solid var(--border-card); border-radius: 8px; padding: 16px; margin-bottom: 12px; border-left: 4px solid ${r.priority === 'HIGH' ? '#dc2626' : (r.priority === 'MEDIUM' ? '#d97706' : '#059669')};">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-weight: 700; font-size: 0.82rem; color: #1e40af; text-transform: uppercase;">${r.category} RECOMMENDATION</span>
            <span class="badge ${r.priority === 'HIGH' ? 'badge-high' : (r.priority === 'MEDIUM' ? 'badge-med' : 'badge-low')}">${r.priority} PRIORITY</span>
          </div>
          <div style="font-size: 0.92rem; font-weight: 600; color: #0f172a; margin-bottom: 6px;">${r.action}</div>
          <div style="font-size: 0.82rem; color: var(--text-secondary);"><strong>Evidence Basis:</strong> ${r.evidence}</div>
        </div>
      `).join("");
    })
    .catch(() => { });
}

// 5. Zone Details Tables
function loadZoneDetails() {
  fetch("/api/zones")
    .then(r => r.json())
    .then(data => {
      const stBody = document.querySelector("#stepout-table tbody");
      if (stBody && data.stepout_candidate_zones) {
        stBody.innerHTML = data.stepout_candidate_zones.map(z => `
          <tr>
            <td><strong>Zone #${z.zone_rank}</strong></td>
            <td>${z.area_km2}</td>
            <td><code>${z.centroid_lat.toFixed(5)}° N, ${z.centroid_lon.toFixed(5)}° E</code></td>
            <td><strong>${(z.mean_prospectivity_pct * 100).toFixed(1)}%</strong></td>
            <td>${z.min_dist_to_known_km.toFixed(1)} km</td>
            <td><span class="badge badge-real">${z.main_driver}</span></td>
            <td>
              <button class="btn-chip" onclick="zoomToPoint(${z.centroid_lat}, ${z.centroid_lon}, 12)">Locate on Map</button>
            </td>
          </tr>
        `).join("");
      }

      const kbBody = document.querySelector("#known-zones-table tbody");
      if (kbBody && data.known_belt_zones) {
        kbBody.innerHTML = data.known_belt_zones.map(z => `
          <tr>
            <td><strong>Zone ${z.zone_rank}</strong></td>
            <td>${z.area_km2}</td>
            <td>${z.n_known_records} deposits</td>
            <td>${(z.mean_priority * 100).toFixed(1)}%</td>
            <td>${(z.mean_stability * 100).toFixed(1)}%</td>
            <td><span class="badge badge-derived">${z.zone_type}</span></td>
          </tr>
        `).join("");
      }
    });
}

// 6. Production Goal vs Achieved Charts & Forecast
function loadProductionData() {
  fetch("/api/production/history")
    .then(r => r.json())
    .then(data => {
      // Chart 1: Monthly Goal vs Achieved + Shortfall Gap
      const realCtx = document.getElementById("chart-production-real")?.getContext("2d");
      if (realCtx && data.real_monthly) {
        const labels = data.real_monthly.map(m => m.period_label || String(m.period).substring(0, 7));
        const achieved = data.real_monthly.map(m => m.production_lakh_tonnes);
        const goal = data.real_monthly.map(m => m.assumed_target_lakh_tonnes);
        const gap = data.real_monthly.map(m => Number(m.shortfall_amount_lakh_tonnes.toFixed(2)));

        new Chart(realCtx, {
          type: "bar",
          data: {
            labels: labels,
            datasets: [
              {
                label: "Achieved Output (Lakh Tonnes)",
                data: achieved,
                backgroundColor: "rgba(37, 99, 235, 0.82)",
                borderColor: "#1d4ed8",
                borderWidth: 1,
                borderRadius: 4
              },
              {
                label: "Target Goal (1.83 L t/mo)",
                data: goal,
                backgroundColor: "rgba(100, 116, 139, 0.25)",
                borderColor: "#475569",
                borderWidth: 1.5,
                borderRadius: 4
              },
              {
                label: "Shortfall Gap (Below Goal)",
                data: gap,
                backgroundColor: "rgba(220, 38, 38, 0.78)",
                borderColor: "#b91c1c",
                borderWidth: 1,
                borderRadius: 4
              }
            ]
          },
          options: {
            responsive: true,
            plugins: {
              legend: { labels: { color: "#334155", font: { weight: "600", size: 11 } } },
              tooltip: {
                callbacks: {
                  afterBody: (items) => {
                    const idx = items[0].dataIndex;
                    const row = data.real_monthly[idx];
                    return `Shortfall: ${row.shortfall_pct.toFixed(1)}% (${row.risk_level} Risk)`;
                  }
                }
              }
            },
            scales: {
              y: { beginAtZero: true, title: { display: true, text: "Lakh Tonnes" }, grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
              x: { grid: { display: false }, ticks: { color: "#475569", font: { weight: "600" } } }
            }
          }
        });
      }

      // Chart 2: Fiscal Year Annual Goal vs Achieved
      const fyCtx = document.getElementById("chart-production-fy")?.getContext("2d");
      if (fyCtx && data.fy_comparison) {
        new Chart(fyCtx, {
          type: "bar",
          data: {
            labels: data.fy_comparison.map(x => x.label),
            datasets: [{
              label: "Annual Volume (Lakh Tonnes)",
              data: data.fy_comparison.map(x => x.value_lakh_tonnes),
              backgroundColor: [
                "rgba(14, 165, 233, 0.78)",
                "rgba(37, 99, 235, 0.85)",
                "rgba(5, 150, 105, 0.85)"
              ],
              borderColor: ["#0284c7", "#1d4ed8", "#047857"],
              borderWidth: 1.5,
              borderRadius: 6
            }]
          },
          options: {
            responsive: true,
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  label: ctx => `${ctx.parsed.y.toFixed(2)} Lakh Tonnes`
                }
              }
            },
            scales: {
              y: { beginAtZero: true, max: 25, title: { display: true, text: "Lakh Tonnes" }, grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
              x: { grid: { display: false }, ticks: { color: "#0f172a", font: { weight: "700" } } }
            }
          }
        });
      }

      // Chart 3: Mine-Wise Weekly Goal vs Achieved
      const mineCtx = document.getElementById("chart-production-mines")?.getContext("2d");
      if (mineCtx && data.mine_level_comparison) {
        const mines = data.mine_level_comparison;
        new Chart(mineCtx, {
          type: "bar",
          data: {
            labels: mines.map(m => m.mine_name),
            datasets: [
              {
                label: "Achieved Avg Weekly (Tonnes)",
                data: mines.map(m => Math.round(m.avg_weekly_actual_tonnes)),
                backgroundColor: "rgba(37, 99, 235, 0.82)",
                borderRadius: 4
              },
              {
                label: "Planned Weekly Goal (Tonnes)",
                data: mines.map(m => Math.round(m.avg_weekly_goal_tonnes)),
                backgroundColor: "rgba(217, 119, 6, 0.35)",
                borderColor: "#d97706",
                borderWidth: 1.5,
                borderRadius: 4
              }
            ]
          },
          options: {
            responsive: true,
            plugins: {
              legend: { labels: { color: "#334155", font: { weight: "600", size: 11 } } },
              tooltip: {
                callbacks: {
                  afterBody: (items) => {
                    const m = mines[items[0].dataIndex];
                    return `Avg Shortfall: ${m.avg_shortfall_pct.toFixed(1)}% | Availability: ${m.avg_availability_pct.toFixed(1)}%`;
                  }
                }
              }
            },
            scales: {
              y: { beginAtZero: true, title: { display: true, text: "Tonnes / Week" }, grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
              x: { grid: { display: false }, ticks: { color: "#0f172a", font: { weight: "600" } } }
            }
          }
        });
      }
    });

  // Chart 4: 12-Week Forecast vs Planned Capacity Baseline
  fetch("/api/production/forecast?horizon=12")
    .then(r => r.json())
    .then(data => {
      const fcCtx = document.getElementById("chart-production-forecast")?.getContext("2d");
      if (!fcCtx || !data.forecast) return;

      const labels = data.forecast.map(f => f.week_ending);
      const fc = data.forecast.map(f => f.forecast_tonnes);
      const lower = data.forecast.map(f => f.lower_bound_tonnes);
      const upper = data.forecast.map(f => f.upper_bound_tonnes);
      const base = data.forecast.map(f => f.planned_baseline_tonnes);

      new Chart(fcCtx, {
        type: "line",
        data: {
          labels: labels,
          datasets: [
            {
              label: "Forecast Production (Tonnes)",
              data: fc,
              borderColor: "#2563eb",
              backgroundColor: "rgba(37, 99, 235, 0.15)",
              borderWidth: 2.5,
              tension: 0.2,
              fill: false
            },
            {
              label: "Lower Bound (94%)",
              data: lower,
              borderColor: "rgba(37, 99, 235, 0.35)",
              borderDash: [3, 3],
              pointRadius: 0,
              fill: false
            },
            {
              label: "Upper Bound (106%)",
              data: upper,
              borderColor: "rgba(37, 99, 235, 0.35)",
              borderDash: [3, 3],
              pointRadius: 0,
              fill: "-1",
              backgroundColor: "rgba(37, 99, 235, 0.08)"
            },
            {
              label: "Planned Weekly Goal",
              data: base,
              borderColor: "#dc2626",
              borderDash: [6, 4],
              borderWidth: 2,
              pointRadius: 0,
              fill: false
            }
          ]
        },
        options: {
          responsive: true,
          plugins: { legend: { labels: { color: "#334155", font: { weight: "600", size: 11 } } } },
          scales: {
            y: { beginAtZero: true, title: { display: true, text: "Tonnes / Week" }, grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
            x: { grid: { display: false }, ticks: { color: "#475569" } }
          }
        }
      });
    });
}

// 7. Interactive What-If Scenario Simulator
function initWhatIfSimulator() {
  const btn = document.getElementById("btn-run-scenario");
  const select = document.getElementById("scenario-select");
  const slider = document.getElementById("scenario-magnitude");
  const magLabel = document.getElementById("magnitude-label");

  if (!btn || !select) return;

  slider?.addEventListener("input", () => {
    if (magLabel) magLabel.textContent = `${slider.value}%`;
  });

  const execute = () => {
    const scType = select.value;
    const mag = Number(slider?.value || 25);
    const params = {
      reduction_pct: mag,
      shift_pct: mag,
      rain_increase_pct: mag
    };

    fetch("/api/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_type: scType, parameters: params })
    })
      .then(r => r.json())
      .then(res => {
        document.getElementById("scenario-title").textContent = res.scenario_type.toUpperCase().replace(/_/g, " ");
        document.getElementById("scenario-desc").textContent = res.description;
        document.getElementById("sc-val-prod").textContent = `${res.scenario_production_tonnes.toLocaleString()} t`;
        document.getElementById("sc-val-change").textContent =
          `${res.production_change_pct >= 0 ? '+' : ''}${res.production_change_pct}% (${res.production_change_tonnes > 0 ? '+' : ''}${res.production_change_tonnes.toLocaleString()} t vs baseline)`;
        document.getElementById("sc-val-shortfall").textContent = `${res.scenario_shortfall_pct}%`;
        document.getElementById("sc-val-amt").textContent = `${res.scenario_shortfall_amount_tonnes.toLocaleString()} t below goal`;

        const riskEl = document.getElementById("sc-val-risk");
        riskEl.textContent = res.scenario_risk_level;
        riskEl.style.color =
          res.scenario_risk_level === 'HIGH' ? '#dc2626' : (res.scenario_risk_level === 'MEDIUM' ? '#d97706' : '#059669');

        document.getElementById("sc-val-bounds").textContent =
          `[${res.range_tonnes.lower_bound.toLocaleString()} – ${res.range_tonnes.upper_bound.toLocaleString()}] t`;

        // Render / update Goal vs Baseline vs Scenario Comparison Chart
        const scCtx = document.getElementById("chart-scenario-compare")?.getContext("2d");
        if (scCtx) {
          if (scenarioChart) scenarioChart.destroy();
          scenarioChart = new Chart(scCtx, {
            type: "bar",
            data: {
              labels: ["Planned Weekly Goal", "Current Baseline", "Simulated Scenario Output"],
              datasets: [{
                label: "Weekly Tonnage (Tonnes)",
                data: [res.planned_baseline_tonnes, res.baseline_production_tonnes, res.scenario_production_tonnes],
                backgroundColor: ["rgba(100, 116, 139, 0.55)", "rgba(217, 119, 6, 0.78)", "rgba(37, 99, 235, 0.85)"],
                borderRadius: 6
              }]
            },
            options: {
              indexAxis: "y",
              responsive: true,
              plugins: { legend: { display: false } },
              scales: {
                x: { beginAtZero: true, grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
                y: { grid: { display: false }, ticks: { color: "#0f172a", font: { weight: "700" } } }
              }
            }
          });
        }
      });
  };

  btn.addEventListener("click", execute);
  select.addEventListener("change", execute);
  execute();
}

// 8. Model Explainability Charts
function loadExplainabilityCharts() {
  fetch("/api/model/explainability")
    .then(r => r.json())
    .then(data => {
      const expCtx = document.getElementById("chart-explain-exploration")?.getContext("2d");
      if (expCtx && data.exploration_models) {
        const feats = data.exploration_models.top_features;
        new Chart(expCtx, {
          type: "bar",
          data: {
            labels: feats.map(f => f.feature),
            datasets: [{
              label: "AUC Drop (Skill Loss)",
              data: feats.map(f => f.importance_drop_auc),
              backgroundColor: "rgba(124, 58, 237, 0.78)",
              borderColor: "#7c3aed",
              borderWidth: 1,
              borderRadius: 4
            }]
          },
          options: {
            indexAxis: "y",
            plugins: { legend: { display: false } },
            scales: {
              x: { grid: { color: "#e2e8f0" }, ticks: { color: "#475569" } },
              y: { grid: { display: false }, ticks: { color: "#0f172a", font: { weight: "600" } } }
            }
          }
        });
      }

      const prodCtx = document.getElementById("chart-explain-production")?.getContext("2d");
      if (prodCtx && data.production_models) {
        const drivers = data.production_models.primary_drivers;
        new Chart(prodCtx, {
          type: "doughnut",
          data: {
            labels: drivers.map(d => d.driver),
            datasets: [{
              data: drivers.map(d => d.attribution_pct),
              backgroundColor: ["#dc2626", "#d97706", "#2563eb", "#059669"],
              borderWidth: 2,
              borderColor: "#ffffff"
            }]
          },
          options: {
            plugins: {
              legend: {
                position: "right",
                labels: { color: "#334155", font: { size: 12, weight: "600" } }
              }
            }
          }
        });
      }
    });
}

// 9. Data Sources Table
function loadDataSources() {
  fetch("/api/data-sources")
    .then(r => r.json())
    .then(data => {
      const regBody = document.querySelector("#registry-table tbody");
      if (!regBody || !data.registry) return;

      regBody.innerHTML = data.registry.map(d => `
        <tr>
          <td><code>${d.dataset_id}</code></td>
          <td><strong>${d.dataset_name}</strong></td>
          <td>${d.publisher || d.source}</td>
          <td>${d.spatial_resolution || d.temporal_resolution || 'N/A'}</td>
          <td><span class="badge ${d.data_class === 'REAL' ? 'badge-real' : (d.data_class === 'SIMULATED' ? 'badge-sim' : 'badge-derived')}">${d.data_class}</span></td>
        </tr>
      `).join("");
    });
}
