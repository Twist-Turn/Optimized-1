"""
Standalone Flask app that loads from a pre-trained model file.
No backend dependencies needed - just this file + crop_health_model.pth

Deploy with:
  - app_standalone.py
  - crop_health_model.pth
  - templates/
  - static/
"""

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify

# ============================================================================
# Model Architecture Definitions (copied from backend)
# ============================================================================

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, queries, keys, values):
        attn_out, _ = self.attn(queries, keys, values)
        x = self.ln1(queries + attn_out)
        ff_out = self.ff(x)
        x = self.ln2(x + ff_out)
        return x


class SimplePerceiverIO(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 256, num_latents: int = 128, num_layers: int = 4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim))
        self.input_proj = nn.Linear(input_dim, latent_dim)
        self.cross = CrossAttentionBlock(latent_dim, num_heads=8)
        self.latent_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim, nhead=8, dim_feedforward=latent_dim * 4,
                batch_first=True, activation="gelu",
            ) for _ in range(num_layers)
        ])
        self.output_head = nn.Linear(latent_dim, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)
        inp = self.input_proj(x)
        latents = self.cross(latents, inp, inp)
        for layer in self.latent_layers:
            latents = layer(latents)
        pooled = latents.mean(dim=1)
        return self.output_head(pooled)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.conv(x)


class StressMapGenerator(nn.Module):
    def __init__(self, in_channels: int = 4, base_channels: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.down = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        d1 = self.down(e1)
        e2 = self.enc2(d1)
        d2 = self.down(e2)
        e3 = self.enc3(d2)
        d3 = self.down(e3)
        b = self.bottleneck(d3)
        u3 = self.up3(b)
        c3 = torch.cat([u3, e3], dim=1)
        d3 = self.dec3(c3)
        u2 = self.up2(d3)
        c2 = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(c2)
        u1 = self.up1(d2)
        c1 = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(c1)
        out = torch.sigmoid(self.out(d1))
        return out


class SimpleTemporalForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, horizon: int = 6):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=3, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last)


class SimpleIrrigationPolicy(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256, num_actions: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = F.gelu(self.fc1(state))
        x = F.gelu(self.fc2(x))
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        return policy_logits, value


# ============================================================================
# Data Generation (copied from backend)
# ============================================================================

@dataclass
class FieldContext:
    field_id: str
    lat: float
    lon: float


def _seasonal_pattern(t: int, period: int = 12) -> float:
    return 0.5 + 0.4 * np.sin(2 * np.pi * t / period)


def load_satellite_patch(field: FieldContext, timesteps: int = 12) -> np.ndarray:
    H, W, C = 64, 64, 4
    base = np.zeros((timesteps, H, W, C), dtype="float32")
    for t in range(timesteps):
        season = _seasonal_pattern(t, period=timesteps)
        noise = 0.05 * np.random.randn(H, W, C).astype("float32")
        ndvi = season + noise[..., 0]
        evi = season * 0.95 + noise[..., 1]
        savi = season * 0.9 + noise[..., 2]
        msavi = season * 0.92 + noise[..., 3]
        base[t, ..., 0] = ndvi
        base[t, ..., 1] = evi
        base[t, ..., 2] = savi
        base[t, ..., 3] = msavi
    cx, cy = H // 2, W // 2
    r = H // 6
    y, x = np.ogrid[:H, :W]
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
    base[-1, mask, 0] *= 0.5
    base[-1, mask, 1:] *= 0.7
    base = np.clip(base, 0.0, 1.0)
    return base


def load_weather_series(field: FieldContext, timesteps: int = 12) -> np.ndarray:
    t = np.arange(timesteps)
    temp = 25 + 7 * np.sin(2 * np.pi * t / timesteps) + np.random.randn(timesteps)
    precip = np.maximum(0, np.random.gamma(shape=2.0, scale=3.0, size=timesteps))
    humidity = 60 + 15 * np.sin(2 * np.pi * (t + 3) / timesteps) + 5 * np.random.randn(timesteps)
    wind = 2 + np.abs(np.random.randn(timesteps))
    series = np.stack([
        (temp - 10) / 25.0,
        precip / 20.0,
        humidity / 100.0,
        wind / 10.0,
    ], axis=1).astype("float32")
    return series


def load_static_features(field: FieldContext) -> np.ndarray:
    elevation = np.random.uniform(0, 1)
    slope = np.random.uniform(0, 1)
    aspect = np.random.uniform(0, 1)
    curvature = np.random.uniform(0, 1)
    soil_type = np.zeros(5, dtype="float32")
    soil_type[np.random.randint(0, 5)] = 1.0
    irrigation = np.random.uniform(0, 1)
    misc = np.random.rand(4).astype("float32")
    vec = np.concatenate([[elevation, slope, aspect, curvature], soil_type, [irrigation], misc])
    return vec.astype("float32")


def load_regional_stats(field: FieldContext) -> np.ndarray:
    return np.random.rand(8).astype("float32")


def load_all_inputs(field: FieldContext, timesteps: int = 12) -> Dict[str, Any]:
    return {
        "satellite": load_satellite_patch(field, timesteps),
        "weather": load_weather_series(field, timesteps),
        "static": load_static_features(field),
        "regional": load_regional_stats(field),
    }


# ============================================================================
# Standalone Engine with Model Loading
# ============================================================================

class StandaloneCropHealthEngine:
    def __init__(self, model_path: str = "crop_health_model.pth", device: str = "cpu"):
        self.device = device
        print(f"[INIT] Loading model from {model_path}...")
        
        # Load model package
        package = torch.load(model_path, map_location=device)
        self.config = package['config']
        self.actions = package['actions']
        
        # Initialize models
        self.encoder = SimplePerceiverIO(
            input_dim=self.config['input_dim'],
            latent_dim=256,
            num_latents=128,
            num_layers=4,
        ).to(device)
        
        self.stress_gen = StressMapGenerator(
            in_channels=4,
            base_channels=32,
        ).to(device)
        
        self.forecaster = SimpleTemporalForecaster(
            input_dim=4,
            hidden_dim=128,
            horizon=self.config['forecast_horizon'],
        ).to(device)
        
        self.policy = SimpleIrrigationPolicy(
            state_dim=256,
            hidden_dim=256,
            num_actions=6,
        ).to(device)
        
        # Load weights
        self.encoder.load_state_dict(package['encoder_state'])
        self.stress_gen.load_state_dict(package['stress_gen_state'])
        self.forecaster.load_state_dict(package['forecaster_state'])
        self.policy.load_state_dict(package['policy_state'])
        
        # Set to eval mode
        self.encoder.eval()
        self.stress_gen.eval()
        self.forecaster.eval()
        self.policy.eval()
        
        self.timesteps = self.config['timesteps']
        self.forecast_horizon = self.config['forecast_horizon']
        self.num_zones = self.config['num_zones']
        
        print(f"[INIT] Model loaded successfully (version {package.get('version', 'unknown')})")

    def _prepare_tokens(self, inputs: Dict[str, Any]) -> torch.Tensor:
        sat = inputs["satellite"]
        weather = inputs["weather"]
        static = inputs["static"]
        regional = inputs["regional"]
        T, H, W, C = sat.shape
        sat_flat = sat.reshape(T, H * W, C)
        tokens = []
        for t in range(T):
            s_t = sat_flat[t]
            w_t = np.repeat(weather[t][None, :], H * W, axis=0)
            st = np.repeat(static[None, :], H * W, axis=0)
            reg = np.repeat(regional[None, :], H * W, axis=0)
            tok = np.concatenate([s_t, w_t, st, reg], axis=1)
            tokens.append(tok)
        tokens = np.stack(tokens, axis=0)
        tokens = tokens.reshape(1, -1, tokens.shape[-1])
        return torch.from_numpy(tokens).float().to(self.device)

    def _prepare_stress_input(self, inputs: Dict[str, Any]) -> torch.Tensor:
        sat = inputs["satellite"]
        last = sat[-1]
        img = np.transpose(last, (2, 0, 1))
        img = img[None, ...]
        return torch.from_numpy(img).float().to(self.device)

    def _prepare_forecast_input(self, inputs: Dict[str, Any]) -> torch.Tensor:
        sat = inputs["satellite"]
        T = sat.shape[0]
        series = []
        for t in range(T):
            frame = sat[t]
            mean_vals = frame.reshape(-1, frame.shape[-1]).mean(axis=0)
            series.append(mean_vals)
        series = np.stack(series, axis=0)
        return torch.from_numpy(series[None, ...]).float().to(self.device)

    def _segment_zones(self, stress_map: np.ndarray, num_zones: int) -> Dict[str, Any]:
        H, W = stress_map.shape
        ys, xs = np.mgrid[0:H, 0:W]
        features = np.stack([
            xs.flatten() / W,
            ys.flatten() / H,
            stress_map.flatten(),
        ], axis=1)
        kmeans = KMeans(n_clusters=num_zones, n_init=5, random_state=42)
        labels = kmeans.fit_predict(features)
        labels_img = labels.reshape(H, W)
        zone_stats = []
        for z in range(num_zones):
            mask = labels_img == z
            if mask.sum() == 0:
                mean_stress = float("nan")
            else:
                mean_stress = float(stress_map[mask].mean())
            zone_stats.append({
                "zone_id": int(z),
                "mean_stress": mean_stress,
                "area_fraction": float(mask.mean()),
            })
        return {
            "labels": labels_img.tolist(),
            "zone_stats": zone_stats,
        }

    def _infer_stress_causes(self, inputs: Dict[str, Any], stress_map: np.ndarray) -> List[str]:
        weather = inputs["weather"]
        recent_temp = weather[-3:, 0].mean()
        recent_precip = weather[-3:, 1].mean()
        recent_humidity = weather[-3:, 2].mean()
        mean_stress = float(stress_map.mean())
        explanations = []
        
        if mean_stress < 0.4:
            explanations.append("Overall vegetation appears healthy with limited visible stress.")
            return explanations
        
        temp_c = recent_temp * 25 + 10
        precip_mm = recent_precip * 20
        humidity_pct = recent_humidity * 100
        
        if precip_mm < 3 and temp_c > 30:
            explanations.append(
                "Low recent rainfall combined with high temperature suggests potential **water stress**."
            )
        if precip_mm > 10 and humidity_pct > 70:
            explanations.append(
                "High rainfall and humidity may create conditions for **disease pressure** (fungal or bacterial)."
            )
        static = inputs["static"]
        irrigation = float(static[4 + 5])
        if irrigation < 0.3 and mean_stress > 0.6:
            explanations.append("Limited irrigation coverage with elevated stress hints at **under-irrigation**.")
        if irrigation > 0.7 and mean_stress > 0.6 and precip_mm > 5:
            explanations.append("High irrigation and rainfall with high stress may indicate **waterlogging**.")
        
        if not explanations:
            explanations.append(
                "Stress pattern is ambiguous from remote signals alone; field scouting is recommended to confirm nutrient or pest issues."
            )
        return explanations

    def run_field(self, field_id: str, lat: float, lon: float) -> Dict[str, Any]:
        field = FieldContext(field_id=field_id, lat=lat, lon=lon)
        inputs = load_all_inputs(field, timesteps=self.timesteps)
        
        tokens = self._prepare_tokens(inputs)
        with torch.no_grad():
            enc = self.encoder(tokens)
        
        stress_in = self._prepare_stress_input(inputs)
        with torch.no_grad():
            stress_map = self.stress_gen(stress_in)
        stress_np = stress_map.detach().cpu().numpy()[0, 0]
        
        forecast_in = self._prepare_forecast_input(inputs)
        with torch.no_grad():
            forecast = self.forecaster(forecast_in)
        forecast_np = forecast.detach().cpu().numpy()[0]
        
        with torch.no_grad():
            policy_logits, value = self.policy(enc)
            probs = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()[0]
            value_scalar = float(value.detach().cpu().numpy()[0, 0])
        
        best_action_idx = int(probs.argmax())
        best_action = self.actions[best_action_idx]
        
        mean_stress = float(stress_np.mean())
        max_stress = float(stress_np.max())
        alerts: List[str] = []
        if max_stress > 0.85:
            alerts.append("Critical stress detected in localized hotspots.")
        if mean_stress > 0.6:
            alerts.append("Overall field stress elevated; inspect for water or nutrient issues.")
        if mean_stress < 0.3:
            alerts.append("Field appears generally healthy.")
        if not alerts:
            alerts.append("Mild stress detected; continue monitoring.")
        
        zones = self._segment_zones(stress_np, num_zones=self.num_zones)
        causes = self._infer_stress_causes(inputs, stress_np)
        
        result = {
            "encoded_state": enc.detach().cpu().numpy()[0].tolist(),
            "stress_map": stress_np.tolist(),
            "forecast_indices": forecast_np.tolist(),
            "policy_probs": probs.tolist(),
            "policy_value": value_scalar,
            "best_action": best_action,
            "alerts": alerts,
            "zones": zones,
            "stress_causes": causes,
            "summary": {
                "mean_stress": mean_stress,
                "max_stress": max_stress,
                "health_score": float(1.0 - mean_stress),
            },
        }
        return result


# ============================================================================
# Flask Application
# ============================================================================

app = Flask(__name__)

# Setup directories
PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_GEN_DIR = PROJECT_ROOT / "static" / "generated"
STATIC_GEN_DIR.mkdir(parents=True, exist_ok=True)

# Load engine
try:
    MODEL_PATH = PROJECT_ROOT / "crop_health_model.pth"
    engine = StandaloneCropHealthEngine(str(MODEL_PATH), device="cpu")
    print("[INIT] StandaloneCropHealthEngine initialized successfully")
except Exception as e:
    import traceback
    print("[INIT] Error initializing engine:", e)
    traceback.print_exc()
    engine = None


def _save_heatmap(stress_map: np.ndarray, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(stress_map, cmap="RdYlGn_r")
    fig.colorbar(im, ax=ax, label="Stress level")
    ax.set_title("Field Vegetation Stress")
    ax.axis("off")
    path = STATIC_GEN_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f"generated/{filename}"


def _save_forecast(forecast: np.ndarray, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(range(1, len(forecast) + 1), forecast, marker="o")
    ax.set_xlabel("Future timestep")
    ax.set_ylabel("Health index (normalized)")
    ax.set_title("Forecasted Crop Health Trend")
    ax.grid(True)
    path = STATIC_GEN_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f"generated/{filename}"


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    import traceback
    try:
        field_id = request.form.get("field_id", "field-001")
        lat = float(request.form.get("lat", "10.0"))
        lon = float(request.form.get("lon", "77.0"))
        notes = request.form.get("notes", "")
        
        if engine is None:
            return "Server error: engine not loaded.", 500
        
        print(f"[ANALYZE] field_id={field_id}, lat={lat}, lon={lon}", flush=True)
        result = engine.run_field(field_id, lat, lon)
        
        stress = np.array(result["stress_map"])
        forecast = np.array(result["forecast_indices"])
        
        run_id = uuid.uuid4().hex[:8]
        heatmap_file = f"stress_{run_id}.png"
        forecast_file = f"forecast_{run_id}.png"
        
        heatmap_path = _save_heatmap(stress, heatmap_file)
        forecast_path = _save_forecast(forecast, forecast_file)
        
        context = {
            "field_id": field_id,
            "lat": lat,
            "lon": lon,
            "notes": notes,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "heatmap_path": heatmap_path,
            "forecast_path": forecast_path,
            "summary": result["summary"],
            "best_action": result["best_action"],
            "alerts": result["alerts"],
            "policy_probs": result["policy_probs"],
            "policy_value": result["policy_value"],
            "zones": result["zones"],
            "stress_causes": result["stress_causes"],
        }
        
        print("[ANALYZE] success, rendering results.html", flush=True)
        return render_template("results.html", **context)
    
    except Exception as e:
        print("[ANALYZE] ERROR:", e, flush=True)
        traceback.print_exc()
        return "Internal server error while analyzing field.", 500


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    import traceback
    try:
        data = request.json or {}
        field_id = data.get("field_id", "field-001")
        lat = float(data.get("lat", 10.0))
        lon = float(data.get("lon", 77.0))
        
        if engine is None:
            return jsonify({"error": "Engine not loaded"}), 500
        
        print(f"[API] analyze field_id={field_id}, lat={lat}, lon={lon}", flush=True)
        result = engine.run_field(field_id, lat, lon)
        return jsonify(result)
    
    except Exception as e:
        print("[API] ERROR:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": "Internal error"}), 500


if __name__ == "__main__":
    app.run(debug=True)