"""
Export script to bundle the entire CropHealthEngine into a single .pth file.
Run this once to create crop_health_model.pth, then deploy only app.py + the model file.
"""

import torch
import numpy as np
from pathlib import Path

# Import all backend components
from backend.main_service import CropHealthEngine
from backend.utils.config import MODEL_DIR

def export_model(output_path: str = "crop_health_model.pth"):
    """
    Export the complete CropHealthEngine with all submodules and metadata.
    """
    print("[EXPORT] Initializing CropHealthEngine...")
    engine = CropHealthEngine(timesteps=12, forecast_horizon=6, num_zones=4)
    
    # Package everything needed for inference
    model_package = {
        # Model state dicts
        'encoder_state': engine.encoder.state_dict(),
        'stress_gen_state': engine.stress_gen.state_dict(),
        'forecaster_state': engine.forecaster.state_dict(),
        'policy_state': engine.policy.state_dict(),
        
        # Configuration
        'config': {
            'timesteps': engine.timesteps,
            'forecast_horizon': engine.forecast_horizon,
            'num_zones': engine.num_zones,
            'input_dim': 4 + 4 + 14 + 8,  # satellite + weather + static + regional
        },
        
        # Model architecture info
        'architecture': {
            'encoder': {
                'class': 'SimplePerceiverIO',
                'input_dim': 4 + 4 + 14 + 8,
                'latent_dim': 256,
                'num_latents': 128,
                'num_layers': 4,
            },
            'stress_gen': {
                'class': 'StressMapGenerator',
                'in_channels': 4,
                'base_channels': 32,
            },
            'forecaster': {
                'class': 'SimpleTemporalForecaster',
                'input_dim': 4,
                'hidden_dim': 128,
                'horizon': 6,
            },
            'policy': {
                'class': 'SimpleIrrigationPolicy',
                'state_dim': 256,
                'hidden_dim': 256,
                'num_actions': 6,
            },
        },
        
        # Action definitions
        'actions': [
            "Maintain current irrigation & fertilization regime.",
            "Increase irrigation slightly in high-stress zones.",
            "Decrease irrigation slightly to avoid waterlogging.",
            "Apply nitrogen-focused fertilization to low-vigor areas.",
            "Apply targeted pest/disease control in critical zones.",
            "Schedule in-field scouting to validate remote sensing signals.",
        ],
        
        # Metadata
        'version': '1.0',
        'export_date': str(np.datetime64('now')),
    }
    
    # Save to file
    output_file = Path(output_path)
    torch.save(model_package, output_file)
    
    print(f"[EXPORT] Model package saved to: {output_file}")
    print(f"[EXPORT] File size: {output_file.stat().st_size / (1024*1024):.2f} MB")
    print("[EXPORT] Package contents:")
    print(f"  - Encoder parameters: {sum(p.numel() for p in engine.encoder.parameters()):,}")
    print(f"  - Stress Generator parameters: {sum(p.numel() for p in engine.stress_gen.parameters()):,}")
    print(f"  - Forecaster parameters: {sum(p.numel() for p in engine.forecaster.parameters()):,}")
    print(f"  - Policy parameters: {sum(p.numel() for p in engine.policy.parameters()):,}")
    print(f"  - Total parameters: {sum(p.numel() for p in engine.encoder.parameters()) + sum(p.numel() for p in engine.stress_gen.parameters()) + sum(p.numel() for p in engine.forecaster.parameters()) + sum(p.numel() for p in engine.policy.parameters()):,}")
    
    return output_file

if __name__ == "__main__":
    export_model("crop_health_model.pth")
    print("\n[EXPORT] Export complete! You can now deploy with:")
    print("  1. app_standalone.py")
    print("  2. crop_health_model.pth")
    print("  3. templates/ folder")
    print("  4. static/ folder")