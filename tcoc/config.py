"""Hyperparameters for TCOC (manuscript Table "Hyperparameters ... pretraining").

Values marked [paper] come from the manuscript. Values marked [convention]
are not specified by the paper and follow common practice (see
docs/decisions in project memory / README).
"""

from dataclasses import dataclass


@dataclass
class TCOCConfig:
    # --- representation sizes ---
    d_trk: int = 16  # [paper] binary canonical-code bits
    d_st: int = 128  # [convention] state-code dimension (SAVi-style slot size)
    head_hidden: int = 2048  # [convention] hidden width of 2-layer GELU projection MLPs
    rms_eps: float = 1e-6  # [convention]

    # --- input / decoder resolution ---
    crop_size: int = 224  # [paper]
    state_size: int = 224  # [paper]
    dec_size: int = 64  # [convention] decoder output resolution (targets are resized)
    dec_broadcast: int = 8  # [convention] Slot-Attention broadcast grid
    dec_channels: int = 64  # [convention]

    # --- canonical branch ---
    views_per_track: int = 2  # [paper]
    frames_per_view: int = 4  # [paper]
    tau_s: float = 0.1  # [paper] quality temperature
    tau_e: float = 0.01  # [paper] entropy temperature
    delta: float = 0.1  # [paper] stability margin
    dino_trainable_blocks: int = 2  # [paper]

    # --- reconstruction / factorization ---
    lambda_alpha: float = 1.0  # [paper]
    tau_can: float = 0.5  # [paper]
    tau_st: float = 0.5  # [paper]
    gamma_can: float = 0.2  # [paper]
    gamma_st: float = 0.2  # [paper]
    lambda_st: float = 1.0  # [paper]

    # --- objective weights ---
    lambda_fact: float = 0.5  # [paper]
    lambda_stab: float = 0.5  # [paper]
    lambda_ent_start: float = 0.3  # [paper]
    lambda_ent_end: float = 0.1  # [paper]
    lambda_ent_steps: int = 2000  # [paper]

    def lambda_ent(self, step: int) -> float:
        """Eq. (app-entropy-schedule): linear 0.3 -> 0.1 over the first 2K steps."""
        frac = min(step, self.lambda_ent_steps) / self.lambda_ent_steps
        return self.lambda_ent_start - (self.lambda_ent_start - self.lambda_ent_end) * frac
