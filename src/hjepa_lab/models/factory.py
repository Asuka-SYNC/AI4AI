"""Build models from YAML config sections."""
from __future__ import annotations

from typing import Any, Dict, Optional

from hjepa_lab.config import cfg_value
from hjepa_lab.models.encoder import LatentEncoder, build_encoder
from hjepa_lab.models.gate import MetacognitiveGate
from hjepa_lab.models.hierarchy import HierarchicalJEPA
from hjepa_lab.models.idm import IDMJEPA, InverseDynamicsModel
from hjepa_lab.models.jepa import JEPAWorldModel
from hjepa_lab.models.policy import GoalPolicy
from hjepa_lab.models.predictor import ActionEncoder, build_predictor
from hjepa_lab.models.token_controller import TokenController


def _model_cfg(cfg: Any, section: str = "model") -> Any:
    return cfg.get(section, cfg) if isinstance(cfg, dict) else cfg


def build_jepa(
    cfg: Any,
    action_dim: int = 2,
    image_size: int = 48,
    use_actions: bool = True,
    with_idm: bool = False,
    latent_input_dim: Optional[int] = None,
    latent_output_dim: Optional[int] = None,
    model_section: str = "model",
    proprio_dim: Optional[int] = None,
) -> JEPAWorldModel:
    mc = _model_cfg(cfg, model_section)
    image_cfg = mc.get("image_size", image_size)
    embed_dim = int(mc.get("embed_dim", 128))
    action_emb_dim = int(mc.get("action_emb_dim", 64))
    if latent_input_dim is not None:
        encoder = LatentEncoder(
            input_dim=int(latent_input_dim),
            output_dim=int(latent_output_dim or embed_dim),
            hidden_dim=int(mc.get("latent_hidden_dim", 256)),
        )
        latent_dim = int(latent_output_dim or embed_dim)
    else:
        encoder = build_encoder(mc.get("encoder", {}), image_size=int(image_cfg), embed_dim=embed_dim)
        latent_dim = embed_dim
    if use_actions:
        action_encoder = ActionEncoder(
            input_dim=int(action_dim),
            emb_dim=action_emb_dim,
            hidden_dim=int(mc.get("action_hidden_dim", 128)),
        )
    else:
        action_encoder = None
    predictor = build_predictor(
        mc.get("predictor", {}),
        latent_dim=latent_dim,
        action_emb_dim=action_emb_dim,
        max_len=int(cfg_value(mc, "predictor.max_len", 128)),
    )
    common = dict(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        use_actions=use_actions,
        action_dim=int(action_dim),
        ema_decay=float(mc.get("ema_decay", 0.995)),
        vicreg_weight=float(mc.get("vicreg_weight", 0.05)),
        cov_weight=float(mc.get("cov_weight", 0.04)),
        state_dim=int(mc.get("state_dim", 0)),
        aux_state_weight=float(mc.get("aux_state_weight", 0.0)),
        state_hidden_dim=int(mc.get("state_hidden_dim", 256)),
        use_ema_target=bool(mc.get("use_ema_target", False)),
        rollout_n=int(mc.get("rollout_n", 0)),
        rollout_weight=float(mc.get("rollout_weight", 0.5)),
        state_scale=mc.get("state_scale", None),
        proprio_dim=int(mc.get("proprio_dim", 0) if proprio_dim is None else proprio_dim),
        proprio_hidden_dim=int(mc.get("proprio_hidden_dim", 64)),
    )
    if with_idm:
        idm = InverseDynamicsModel(
            latent_dim=latent_dim,
            code_dim=int(action_dim),
            hidden_dim=int(mc.get("idm_hidden_dim", 256)),
        )
        return IDMJEPA(
            **common,
            idm=idm,
            idm_loss_weight=float(mc.get("idm_loss_weight", 1.0)),
            detach_idm_inputs=bool(mc.get("detach_idm_inputs", False)),
        )
    return JEPAWorldModel(**common)


def build_hierarchy(cfg: Any, action_dim: int = 2, image_size: int = 48) -> HierarchicalJEPA:
    mc = cfg.get("model", cfg)
    stride = int(cfg_value(cfg, "hierarchy.stride", 4))
    embed_dim = int(mc.get("embed_dim", 128))
    level1 = build_jepa(cfg, action_dim=action_dim, image_size=image_size, use_actions=True, with_idm=False)
    level2 = build_jepa(
        cfg,
        action_dim=stride * action_dim,
        image_size=image_size,
        use_actions=True,
        with_idm=False,
        latent_input_dim=embed_dim,
        latent_output_dim=int(cfg_value(cfg, "hierarchy.level2_embed_dim", embed_dim)),
        proprio_dim=0,
    )
    return HierarchicalJEPA(
        level1=level1,
        level2=level2,
        stride=stride,
        level2_loss_weight=float(cfg_value(cfg, "hierarchy.level2_loss_weight", 1.0)),
    )


def build_policy(cfg: Any, current_dim: int, goal_dim: int, action_dim: int = 2, horizon: int = 4) -> GoalPolicy:
    pc = cfg.get("policy", {})
    return GoalPolicy(
        current_dim=current_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        horizon=horizon,
        hidden_dim=int(pc.get("hidden_dim", 256)),
        n_layers=int(pc.get("n_layers", 3)),
        dropout=float(pc.get("dropout", 0.0)),
    )


def build_token_controller(cfg: Any, codebook_size: int, n_tokens: int = 4) -> TokenController:
    tc = cfg.get("token_controller", {})
    return TokenController(
        codebook_size=codebook_size,
        n_tokens=n_tokens,
        d_model=int(tc.get("d_model", 128)),
        n_layers=int(tc.get("n_layers", 2)),
        n_heads=int(tc.get("n_heads", 4)),
        max_len=int(tc.get("max_len", 64)),
        dropout=float(tc.get("dropout", 0.0)),
    )


def build_gate(cfg: Any, feature_dim: int) -> MetacognitiveGate:
    gc = cfg.get("gate", {})
    return MetacognitiveGate(
        feature_dim=feature_dim,
        hidden_dim=int(gc.get("hidden_dim", 128)),
        n_layers=int(gc.get("n_layers", 2)),
        dropout=float(gc.get("dropout", 0.0)),
    )
