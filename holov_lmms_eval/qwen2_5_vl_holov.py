from __future__ import annotations

from .paths import add_repo_root_to_syspath
from .qwen_loader import load_holov_qwen_class


def _install_holov_qwen_class(repo_root):
    repo_root = add_repo_root_to_syspath(repo_root)
    holov_cls = load_holov_qwen_class(repo_root)

    import transformers
    import lmms_eval.models.simple.qwen2_5_vl as qwen_module

    transformers.Qwen2_5_VLForConditionalGeneration = holov_cls
    qwen_module.Qwen2_5_VLForConditionalGeneration = holov_cls
    return repo_root


from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL


class Qwen2_5_VLHoloV(Qwen2_5_VL):
    def __init__(
        self,
        keep_rate: float = 0.333,
        keep_tokens: int | None = None,
        repo_root: str | None = None,
        num_patches: int | None = None,
        holov_mode: str = "original",
        prune_method: str = "HoloV",
        attn_implementation: str | None = "eager",
        argh_lite_k_edges: int = 2,
        argh_lite_window_size: int = 16,
        argh_lite_sampling_mode: str = "topk",
        argh_lite_alpha_diversity: float = 0.10,
        argh_lite_core_ratio: float = 0.0,
        argh_lite_candidate_pool: int = 0,
        argh_lite_seed: int = 0,
        argh_lite2_lambda_route: float = 0.05,
        argh_lite2_mu_diversity: float = 0.0,
        argh_lite2_core_ratio: float = 0.80,
        argh_lite2_candidate_multiplier: float = 2,
        argh_lite2_window_size: int = 16,
        argh_lite2_seed: int = 0,
        argh_lite3_lambda_flow: float = 0.01,
        argh_lite3_replace_budget: int = -1,
        argh_lite3_candidate_multiplier: float = 2,
        argh_lite3_window_size: int = 16,
        argh_lite3_flow_clip: float = 0.05,
        sdhg_alpha: float = 0.65,
        sdhg_local_window: int = 3,
        sdhg_global_anchor_count: int = 0,
        sdhg_uniform_anchor_ratio: float = 0.05,
        sdhg_temperature: float = 0.10,
        t2vp_lambda_lap: float = 0.35,
        t2vp_alpha_grad: float = 0.50,
        t2vp_energy_weight: float = 0.15,
        t2vp_anchor_ratio: float = 0.05,
        otbp_num_anchors: int = 8,
        otbp_sinkhorn_iters: int = 3,
        otbp_epsilon: float = 0.07,
        otbp_alpha_transport: float = 0.55,
        otbp_beta_query: float = 0.25,
        otbp_gamma_diversity: float = 0.20,
        ac2tp_anchor_ratio: float = 0.10,
        ac2tp_alpha: float = 0.50,
        ac2tp_beta: float = 0.30,
        ac2tp_gamma: float = 0.20,
        ac2tp_lambda_lap: float = 0.40,
        ac2tp_lr: float = 0.10,
        **kwargs,
    ) -> None:
        resolved_repo_root = _install_holov_qwen_class(repo_root)
        self.holov_keep_rate = float(keep_rate)
        self.holov_keep_tokens = keep_tokens
        self.holov_num_patches = num_patches
        self.holov_mode = str(holov_mode)
        super().__init__(attn_implementation=attn_implementation, **kwargs)
        self.model.config.prune_rate = self.holov_keep_rate
        holov_mode_key = self.holov_mode.lower()
        if holov_mode_key in {"argh_lite3", "argh_lite3_holov"}:
            resolved_prune_method = "argh_lite3"
        elif holov_mode_key in {"argh_lite2", "argh_lite2_holov"}:
            resolved_prune_method = "argh_lite2"
        elif holov_mode_key in {"argh_lite", "argh_lite_holov"}:
            resolved_prune_method = "argh_lite"
        elif holov_mode_key in {"sdhg", "sdhg_holov"}:
            resolved_prune_method = "sdhg"
        elif holov_mode_key in {"t2vp", "t2vp_holov"}:
            resolved_prune_method = "t2vp"
        elif holov_mode_key in {"otbp", "otbp_holov"}:
            resolved_prune_method = "otbp"
        elif holov_mode_key in {"ac2tp", "ac2tp_holov"}:
            resolved_prune_method = "ac2tp"
        elif holov_mode_key in {"none", "no_prune", "base_unpruned", "vanilla"}:
            resolved_prune_method = "none"
        else:
            resolved_prune_method = prune_method
        self.model.config.prune_method = resolved_prune_method
        self.model.config.holov_mode = self.holov_mode
        if self.holov_keep_tokens is not None:
            self.model.config.holov_keep_tokens = int(self.holov_keep_tokens)
        if self.holov_num_patches is not None:
            self.model.config.holov_num_patches = int(self.holov_num_patches)
        self.model.config.argh_lite_k_edges = int(argh_lite_k_edges)
        self.model.config.argh_lite_window_size = int(argh_lite_window_size)
        self.model.config.argh_lite_sampling_mode = str(argh_lite_sampling_mode)
        self.model.config.argh_lite_alpha_diversity = float(argh_lite_alpha_diversity)
        self.model.config.argh_lite_core_ratio = float(argh_lite_core_ratio)
        self.model.config.argh_lite_candidate_pool = int(argh_lite_candidate_pool)
        self.model.config.argh_lite_seed = int(argh_lite_seed)
        self.model.config.argh_lite2_lambda_route = float(argh_lite2_lambda_route)
        self.model.config.argh_lite2_mu_diversity = float(argh_lite2_mu_diversity)
        self.model.config.argh_lite2_core_ratio = float(argh_lite2_core_ratio)
        self.model.config.argh_lite2_candidate_multiplier = float(argh_lite2_candidate_multiplier)
        self.model.config.argh_lite2_window_size = int(argh_lite2_window_size)
        self.model.config.argh_lite2_seed = int(argh_lite2_seed)
        self.model.config.argh_lite3_lambda_flow = float(argh_lite3_lambda_flow)
        self.model.config.argh_lite3_replace_budget = int(argh_lite3_replace_budget)
        self.model.config.argh_lite3_candidate_multiplier = float(argh_lite3_candidate_multiplier)
        self.model.config.argh_lite3_window_size = int(argh_lite3_window_size)
        self.model.config.argh_lite3_flow_clip = float(argh_lite3_flow_clip)
        self.model.config.sdhg_alpha = float(sdhg_alpha)
        self.model.config.sdhg_local_window = int(sdhg_local_window)
        self.model.config.sdhg_global_anchor_count = int(sdhg_global_anchor_count)
        self.model.config.sdhg_uniform_anchor_ratio = float(sdhg_uniform_anchor_ratio)
        self.model.config.sdhg_temperature = float(sdhg_temperature)
        self.model.config.t2vp_lambda_lap = float(t2vp_lambda_lap)
        self.model.config.t2vp_alpha_grad = float(t2vp_alpha_grad)
        self.model.config.t2vp_energy_weight = float(t2vp_energy_weight)
        self.model.config.t2vp_anchor_ratio = float(t2vp_anchor_ratio)
        self.model.config.otbp_num_anchors = int(otbp_num_anchors)
        self.model.config.otbp_sinkhorn_iters = int(otbp_sinkhorn_iters)
        self.model.config.otbp_epsilon = float(otbp_epsilon)
        self.model.config.otbp_alpha_transport = float(otbp_alpha_transport)
        self.model.config.otbp_beta_query = float(otbp_beta_query)
        self.model.config.otbp_gamma_diversity = float(otbp_gamma_diversity)
        self.model.config.ac2tp_anchor_ratio = float(ac2tp_anchor_ratio)
        self.model.config.ac2tp_alpha = float(ac2tp_alpha)
        self.model.config.ac2tp_beta = float(ac2tp_beta)
        self.model.config.ac2tp_gamma = float(ac2tp_gamma)
        self.model.config.ac2tp_lambda_lap = float(ac2tp_lambda_lap)
        self.model.config.ac2tp_lr = float(ac2tp_lr)
        print(
            "[HoloV] model=qwen2_5_vl_holov "
            f"pretrained={kwargs.get('pretrained', 'Qwen/Qwen2.5-VL-3B-Instruct')} "
            f"repo_root={resolved_repo_root} keep_rate={self.holov_keep_rate} "
            f"keep_tokens={self.holov_keep_tokens} holov_mode={self.holov_mode} "
            f"prune_method={self.model.config.prune_method} attn_implementation={attn_implementation} "
            f"argh_lite_k_edges={argh_lite_k_edges} argh_lite_window_size={argh_lite_window_size} "
            f"argh_lite_sampling_mode={argh_lite_sampling_mode} "
            f"argh_lite_alpha_diversity={argh_lite_alpha_diversity} "
            f"argh_lite_core_ratio={argh_lite_core_ratio} "
            f"argh_lite_candidate_pool={argh_lite_candidate_pool} argh_lite_seed={argh_lite_seed} "
            f"argh_lite2_lambda_route={argh_lite2_lambda_route} argh_lite2_mu_diversity={argh_lite2_mu_diversity} "
            f"argh_lite2_core_ratio={argh_lite2_core_ratio} argh_lite2_candidate_multiplier={argh_lite2_candidate_multiplier} "
            f"argh_lite2_window_size={argh_lite2_window_size} argh_lite2_seed={argh_lite2_seed} "
            f"argh_lite3_lambda_flow={argh_lite3_lambda_flow} argh_lite3_replace_budget={argh_lite3_replace_budget} "
            f"argh_lite3_candidate_multiplier={argh_lite3_candidate_multiplier} "
            f"argh_lite3_window_size={argh_lite3_window_size} argh_lite3_flow_clip={argh_lite3_flow_clip} "
            f"sdhg_alpha={sdhg_alpha} sdhg_local_window={sdhg_local_window} "
            f"sdhg_global_anchor_count={sdhg_global_anchor_count} "
            f"sdhg_uniform_anchor_ratio={sdhg_uniform_anchor_ratio} sdhg_temperature={sdhg_temperature} "
            f"t2vp_lambda_lap={t2vp_lambda_lap} t2vp_alpha_grad={t2vp_alpha_grad} "
            f"t2vp_energy_weight={t2vp_energy_weight} t2vp_anchor_ratio={t2vp_anchor_ratio} "
            f"otbp_num_anchors={otbp_num_anchors} otbp_sinkhorn_iters={otbp_sinkhorn_iters} "
            f"otbp_epsilon={otbp_epsilon} otbp_alpha_transport={otbp_alpha_transport} "
            f"otbp_beta_query={otbp_beta_query} otbp_gamma_diversity={otbp_gamma_diversity} "
            f"ac2tp_anchor_ratio={ac2tp_anchor_ratio} ac2tp_alpha={ac2tp_alpha} "
            f"ac2tp_beta={ac2tp_beta} ac2tp_gamma={ac2tp_gamma} "
            f"ac2tp_lambda_lap={ac2tp_lambda_lap} ac2tp_lr={ac2tp_lr}",
            flush=True,
        )
