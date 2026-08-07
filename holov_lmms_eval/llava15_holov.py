from __future__ import annotations

from .paths import add_repo_root_to_syspath


add_repo_root_to_syspath()

from lmms_eval.models.simple.llava import Llava


class Llava15HoloV(Llava):
    def __init__(
        self,
        repo_root: str | None = None,
        keep_rate: float = 0.111,
        keep_tokens: int | None = None,
        num_patches: int = 16,
        holov_mode: str = "original",
        sor_variant: str | None = None,
        sor_max_split_crops: int = 0,
        sor_tau_split: float = 0.55,
        sor_max_quota_shift: int = 2,
        sor_core_keep_ratio: float = 0.60,
        sor_ocr_safe: bool | str = False,
        tor_variant: str | None = None,
        tor_base_grid: int = 4,
        tor_min_leaf_size: int = 8,
        tor_max_leaf_count: int = 16,
        tor_core_keep_ratio: float = 0.50,
        tor_detail_weight: float = 0.35,
        tor_attention_weight: float = 0.45,
        tor_hetero_weight: float = 0.20,
        tor_query_weight: float = 0.0,
        tor_ocr_safe: bool | str = False,
        tor_virtual_merge: bool | str = False,
        slr_variant: str | None = None,
        slr_backbone_tokens: int | None = None,
        slr_refine_tokens: int = 16,
        slr_max_refine_parents: int = 2,
        slr_query_weight: float = 0.0,
        slr_ocr_safe: bool | str = False,
        slr_evidence_floor: float = 0.985,
        rb_variant: str | None = None,
        rb_base_tokens: int = 128,
        rb_delta_tokens: int = 16,
        rb_trigger_tau: float = 0.60,
        rb_subspace_rank: int = 8,
        rb_use_preproj: bool | str = True,
        rb_query_weight: float = 0.20,
        rb_detail_weight: float = 0.20,
        rb_residual_weight: float = 0.35,
        rb_leaf_weight: float = 0.10,
        sgr_variant: str | None = None,
        sgr_rank: int = 8,
        sgr_max_swaps: int = 4,
        sgr_eps_rec: float = 0.0,
        sgr_leverage_floor: float = 0.995,
        sgr_holo_floor: float = 0.990,
        sgr_top_p_holov: float = 0.60,
        sgr_top_p_leverage: float = 0.20,
        sgr_top_p_contribution: float = 0.25,
        sgr_top_p_detail: float = 0.15,
        sgr_crop_min_leverage_keep: int = 1,
        sgr_crop_min_contribution_keep: int = 1,
        sgr_eps_band: float = 0.03,
        sgr_subres_candidate_threshold: float = 0.90,
        sgr_detail_candidate_threshold: float = 0.90,
        sgr_w_h: float = 0.30,
        sgr_w_detail: float = 0.30,
        sgr_w_subres: float = 0.25,
        sgr_w_query: float = 0.05,
        sgr_w_leverage: float = 0.10,
        marc_variant: str | None = None,
        marc_attention_layers: str = "-9:-5:-2",
        marc_rho_anchor: float = 0.15,
        marc_rho_register: float = 0.20,
        marc_rho_buffer: float = 0.20,
        marc_anchor_position_weight: float = 0.45,
        marc_anchor_stability_weight: float = 0.45,
        marc_register_persistence_weight: float = 0.55,
        marc_register_low_drift_weight: float = 0.45,
        marc_buffer_detail_weight: float = 0.35,
        marc_buffer_subres_weight: float = 0.35,
        marc_buffer_holov_weight: float = 0.20,
        dpg_variant: str = "product",
        dpg_feature_source: str = "preproj_or_postproj",
        dpg_num_clusters: int = 24,
        dpg_candidate_pool: int = 0,
        dpg_use_global: bool | str = True,
        dpg_use_uniqueness: bool | str = True,
        dpg_use_redundancy: bool | str = True,
        dpg_beam_size: int = 1,
        d2_variant: str = "d2",
        d2_bias_path: str | None = None,
        d2_similarity_threshold: float = 0.8,
        d2_pivot_ratio: float = 0.7,
        d2_spatial_weight: float = 0.5,
        d2_l1_weight: float = 0.0,
        d2_div_weight: float = 0.0,
        d2_bias_eps: float = 1e-7,
        d2_grid_size: int = 0,
        stg_variant: str = "stg_balanced",
        stg_attention_layers: str = "-9:-5:-2",
        stg_knn: int = 8,
        stg_num_clusters: int = 24,
        stg_alpha_importance: float = 0.35,
        stg_beta_stability: float = 0.25,
        stg_gamma_backbone: float = 0.25,
        stg_eta_coverage: float = 0.10,
        stg_delta_harmful_redundancy: float = 0.25,
        argh_variant: str = "argh_balanced",
        argh_attention_layers: str = "-9:-5:-2",
        argh_route_topk: int = 16,
        argh_num_clusters: int = 24,
        argh_dense_max_tokens: int = 1024,
        argh_alpha_importance: float = 0.20,
        argh_beta_edge: float = 0.30,
        argh_gamma_path: float = 0.25,
        argh_eta_bridge: float = 0.15,
        argh_rho_coverage: float = 0.10,
        argh_delta_route_redundancy: float = 0.10,
        argh_v1_fast_enable_cache: bool | str = True,
        argh_v1_fast_verify_equivalence: bool | str = False,
        argh_v1_fast_strict: bool | str = True,
        argh_v1_fast_extreme_enable_route_sim_cache: bool | str = True,
        argh_v1_fast_extreme_verify_equivalence: bool | str = False,
        argh_v1_fast_extreme_strict: bool | str = True,
        argh_sparse_v1_k_edges: int = 8,
        argh_sparse_v1_hops: int = 2,
        argh_sparse_v1_symmetric: bool | str = True,
        argh_sparse_v1_remove_repair: bool | str = True,
        argh_sparse_v1_verify_against_v1: bool | str = False,
        argh_sparse_v1_strict: bool | str = False,
        argh_sparse_v1_block_count: int = 0,
        argh_sparse_v1_block_mode: str = "none",
        argh_fast_topk_edges: int = 4,
        argh_fast_flow_steps: int = 2,
        argh_fast_beta_edge: float = 0.30,
        argh_fast_gamma_flow: float = 0.25,
        argh_fast_rho_coverage: float = 0.10,
        argh_fast_delta_redundancy: float = 0.10,
        argh_fast_use_bridge: bool | str = False,
        argh_fast_flow_norm_mode: str = "plain",
        argh_fast_k_ref: int = 128,
        argh_fast_k_scale_alpha: float = 0.0,
        argh_fast_entropy_damping: bool | str = False,
        argh_fast_cache_topk_edges: int = 4,
        argh_fast_cache_steps: int = 2,
        argh_fast_cache_lambda: float = 0.10,
        argh_fast_cache_entropy_scale: float = 1.0,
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
        bird_rho: float = 0.65,
        bird_steps: int = 3,
        bird_landmarks: int = 8,
        bird_landmark_tau: float = 0.07,
        bird_lambda_local: float = 0.70,
        bird_lambda_sem: float = 0.30,
        bird_detail_ratio: float = 0.15,
        bird_global_weight: float = 0.70,
        bird_residual_weight: float = 0.20,
        bird_seed_weight: float = 0.10,
        bird_nms_radius: int = 1,
        bird_use_nms: bool | str = True,
        bird_bias_mode: str = "rowcol",
        tag_root_grid: int = 4,
        tag_max_leaf_count: int = 0,
        tag_max_split_depth: int = 2,
        tag_core_ratio: float = 0.62,
        tag_detail_weight: float = 0.25,
        tag_query_weight: float = 0.15,
        tag_hetero_weight: float = 0.20,
        tag_ocr_weight: float = 0.15,
        tag_use_ocr_safe: bool | str = True,
        tag_min_leaf_tokens: int = 4,
        tag_max_quota_shift: int = 3,
        tag_stripe_count: int = 3,
        sc_core_ratio_k64: float = 0.66,
        sc_core_ratio_k128: float = 0.64,
        sc_core_ratio_k192: float = 0.60,
        sc_core_penalty_eta: float = 0.50,
        sc_leaf_tau: float = 1.0,
        sc_max_quota_shift: int = 2,
        sc_ocr_anchor_ratio: float = 0.05,
        sc_stripe_count: int = 3,
        drc_comp_k64: int = 6,
        drc_comp_k128: int = 16,
        drc_comp_k192: int = 20,
        drc_pool_k64: int = 64,
        drc_pool_k128: int = 96,
        drc_pool_k192: int = 128,
        drc_alpha_quality: float = 0.45,
        drc_beta_novelty: float = 0.40,
        drc_gamma_coverage: float = 0.15,
        drc_anchor_proto_max: int = 64,
        drc_quality_quantile: float = 0.40,
        drc_use_sim_cap: bool | str = False,
        drc_sim_cap: float = 0.88,
        hq_lambda: float = 0.25,
        hq_norm: str = "rank",
        hq_safety_floor_ratio: float = 0.0,
        mars_repair_gain_margin: float = 0.02,
        mars_eps_tag: float = 0.006,
        mars_eps_detail: float = 0.006,
        mars_eps_ocr: float = 0.006,
        mars_lite_alpha_k64: float = 0.10,
        mars_lite_beta_k64: float = 0.10,
        mars_lite_gamma_k64: float = 0.08,
        mars_lite_eta_k64: float = 0.05,
        mars_lite_protect_top_k64: float = 0.50,
        mars_lite_alpha_k128: float = 0.08,
        mars_lite_beta_k128: float = 0.08,
        mars_lite_gamma_k128: float = 0.06,
        mars_lite_eta_k128: float = 0.04,
        mars_lite_protect_top_k128: float = 0.45,
        mars_lite_alpha_k192: float = 0.06,
        mars_lite_beta_k192: float = 0.10,
        mars_lite_gamma_k192: float = 0.10,
        mars_lite_eta_k192: float = 0.03,
        mars_lite_protect_top_k192: float = 0.40,
        mars_lite_detail_protect_q: float = 0.85,
        mars_lite_ocr_protect_q: float = 0.85,
        mars_lite_candidate_mult: float = 1.5,
        mars_lite_eps_tag: float = 0.006,
        mars_lite_eps_detail: float = 0.006,
        mars_lite_eps_ocr: float = 0.006,
        mars_lite_use_fallback: bool | str = True,
        veto_phi_k64: float = 0.68,
        veto_phi_k128: float = 0.64,
        veto_phi_k192: float = 0.60,
        veto_protect_top_k64: float = 0.50,
        veto_protect_top_k128: float = 0.45,
        veto_protect_top_k192: float = 0.40,
        veto_max_replace_k64: int = 6,
        veto_max_replace_k128: int = 10,
        veto_max_replace_k192: int = 14,
        veto_detail_protect_q: float = 0.85,
        veto_ocr_protect_q: float = 0.85,
        veto_quality_lambda_h: float = 0.25,
        veto_quality_eps: float = 0.10,
        rank_veto_config: str = "medium",
        rank_veto_detail_protect_q: float = 0.90,
        rank_veto_ocr_protect_q: float = 0.90,
        rank_veto_quality_lambda_h: float = 0.25,
        rank_veto_quality_eps: float = 0.15,
        rank_veto_use_saturation: bool | str = True,
        qsent_budget: int = 0,
        qsent_budget_k64: int = 1,
        qsent_budget_k128: int = 3,
        qsent_budget_k192: int = 4,
        qsent_use_conf_gate: bool | str = False,
        qsent_conf_threshold: float = 0.03,
        qsent_max_query_tokens: int = 8,
        qsent_query_mode: str = "subtoken_max",
        qsent_drop_mode: str = "drop_value",
        qsent_bmax: int = 3,
        qsent_gap_lambda: float = 0.5,
        qsent_stop_words: str = "",
        qsent_protect_core: bool | str = True,
        qsent_protect_ocr: bool | str = True,
        qsent_protect_top_attention: float = 0.20,
        pact_mode: str = "normal",
        pact_component_threshold: float = 0.65,
        pact_max_components: int = 8,
        pact_relation_top_components: int = 4,
        pact_semantic_ratio: float = 0.30,
        pact_entity_ratio: float = 0.18,
        pact_relation_ratio: float = 0.08,
        pact_detail_ratio: float = 0.06,
        pact_normal_semantic_ratio: float = 0.30,
        pact_normal_entity_ratio: float = 0.18,
        pact_normal_relation_ratio: float = 0.08,
        pact_normal_detail_ratio: float = 0.06,
        pact_yesno_semantic_ratio: float = 0.36,
        pact_yesno_entity_ratio: float = 0.22,
        pact_yesno_relation_ratio: float = 0.08,
        pact_yesno_detail_ratio: float = 0.03,
        pact_ocr_semantic_ratio: float = 0.25,
        pact_ocr_entity_ratio: float = 0.14,
        pact_ocr_relation_ratio: float = 0.06,
        pact_ocr_detail_ratio: float = 0.15,
        pact_relation_mode_semantic_ratio: float = 0.30,
        pact_relation_mode_entity_ratio: float = 0.18,
        pact_relation_mode_relation_ratio: float = 0.12,
        pact_relation_mode_detail_ratio: float = 0.05,
        pact_count_semantic_ratio: float = 0.34,
        pact_count_entity_ratio: float = 0.22,
        pact_count_relation_ratio: float = 0.08,
        pact_count_detail_ratio: float = 0.04,
        pact_choice_semantic_ratio: float = 0.28,
        pact_choice_entity_ratio: float = 0.17,
        pact_choice_relation_ratio: float = 0.10,
        pact_choice_detail_ratio: float = 0.07,
        prf_prior_dir: str | None = None,
        relres_prior_dir: str | None = None,
        relobj_prior_dir: str | None = None,
        qattn_generic_bias_path: str | None = None,
        qattn_heatmap_dir: str | None = None,
        qattn_heatmap_limit: int = 0,
        qattn_layer: int = -1,
        qdh_generic_bias_path: str | None = None,
        qdh_heatmap_dir: str | None = None,
        qdh_heatmap_limit: int = 0,
        **kwargs,
    ) -> None:
        resolved_repo_root = add_repo_root_to_syspath(repo_root)
        super().__init__(**kwargs)
        self.model.config.holov_enable = True
        if keep_tokens is not None:
            self.model.config.holov_keep_tokens = int(keep_tokens)
        self.model.config.holov_keep_rate = float(keep_rate)
        self.model.config.holov_num_patches = int(num_patches)
        self.model.config.holov_mode = str(holov_mode)
        self.model.config.prf_prior_dir = str(prf_prior_dir) if prf_prior_dir else None
        self.model.config.relres_prior_dir = str(relres_prior_dir) if relres_prior_dir else None
        self.model.config.relobj_prior_dir = str(relobj_prior_dir) if relobj_prior_dir else None
        self.model.config.qattn_generic_bias_path = str(qattn_generic_bias_path) if qattn_generic_bias_path else None
        self.model.config.qattn_heatmap_dir = str(qattn_heatmap_dir) if qattn_heatmap_dir else None
        self.model.config.qattn_heatmap_limit = int(qattn_heatmap_limit)
        self.model.config.qattn_layer = int(qattn_layer)
        self.model.config.qdh_generic_bias_path = str(qdh_generic_bias_path) if qdh_generic_bias_path else None
        self.model.config.qdh_heatmap_dir = str(qdh_heatmap_dir) if qdh_heatmap_dir else None
        self.model.config.qdh_heatmap_limit = int(qdh_heatmap_limit)
        self.model.config.sor_variant = sor_variant
        self.model.config.sor_max_split_crops = int(sor_max_split_crops)
        self.model.config.sor_tau_split = float(sor_tau_split)
        self.model.config.sor_max_quota_shift = int(sor_max_quota_shift)
        self.model.config.sor_core_keep_ratio = float(sor_core_keep_ratio)
        self.model.config.sor_ocr_safe = _as_bool(sor_ocr_safe)
        self.model.config.tor_variant = tor_variant
        self.model.config.tor_base_grid = int(tor_base_grid)
        self.model.config.tor_min_leaf_size = int(tor_min_leaf_size)
        self.model.config.tor_max_leaf_count = int(tor_max_leaf_count)
        self.model.config.tor_core_keep_ratio = float(tor_core_keep_ratio)
        self.model.config.tor_detail_weight = float(tor_detail_weight)
        self.model.config.tor_attention_weight = float(tor_attention_weight)
        self.model.config.tor_hetero_weight = float(tor_hetero_weight)
        self.model.config.tor_query_weight = float(tor_query_weight)
        self.model.config.tor_ocr_safe = _as_bool(tor_ocr_safe)
        self.model.config.tor_virtual_merge = _as_bool(tor_virtual_merge)
        self.model.config.slr_variant = slr_variant
        if slr_backbone_tokens is not None:
            self.model.config.slr_backbone_tokens = int(slr_backbone_tokens)
        self.model.config.slr_refine_tokens = int(slr_refine_tokens)
        self.model.config.slr_max_refine_parents = int(slr_max_refine_parents)
        self.model.config.slr_query_weight = float(slr_query_weight)
        self.model.config.slr_ocr_safe = _as_bool(slr_ocr_safe)
        self.model.config.slr_evidence_floor = float(slr_evidence_floor)
        self.model.config.rb_variant = rb_variant
        self.model.config.rb_base_tokens = int(rb_base_tokens)
        self.model.config.rb_delta_tokens = int(rb_delta_tokens)
        self.model.config.rb_trigger_tau = float(rb_trigger_tau)
        self.model.config.rb_subspace_rank = int(rb_subspace_rank)
        self.model.config.rb_use_preproj = _as_bool(rb_use_preproj)
        self.model.config.rb_query_weight = float(rb_query_weight)
        self.model.config.rb_detail_weight = float(rb_detail_weight)
        self.model.config.rb_residual_weight = float(rb_residual_weight)
        self.model.config.rb_leaf_weight = float(rb_leaf_weight)
        self.model.config.sgr_variant = sgr_variant
        self.model.config.sgr_rank = int(sgr_rank)
        self.model.config.sgr_max_swaps = int(sgr_max_swaps)
        self.model.config.sgr_eps_rec = float(sgr_eps_rec)
        self.model.config.sgr_leverage_floor = float(sgr_leverage_floor)
        self.model.config.sgr_holo_floor = float(sgr_holo_floor)
        self.model.config.sgr_top_p_holov = float(sgr_top_p_holov)
        self.model.config.sgr_top_p_leverage = float(sgr_top_p_leverage)
        self.model.config.sgr_top_p_contribution = float(sgr_top_p_contribution)
        self.model.config.sgr_top_p_detail = float(sgr_top_p_detail)
        self.model.config.sgr_crop_min_leverage_keep = int(sgr_crop_min_leverage_keep)
        self.model.config.sgr_crop_min_contribution_keep = int(sgr_crop_min_contribution_keep)
        self.model.config.sgr_eps_band = float(sgr_eps_band)
        self.model.config.sgr_subres_candidate_threshold = float(sgr_subres_candidate_threshold)
        self.model.config.sgr_detail_candidate_threshold = float(sgr_detail_candidate_threshold)
        self.model.config.sgr_w_h = float(sgr_w_h)
        self.model.config.sgr_w_detail = float(sgr_w_detail)
        self.model.config.sgr_w_subres = float(sgr_w_subres)
        self.model.config.sgr_w_query = float(sgr_w_query)
        self.model.config.sgr_w_leverage = float(sgr_w_leverage)
        self.model.config.marc_variant = marc_variant
        self.model.config.marc_attention_layers = str(marc_attention_layers)
        self.model.config.marc_rho_anchor = float(marc_rho_anchor)
        self.model.config.marc_rho_register = float(marc_rho_register)
        self.model.config.marc_rho_buffer = float(marc_rho_buffer)
        self.model.config.marc_anchor_position_weight = float(marc_anchor_position_weight)
        self.model.config.marc_anchor_stability_weight = float(marc_anchor_stability_weight)
        self.model.config.marc_register_persistence_weight = float(marc_register_persistence_weight)
        self.model.config.marc_register_low_drift_weight = float(marc_register_low_drift_weight)
        self.model.config.marc_buffer_detail_weight = float(marc_buffer_detail_weight)
        self.model.config.marc_buffer_subres_weight = float(marc_buffer_subres_weight)
        self.model.config.marc_buffer_holov_weight = float(marc_buffer_holov_weight)
        self.model.config.dpg_variant = str(dpg_variant)
        self.model.config.dpg_feature_source = str(dpg_feature_source)
        self.model.config.dpg_num_clusters = int(dpg_num_clusters)
        self.model.config.dpg_candidate_pool = int(dpg_candidate_pool)
        self.model.config.dpg_use_global = _as_bool(dpg_use_global)
        self.model.config.dpg_use_uniqueness = _as_bool(dpg_use_uniqueness)
        self.model.config.dpg_use_redundancy = _as_bool(dpg_use_redundancy)
        self.model.config.dpg_beam_size = int(dpg_beam_size)
        self.model.config.d2_variant = str(d2_variant)
        self.model.config.d2_bias_path = str(d2_bias_path) if d2_bias_path else None
        self.model.config.d2_similarity_threshold = float(d2_similarity_threshold)
        self.model.config.d2_pivot_ratio = float(d2_pivot_ratio)
        self.model.config.d2_spatial_weight = float(d2_spatial_weight)
        self.model.config.d2_l1_weight = float(d2_l1_weight)
        self.model.config.d2_div_weight = float(d2_div_weight)
        self.model.config.d2_bias_eps = float(d2_bias_eps)
        self.model.config.d2_grid_size = int(d2_grid_size)
        self.model.config.stg_variant = str(stg_variant)
        self.model.config.stg_attention_layers = str(stg_attention_layers)
        self.model.config.stg_knn = int(stg_knn)
        self.model.config.stg_num_clusters = int(stg_num_clusters)
        self.model.config.stg_alpha_importance = float(stg_alpha_importance)
        self.model.config.stg_beta_stability = float(stg_beta_stability)
        self.model.config.stg_gamma_backbone = float(stg_gamma_backbone)
        self.model.config.stg_eta_coverage = float(stg_eta_coverage)
        self.model.config.stg_delta_harmful_redundancy = float(stg_delta_harmful_redundancy)
        self.model.config.argh_variant = str(argh_variant)
        self.model.config.argh_attention_layers = str(argh_attention_layers)
        self.model.config.argh_route_topk = int(argh_route_topk)
        self.model.config.argh_num_clusters = int(argh_num_clusters)
        self.model.config.argh_dense_max_tokens = int(argh_dense_max_tokens)
        self.model.config.argh_alpha_importance = float(argh_alpha_importance)
        self.model.config.argh_beta_edge = float(argh_beta_edge)
        self.model.config.argh_gamma_path = float(argh_gamma_path)
        self.model.config.argh_eta_bridge = float(argh_eta_bridge)
        self.model.config.argh_rho_coverage = float(argh_rho_coverage)
        self.model.config.argh_delta_route_redundancy = float(argh_delta_route_redundancy)
        self.model.config.argh_v1_fast_enable_cache = _as_bool(argh_v1_fast_enable_cache)
        self.model.config.argh_v1_fast_verify_equivalence = _as_bool(argh_v1_fast_verify_equivalence)
        self.model.config.argh_v1_fast_strict = _as_bool(argh_v1_fast_strict)
        self.model.config.argh_v1_fast_extreme_enable_route_sim_cache = _as_bool(argh_v1_fast_extreme_enable_route_sim_cache)
        self.model.config.argh_v1_fast_extreme_verify_equivalence = _as_bool(argh_v1_fast_extreme_verify_equivalence)
        self.model.config.argh_v1_fast_extreme_strict = _as_bool(argh_v1_fast_extreme_strict)
        self.model.config.argh_sparse_v1_k_edges = int(argh_sparse_v1_k_edges)
        self.model.config.argh_sparse_v1_hops = int(argh_sparse_v1_hops)
        self.model.config.argh_sparse_v1_symmetric = _as_bool(argh_sparse_v1_symmetric)
        self.model.config.argh_sparse_v1_remove_repair = _as_bool(argh_sparse_v1_remove_repair)
        self.model.config.argh_sparse_v1_verify_against_v1 = _as_bool(argh_sparse_v1_verify_against_v1)
        self.model.config.argh_sparse_v1_strict = _as_bool(argh_sparse_v1_strict)
        self.model.config.argh_sparse_v1_block_count = int(argh_sparse_v1_block_count)
        self.model.config.argh_sparse_v1_block_mode = str(argh_sparse_v1_block_mode)
        self.model.config.argh_fast_topk_edges = int(argh_fast_topk_edges)
        self.model.config.argh_fast_flow_steps = int(argh_fast_flow_steps)
        self.model.config.argh_fast_beta_edge = float(argh_fast_beta_edge)
        self.model.config.argh_fast_gamma_flow = float(argh_fast_gamma_flow)
        self.model.config.argh_fast_rho_coverage = float(argh_fast_rho_coverage)
        self.model.config.argh_fast_delta_redundancy = float(argh_fast_delta_redundancy)
        self.model.config.argh_fast_use_bridge = _as_bool(argh_fast_use_bridge)
        self.model.config.argh_fast_flow_norm_mode = str(argh_fast_flow_norm_mode)
        self.model.config.argh_fast_k_ref = int(argh_fast_k_ref)
        self.model.config.argh_fast_k_scale_alpha = float(argh_fast_k_scale_alpha)
        self.model.config.argh_fast_entropy_damping = _as_bool(argh_fast_entropy_damping)
        self.model.config.argh_fast_cache_topk_edges = int(argh_fast_cache_topk_edges)
        self.model.config.argh_fast_cache_steps = int(argh_fast_cache_steps)
        self.model.config.argh_fast_cache_lambda = float(argh_fast_cache_lambda)
        self.model.config.argh_fast_cache_entropy_scale = float(argh_fast_cache_entropy_scale)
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
        self.model.config.bird_rho = float(bird_rho)
        self.model.config.bird_steps = int(bird_steps)
        self.model.config.bird_landmarks = int(bird_landmarks)
        self.model.config.bird_landmark_tau = float(bird_landmark_tau)
        self.model.config.bird_lambda_local = float(bird_lambda_local)
        self.model.config.bird_lambda_sem = float(bird_lambda_sem)
        self.model.config.bird_detail_ratio = float(bird_detail_ratio)
        self.model.config.bird_global_weight = float(bird_global_weight)
        self.model.config.bird_residual_weight = float(bird_residual_weight)
        self.model.config.bird_seed_weight = float(bird_seed_weight)
        self.model.config.bird_nms_radius = int(bird_nms_radius)
        self.model.config.bird_use_nms = _as_bool(bird_use_nms)
        self.model.config.bird_bias_mode = str(bird_bias_mode)
        self.model.config.tag_root_grid = int(tag_root_grid)
        self.model.config.tag_max_leaf_count = int(tag_max_leaf_count)
        self.model.config.tag_max_split_depth = int(tag_max_split_depth)
        self.model.config.tag_core_ratio = float(tag_core_ratio)
        self.model.config.tag_detail_weight = float(tag_detail_weight)
        self.model.config.tag_query_weight = float(tag_query_weight)
        self.model.config.tag_hetero_weight = float(tag_hetero_weight)
        self.model.config.tag_ocr_weight = float(tag_ocr_weight)
        self.model.config.tag_use_ocr_safe = _as_bool(tag_use_ocr_safe)
        self.model.config.tag_min_leaf_tokens = int(tag_min_leaf_tokens)
        self.model.config.tag_max_quota_shift = int(tag_max_quota_shift)
        self.model.config.tag_stripe_count = int(tag_stripe_count)
        self.model.config.sc_core_ratio_k64 = float(sc_core_ratio_k64)
        self.model.config.sc_core_ratio_k128 = float(sc_core_ratio_k128)
        self.model.config.sc_core_ratio_k192 = float(sc_core_ratio_k192)
        self.model.config.sc_core_penalty_eta = float(sc_core_penalty_eta)
        self.model.config.sc_leaf_tau = float(sc_leaf_tau)
        self.model.config.sc_max_quota_shift = int(sc_max_quota_shift)
        self.model.config.sc_ocr_anchor_ratio = float(sc_ocr_anchor_ratio)
        self.model.config.sc_stripe_count = int(sc_stripe_count)
        self.model.config.drc_comp_k64 = int(drc_comp_k64)
        self.model.config.drc_comp_k128 = int(drc_comp_k128)
        self.model.config.drc_comp_k192 = int(drc_comp_k192)
        self.model.config.drc_pool_k64 = int(drc_pool_k64)
        self.model.config.drc_pool_k128 = int(drc_pool_k128)
        self.model.config.drc_pool_k192 = int(drc_pool_k192)
        self.model.config.drc_alpha_quality = float(drc_alpha_quality)
        self.model.config.drc_beta_novelty = float(drc_beta_novelty)
        self.model.config.drc_gamma_coverage = float(drc_gamma_coverage)
        self.model.config.drc_anchor_proto_max = int(drc_anchor_proto_max)
        self.model.config.drc_quality_quantile = float(drc_quality_quantile)
        self.model.config.drc_use_sim_cap = _as_bool(drc_use_sim_cap)
        self.model.config.drc_sim_cap = float(drc_sim_cap)
        self.model.config.hq_lambda = float(hq_lambda)
        self.model.config.hq_norm = str(hq_norm)
        self.model.config.hq_safety_floor_ratio = float(hq_safety_floor_ratio)
        self.model.config.mars_repair_gain_margin = float(mars_repair_gain_margin)
        self.model.config.mars_eps_tag = float(mars_eps_tag)
        self.model.config.mars_eps_detail = float(mars_eps_detail)
        self.model.config.mars_eps_ocr = float(mars_eps_ocr)
        self.model.config.mars_lite_alpha_k64 = float(mars_lite_alpha_k64)
        self.model.config.mars_lite_beta_k64 = float(mars_lite_beta_k64)
        self.model.config.mars_lite_gamma_k64 = float(mars_lite_gamma_k64)
        self.model.config.mars_lite_eta_k64 = float(mars_lite_eta_k64)
        self.model.config.mars_lite_protect_top_k64 = float(mars_lite_protect_top_k64)
        self.model.config.mars_lite_alpha_k128 = float(mars_lite_alpha_k128)
        self.model.config.mars_lite_beta_k128 = float(mars_lite_beta_k128)
        self.model.config.mars_lite_gamma_k128 = float(mars_lite_gamma_k128)
        self.model.config.mars_lite_eta_k128 = float(mars_lite_eta_k128)
        self.model.config.mars_lite_protect_top_k128 = float(mars_lite_protect_top_k128)
        self.model.config.mars_lite_alpha_k192 = float(mars_lite_alpha_k192)
        self.model.config.mars_lite_beta_k192 = float(mars_lite_beta_k192)
        self.model.config.mars_lite_gamma_k192 = float(mars_lite_gamma_k192)
        self.model.config.mars_lite_eta_k192 = float(mars_lite_eta_k192)
        self.model.config.mars_lite_protect_top_k192 = float(mars_lite_protect_top_k192)
        self.model.config.mars_lite_detail_protect_q = float(mars_lite_detail_protect_q)
        self.model.config.mars_lite_ocr_protect_q = float(mars_lite_ocr_protect_q)
        self.model.config.mars_lite_candidate_mult = float(mars_lite_candidate_mult)
        self.model.config.mars_lite_eps_tag = float(mars_lite_eps_tag)
        self.model.config.mars_lite_eps_detail = float(mars_lite_eps_detail)
        self.model.config.mars_lite_eps_ocr = float(mars_lite_eps_ocr)
        self.model.config.mars_lite_use_fallback = _as_bool(mars_lite_use_fallback)
        self.model.config.veto_phi_k64 = float(veto_phi_k64)
        self.model.config.veto_phi_k128 = float(veto_phi_k128)
        self.model.config.veto_phi_k192 = float(veto_phi_k192)
        self.model.config.veto_protect_top_k64 = float(veto_protect_top_k64)
        self.model.config.veto_protect_top_k128 = float(veto_protect_top_k128)
        self.model.config.veto_protect_top_k192 = float(veto_protect_top_k192)
        self.model.config.veto_max_replace_k64 = int(veto_max_replace_k64)
        self.model.config.veto_max_replace_k128 = int(veto_max_replace_k128)
        self.model.config.veto_max_replace_k192 = int(veto_max_replace_k192)
        self.model.config.veto_detail_protect_q = float(veto_detail_protect_q)
        self.model.config.veto_ocr_protect_q = float(veto_ocr_protect_q)
        self.model.config.veto_quality_lambda_h = float(veto_quality_lambda_h)
        self.model.config.veto_quality_eps = float(veto_quality_eps)
        self.model.config.rank_veto_config = str(rank_veto_config)
        self.model.config.rank_veto_detail_protect_q = float(rank_veto_detail_protect_q)
        self.model.config.rank_veto_ocr_protect_q = float(rank_veto_ocr_protect_q)
        self.model.config.rank_veto_quality_lambda_h = float(rank_veto_quality_lambda_h)
        self.model.config.rank_veto_quality_eps = float(rank_veto_quality_eps)
        self.model.config.rank_veto_use_saturation = _as_bool(rank_veto_use_saturation)
        self.model.config.qsent_budget = int(qsent_budget)
        self.model.config.qsent_budget_k64 = int(qsent_budget_k64)
        self.model.config.qsent_budget_k128 = int(qsent_budget_k128)
        self.model.config.qsent_budget_k192 = int(qsent_budget_k192)
        self.model.config.qsent_use_conf_gate = _as_bool(qsent_use_conf_gate)
        self.model.config.qsent_conf_threshold = float(qsent_conf_threshold)
        self.model.config.qsent_max_query_tokens = int(qsent_max_query_tokens)
        self.model.config.qsent_query_mode = str(qsent_query_mode)
        self.model.config.qsent_drop_mode = str(qsent_drop_mode)
        self.model.config.qsent_bmax = int(qsent_bmax)
        self.model.config.qsent_gap_lambda = float(qsent_gap_lambda)
        self.model.config.qsent_protect_core = _as_bool(qsent_protect_core)
        self.model.config.qsent_protect_ocr = _as_bool(qsent_protect_ocr)
        self.model.config.qsent_protect_top_attention = float(qsent_protect_top_attention)
        default_qsent_stop_words = [
            "is", "there", "a", "an", "the", "in", "on", "of", "to", "and", "or",
            "image", "picture", "photo", "question", "answer", "using", "single",
            "word", "what", "which", "where", "who", "how", "many", "does", "do",
            "are", "this", "that", "with", "without", "please", "yes", "no",
        ]
        extra_qsent_stop_words = [word.strip() for word in str(qsent_stop_words or "").split("|") if word.strip()]
        qsent_stop_token_ids: set[int] = set()
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None:
            for word in default_qsent_stop_words + extra_qsent_stop_words:
                for variant in (word, " " + word, word + "?", " " + word + "?"):
                    try:
                        token_ids = tokenizer.encode(variant, add_special_tokens=False)
                    except Exception:
                        token_ids = []
                    for token_id in token_ids:
                        try:
                            qsent_stop_token_ids.add(int(token_id))
                        except Exception:
                            continue
        self.model.config.qsent_stop_token_ids = sorted(qsent_stop_token_ids)
        self.model.config.pact_mode = str(pact_mode)
        self.model.config.pact_component_threshold = float(pact_component_threshold)
        self.model.config.pact_max_components = int(pact_max_components)
        self.model.config.pact_relation_top_components = int(pact_relation_top_components)
        self.model.config.pact_semantic_ratio = float(pact_semantic_ratio)
        self.model.config.pact_entity_ratio = float(pact_entity_ratio)
        self.model.config.pact_relation_ratio = float(pact_relation_ratio)
        self.model.config.pact_detail_ratio = float(pact_detail_ratio)
        self.model.config.pact_normal_semantic_ratio = float(pact_normal_semantic_ratio)
        self.model.config.pact_normal_entity_ratio = float(pact_normal_entity_ratio)
        self.model.config.pact_normal_relation_ratio = float(pact_normal_relation_ratio)
        self.model.config.pact_normal_detail_ratio = float(pact_normal_detail_ratio)
        self.model.config.pact_yesno_semantic_ratio = float(pact_yesno_semantic_ratio)
        self.model.config.pact_yesno_entity_ratio = float(pact_yesno_entity_ratio)
        self.model.config.pact_yesno_relation_ratio = float(pact_yesno_relation_ratio)
        self.model.config.pact_yesno_detail_ratio = float(pact_yesno_detail_ratio)
        self.model.config.pact_ocr_semantic_ratio = float(pact_ocr_semantic_ratio)
        self.model.config.pact_ocr_entity_ratio = float(pact_ocr_entity_ratio)
        self.model.config.pact_ocr_relation_ratio = float(pact_ocr_relation_ratio)
        self.model.config.pact_ocr_detail_ratio = float(pact_ocr_detail_ratio)
        self.model.config.pact_relation_mode_semantic_ratio = float(pact_relation_mode_semantic_ratio)
        self.model.config.pact_relation_mode_entity_ratio = float(pact_relation_mode_entity_ratio)
        self.model.config.pact_relation_mode_relation_ratio = float(pact_relation_mode_relation_ratio)
        self.model.config.pact_relation_mode_detail_ratio = float(pact_relation_mode_detail_ratio)
        self.model.config.pact_count_semantic_ratio = float(pact_count_semantic_ratio)
        self.model.config.pact_count_entity_ratio = float(pact_count_entity_ratio)
        self.model.config.pact_count_relation_ratio = float(pact_count_relation_ratio)
        self.model.config.pact_count_detail_ratio = float(pact_count_detail_ratio)
        self.model.config.pact_choice_semantic_ratio = float(pact_choice_semantic_ratio)
        self.model.config.pact_choice_entity_ratio = float(pact_choice_entity_ratio)
        self.model.config.pact_choice_relation_ratio = float(pact_choice_relation_ratio)
        self.model.config.pact_choice_detail_ratio = float(pact_choice_detail_ratio)
        print(
            "[HoloV] model=llava15_holov "
            f"pretrained={kwargs.get('pretrained', 'liuhaotian/llava-v1.5-7b')} "
            f"repo_root={resolved_repo_root} keep_rate={keep_rate} keep_tokens={keep_tokens} "
            f"num_patches={num_patches} holov_mode={holov_mode} sor_variant={sor_variant} "
            f"sor_max_split_crops={sor_max_split_crops} sor_tau_split={sor_tau_split} "
            f"sor_max_quota_shift={sor_max_quota_shift} sor_core_keep_ratio={sor_core_keep_ratio} "
            f"sor_ocr_safe={_as_bool(sor_ocr_safe)} "
            f"tor_variant={tor_variant} tor_base_grid={tor_base_grid} tor_min_leaf_size={tor_min_leaf_size} "
            f"tor_max_leaf_count={tor_max_leaf_count} tor_core_keep_ratio={tor_core_keep_ratio} "
            f"tor_detail_weight={tor_detail_weight} tor_attention_weight={tor_attention_weight} "
            f"tor_hetero_weight={tor_hetero_weight} tor_query_weight={tor_query_weight} "
            f"tor_ocr_safe={_as_bool(tor_ocr_safe)} tor_virtual_merge={_as_bool(tor_virtual_merge)} "
            f"slr_variant={slr_variant} slr_backbone_tokens={slr_backbone_tokens} "
            f"slr_refine_tokens={slr_refine_tokens} slr_max_refine_parents={slr_max_refine_parents} "
            f"slr_query_weight={slr_query_weight} slr_ocr_safe={_as_bool(slr_ocr_safe)} "
            f"slr_evidence_floor={slr_evidence_floor} "
            f"rb_variant={rb_variant} rb_base_tokens={rb_base_tokens} rb_delta_tokens={rb_delta_tokens} "
            f"rb_trigger_tau={rb_trigger_tau} rb_subspace_rank={rb_subspace_rank} "
            f"rb_use_preproj={_as_bool(rb_use_preproj)} rb_query_weight={rb_query_weight} "
            f"rb_detail_weight={rb_detail_weight} rb_residual_weight={rb_residual_weight} "
            f"rb_leaf_weight={rb_leaf_weight} "
            f"sgr_variant={sgr_variant} sgr_rank={sgr_rank} sgr_max_swaps={sgr_max_swaps} "
            f"sgr_eps_rec={sgr_eps_rec} sgr_leverage_floor={sgr_leverage_floor} "
            f"sgr_holo_floor={sgr_holo_floor} sgr_w_h={sgr_w_h} sgr_w_detail={sgr_w_detail} "
            f"sgr_w_subres={sgr_w_subres} sgr_w_query={sgr_w_query} sgr_w_leverage={sgr_w_leverage} "
            f"marc_variant={marc_variant} marc_attention_layers={marc_attention_layers} "
            f"marc_rho_anchor={marc_rho_anchor} marc_rho_register={marc_rho_register} "
            f"marc_rho_buffer={marc_rho_buffer} "
            f"dpg_variant={dpg_variant} dpg_feature_source={dpg_feature_source} "
            f"dpg_num_clusters={dpg_num_clusters} dpg_candidate_pool={dpg_candidate_pool} "
            f"dpg_use_global={_as_bool(dpg_use_global)} dpg_use_uniqueness={_as_bool(dpg_use_uniqueness)} "
            f"dpg_use_redundancy={_as_bool(dpg_use_redundancy)} dpg_beam_size={dpg_beam_size} "
            f"d2_variant={d2_variant} d2_bias_path={d2_bias_path} "
            f"d2_similarity_threshold={d2_similarity_threshold} d2_pivot_ratio={d2_pivot_ratio} "
            f"d2_spatial_weight={d2_spatial_weight} d2_l1_weight={d2_l1_weight} "
            f"d2_div_weight={d2_div_weight} d2_grid_size={d2_grid_size} "
            f"stg_variant={stg_variant} stg_attention_layers={stg_attention_layers} "
            f"stg_knn={stg_knn} stg_num_clusters={stg_num_clusters} "
            f"stg_alpha_importance={stg_alpha_importance} stg_beta_stability={stg_beta_stability} "
            f"stg_gamma_backbone={stg_gamma_backbone} stg_eta_coverage={stg_eta_coverage} "
            f"stg_delta_harmful_redundancy={stg_delta_harmful_redundancy} "
            f"argh_variant={argh_variant} argh_attention_layers={argh_attention_layers} "
            f"argh_route_topk={argh_route_topk} argh_num_clusters={argh_num_clusters} "
            f"argh_dense_max_tokens={argh_dense_max_tokens} "
            f"argh_alpha_importance={argh_alpha_importance} argh_beta_edge={argh_beta_edge} "
            f"argh_gamma_path={argh_gamma_path} argh_eta_bridge={argh_eta_bridge} "
            f"argh_rho_coverage={argh_rho_coverage} argh_delta_route_redundancy={argh_delta_route_redundancy} "
            f"argh_sparse_v1_k_edges={argh_sparse_v1_k_edges} argh_sparse_v1_hops={argh_sparse_v1_hops} "
            f"argh_sparse_v1_symmetric={argh_sparse_v1_symmetric} argh_sparse_v1_remove_repair={argh_sparse_v1_remove_repair} "
            f"argh_sparse_v1_verify_against_v1={argh_sparse_v1_verify_against_v1} argh_sparse_v1_strict={argh_sparse_v1_strict} "
            f"argh_sparse_v1_block_count={argh_sparse_v1_block_count} argh_sparse_v1_block_mode={argh_sparse_v1_block_mode} "
            f"argh_fast_topk_edges={argh_fast_topk_edges} argh_fast_flow_steps={argh_fast_flow_steps} "
            f"argh_fast_beta_edge={argh_fast_beta_edge} argh_fast_gamma_flow={argh_fast_gamma_flow} "
            f"argh_fast_rho_coverage={argh_fast_rho_coverage} argh_fast_delta_redundancy={argh_fast_delta_redundancy} "
            f"argh_fast_use_bridge={argh_fast_use_bridge} "
            f"argh_fast_flow_norm_mode={argh_fast_flow_norm_mode} argh_fast_k_ref={argh_fast_k_ref} "
            f"argh_fast_k_scale_alpha={argh_fast_k_scale_alpha} argh_fast_entropy_damping={argh_fast_entropy_damping} "
            f"argh_fast_cache_topk_edges={argh_fast_cache_topk_edges} argh_fast_cache_steps={argh_fast_cache_steps} "
            f"argh_fast_cache_lambda={argh_fast_cache_lambda} argh_fast_cache_entropy_scale={argh_fast_cache_entropy_scale} "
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
            f"ac2tp_lambda_lap={ac2tp_lambda_lap} ac2tp_lr={ac2tp_lr} "
            f"bird_rho={bird_rho} bird_steps={bird_steps} bird_landmarks={bird_landmarks} "
            f"bird_landmark_tau={bird_landmark_tau} bird_lambda_local={bird_lambda_local} "
            f"bird_lambda_sem={bird_lambda_sem} bird_detail_ratio={bird_detail_ratio} "
            f"bird_global_weight={bird_global_weight} bird_residual_weight={bird_residual_weight} "
            f"bird_seed_weight={bird_seed_weight} bird_nms_radius={bird_nms_radius} "
            f"bird_use_nms={_as_bool(bird_use_nms)} bird_bias_mode={bird_bias_mode} "
            f"tag_root_grid={tag_root_grid} tag_max_leaf_count={tag_max_leaf_count} "
            f"tag_max_split_depth={tag_max_split_depth} tag_core_ratio={tag_core_ratio} "
            f"tag_detail_weight={tag_detail_weight} tag_query_weight={tag_query_weight} "
            f"tag_hetero_weight={tag_hetero_weight} tag_ocr_weight={tag_ocr_weight} "
            f"tag_use_ocr_safe={_as_bool(tag_use_ocr_safe)} tag_min_leaf_tokens={tag_min_leaf_tokens} "
            f"tag_max_quota_shift={tag_max_quota_shift} tag_stripe_count={tag_stripe_count} "
            f"sc_core_ratio_k64={sc_core_ratio_k64} sc_core_ratio_k128={sc_core_ratio_k128} "
            f"sc_core_ratio_k192={sc_core_ratio_k192} sc_core_penalty_eta={sc_core_penalty_eta} "
            f"sc_leaf_tau={sc_leaf_tau} sc_max_quota_shift={sc_max_quota_shift} "
            f"sc_ocr_anchor_ratio={sc_ocr_anchor_ratio} sc_stripe_count={sc_stripe_count} "
            f"drc_comp_k64={drc_comp_k64} drc_comp_k128={drc_comp_k128} drc_comp_k192={drc_comp_k192} "
            f"drc_pool_k64={drc_pool_k64} drc_pool_k128={drc_pool_k128} drc_pool_k192={drc_pool_k192} "
            f"drc_alpha_quality={drc_alpha_quality} drc_beta_novelty={drc_beta_novelty} "
            f"drc_gamma_coverage={drc_gamma_coverage} drc_anchor_proto_max={drc_anchor_proto_max} "
            f"drc_quality_quantile={drc_quality_quantile} drc_use_sim_cap={_as_bool(drc_use_sim_cap)} "
            f"drc_sim_cap={drc_sim_cap} "
            f"hq_lambda={hq_lambda} hq_norm={hq_norm} hq_safety_floor_ratio={hq_safety_floor_ratio} "
            f"mars_repair_gain_margin={mars_repair_gain_margin} mars_eps_tag={mars_eps_tag} "
            f"mars_eps_detail={mars_eps_detail} mars_eps_ocr={mars_eps_ocr} "
            f"mars_lite_alpha_k64={mars_lite_alpha_k64} mars_lite_beta_k128={mars_lite_beta_k128} "
            f"mars_lite_gamma_k192={mars_lite_gamma_k192} mars_lite_candidate_mult={mars_lite_candidate_mult} "
            f"mars_lite_eps_tag={mars_lite_eps_tag} mars_lite_use_fallback={_as_bool(mars_lite_use_fallback)} "
            f"veto_phi_k64={veto_phi_k64} veto_phi_k128={veto_phi_k128} veto_phi_k192={veto_phi_k192} "
            f"veto_quality_eps={veto_quality_eps} "
            f"rank_veto_config={rank_veto_config} rank_veto_quality_eps={rank_veto_quality_eps} "
            f"rank_veto_detail_protect_q={rank_veto_detail_protect_q} "
            f"rank_veto_ocr_protect_q={rank_veto_ocr_protect_q} "
            f"qsent_budget={qsent_budget} qsent_budget_k64={qsent_budget_k64} "
            f"qsent_budget_k128={qsent_budget_k128} qsent_budget_k192={qsent_budget_k192} "
            f"qsent_use_conf_gate={_as_bool(qsent_use_conf_gate)} qsent_conf_threshold={qsent_conf_threshold} "
            f"qsent_query_mode={qsent_query_mode} qsent_drop_mode={qsent_drop_mode} "
            f"qsent_bmax={qsent_bmax} qsent_gap_lambda={qsent_gap_lambda} "
            f"qsent_stop_token_count={len(qsent_stop_token_ids)} "
            f"qsent_protect_top_attention={qsent_protect_top_attention} "
            f"pact_mode={pact_mode} pact_component_threshold={pact_component_threshold} "
            f"pact_max_components={pact_max_components} pact_relation_top_components={pact_relation_top_components} "
            f"pact_semantic_ratio={pact_semantic_ratio} pact_entity_ratio={pact_entity_ratio} "
            f"pact_relation_ratio={pact_relation_ratio} pact_detail_ratio={pact_detail_ratio} "
            f"pact_normal_semantic_ratio={pact_normal_semantic_ratio} pact_normal_entity_ratio={pact_normal_entity_ratio} "
            f"pact_normal_relation_ratio={pact_normal_relation_ratio} pact_normal_detail_ratio={pact_normal_detail_ratio} "
            f"pact_yesno_semantic_ratio={pact_yesno_semantic_ratio} pact_yesno_entity_ratio={pact_yesno_entity_ratio} "
            f"pact_yesno_relation_ratio={pact_yesno_relation_ratio} pact_yesno_detail_ratio={pact_yesno_detail_ratio} "
            f"pact_ocr_semantic_ratio={pact_ocr_semantic_ratio} pact_ocr_entity_ratio={pact_ocr_entity_ratio} "
            f"pact_ocr_relation_ratio={pact_ocr_relation_ratio} pact_ocr_detail_ratio={pact_ocr_detail_ratio} "
            f"pact_relation_mode_semantic_ratio={pact_relation_mode_semantic_ratio} "
            f"pact_relation_mode_entity_ratio={pact_relation_mode_entity_ratio} "
            f"pact_relation_mode_relation_ratio={pact_relation_mode_relation_ratio} "
            f"pact_relation_mode_detail_ratio={pact_relation_mode_detail_ratio} "
            f"pact_count_semantic_ratio={pact_count_semantic_ratio} pact_count_entity_ratio={pact_count_entity_ratio} "
            f"pact_count_relation_ratio={pact_count_relation_ratio} pact_count_detail_ratio={pact_count_detail_ratio} "
            f"pact_choice_semantic_ratio={pact_choice_semantic_ratio} pact_choice_entity_ratio={pact_choice_entity_ratio} "
            f"pact_choice_relation_ratio={pact_choice_relation_ratio} pact_choice_detail_ratio={pact_choice_detail_ratio}",
            flush=True,
        )


def _as_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}
