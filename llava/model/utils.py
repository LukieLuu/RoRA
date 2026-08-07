import json
import math
import os
import re
import time
import torch
from transformers import AutoConfig

def auto_upgrade(config):
    cfg = AutoConfig.from_pretrained(config)
    if 'llava' in config and 'llava' not in cfg.model_type:
        assert cfg.model_type == 'llama'
        print("You are using newer LLaVA code base, while the checkpoint of v0 is from older code base.")
        print("You must upgrade the checkpoint to the new code base (this can be done automatically).")
        confirm = input("Please confirm that you want to upgrade the checkpoint. [Y/N]")
        if confirm.lower() in ["y", "yes"]:
            print("Upgrading checkpoint...")
            assert len(cfg.architectures) == 1
            setattr(cfg.__class__, "model_type", "llava")
            cfg.architectures[0] = 'LlavaLlamaForCausalLM'
            cfg.save_pretrained(config)
            print("Checkpoint upgraded.")
        else:
            print("Checkpoint upgrade aborted.")
            exit(1)

def HoloV(
    image_tokens,
    attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    *,
    holov_mode="original",
    sor_variant=None,
    sor_max_split_crops=0,
    sor_tau_split=0.55,
    sor_max_quota_shift=2,
    sor_core_keep_ratio=0.60,
    sor_ocr_safe=False,
    tor_variant=None,
    tor_base_grid=4,
    tor_min_leaf_size=8,
    tor_max_leaf_count=16,
    tor_core_keep_ratio=0.50,
    tor_detail_weight=0.35,
    tor_attention_weight=0.45,
    tor_hetero_weight=0.20,
    tor_query_weight=0.0,
    tor_ocr_safe=False,
    tor_virtual_merge=False,
    tor_text_features=None,
    slr_variant=None,
    slr_backbone_tokens=None,
    slr_refine_tokens=16,
    slr_max_refine_parents=2,
    slr_query_weight=0.0,
    slr_ocr_safe=False,
    slr_evidence_floor=0.985,
    slr_text_features=None,
    rb_variant=None,
    rb_base_tokens=128,
    rb_delta_tokens=16,
    rb_trigger_tau=0.60,
    rb_subspace_rank=8,
    rb_use_preproj=True,
    rb_query_weight=0.20,
    rb_detail_weight=0.20,
    rb_residual_weight=0.35,
    rb_leaf_weight=0.10,
    rb_text_features=None,
    rb_pre_projector_tokens=None,
    sgr_variant=None,
    sgr_rank=8,
    sgr_max_swaps=4,
    sgr_eps_rec=0.0,
    sgr_leverage_floor=0.995,
    sgr_holo_floor=0.990,
    sgr_top_p_holov=0.60,
    sgr_top_p_leverage=0.20,
    sgr_top_p_contribution=0.25,
    sgr_top_p_detail=0.15,
    sgr_crop_min_leverage_keep=1,
    sgr_crop_min_contribution_keep=1,
    sgr_eps_band=0.03,
    sgr_subres_candidate_threshold=0.90,
    sgr_detail_candidate_threshold=0.90,
    sgr_w_h=0.30,
    sgr_w_detail=0.30,
    sgr_w_subres=0.25,
    sgr_w_query=0.05,
    sgr_w_leverage=0.10,
    sgr_text_features=None,
    sgr_pre_projector_tokens=None,
    marc_variant=None,
    marc_attention_layers="-9,-5,-2",
    marc_rho_anchor=0.15,
    marc_rho_register=0.20,
    marc_rho_buffer=0.20,
    marc_anchor_position_weight=0.45,
    marc_anchor_stability_weight=0.45,
    marc_register_persistence_weight=0.55,
    marc_register_low_drift_weight=0.45,
    marc_buffer_detail_weight=0.35,
    marc_buffer_subres_weight=0.35,
    marc_buffer_holov_weight=0.20,
    marc_pre_projector_tokens=None,
    marc_multi_attentions=None,
    marc_multi_features=None,
    dpg_variant="product",
    dpg_feature_source="preproj_or_postproj",
    dpg_num_clusters=24,
    dpg_candidate_pool=0,
    dpg_use_global=True,
    dpg_use_uniqueness=True,
    dpg_use_redundancy=True,
    dpg_beam_size=1,
    dpg_pre_projector_tokens=None,
    d2_variant="d2",
    d2_bias_path=None,
    d2_similarity_threshold=0.8,
    d2_pivot_ratio=0.7,
    d2_spatial_weight=0.5,
    d2_l1_weight=0.0,
    d2_div_weight=0.0,
    d2_bias_eps=1e-7,
    d2_grid_size=0,
    stg_variant="stg_balanced",
    stg_attention_layers="-9:-5:-2",
    stg_knn=8,
    stg_num_clusters=24,
    stg_alpha_importance=0.35,
    stg_beta_stability=0.25,
    stg_gamma_backbone=0.25,
    stg_eta_coverage=0.10,
    stg_delta_harmful_redundancy=0.25,
    stg_pre_projector_tokens=None,
    stg_multi_attentions=None,
    argh_variant="argh_balanced",
    argh_attention_layers="-9:-5:-2",
    argh_route_topk=16,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
    argh_alpha_importance=0.20,
    argh_beta_edge=0.30,
    argh_gamma_path=0.25,
    argh_eta_bridge=0.15,
    argh_rho_coverage=0.10,
    argh_delta_route_redundancy=0.10,
    argh_v1_fast_enable_cache=True,
    argh_v1_fast_verify_equivalence=False,
    argh_v1_fast_strict=True,
    argh_v1_fast_extreme_enable_route_sim_cache=True,
    argh_v1_fast_extreme_verify_equivalence=False,
    argh_v1_fast_extreme_strict=True,
    argh_sparse_v1_k_edges=8,
    argh_sparse_v1_hops=2,
    argh_sparse_v1_symmetric=True,
    argh_sparse_v1_remove_repair=True,
    argh_sparse_v1_verify_against_v1=False,
    argh_sparse_v1_strict=False,
    argh_sparse_v1_block_count=0,
    argh_sparse_v1_block_mode="none",
    argh_fast_topk_edges=4,
    argh_fast_flow_steps=2,
    argh_fast_beta_edge=0.30,
    argh_fast_gamma_flow=0.25,
    argh_fast_rho_coverage=0.10,
    argh_fast_delta_redundancy=0.10,
    argh_fast_use_bridge=False,
    argh_fast_flow_norm_mode="plain",
    argh_fast_k_ref=128,
    argh_fast_k_scale_alpha=0.0,
    argh_fast_entropy_damping=False,
    argh_fast_cache_topk_edges=4,
    argh_fast_cache_steps=2,
    argh_fast_cache_lambda=0.10,
    argh_fast_cache_entropy_scale=1.0,
    argh_pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_lite_k_edges=2,
    argh_lite_window_size=16,
    argh_lite_sampling_mode="topk",
    argh_lite_alpha_diversity=0.10,
    argh_lite_core_ratio=0.0,
    argh_lite_candidate_pool=0,
    argh_lite_seed=0,
    argh_lite2_lambda_route=0.05,
    argh_lite2_mu_diversity=0.0,
    argh_lite2_core_ratio=0.80,
    argh_lite2_candidate_multiplier=2,
    argh_lite2_window_size=16,
    argh_lite2_seed=0,
    argh_lite3_lambda_flow=0.01,
    argh_lite3_replace_budget=-1,
    argh_lite3_candidate_multiplier=2,
    argh_lite3_window_size=16,
    argh_lite3_flow_clip=0.05,
    sdhg_alpha=0.65,
    sdhg_local_window=3,
    sdhg_global_anchor_count=0,
    sdhg_uniform_anchor_ratio=0.05,
    sdhg_temperature=0.10,
    t2vp_lambda_lap=0.35,
    t2vp_alpha_grad=0.50,
    t2vp_energy_weight=0.15,
    t2vp_anchor_ratio=0.05,
    otbp_num_anchors=8,
    otbp_sinkhorn_iters=3,
    otbp_epsilon=0.07,
    otbp_alpha_transport=0.55,
    otbp_beta_query=0.25,
    otbp_gamma_diversity=0.20,
    ac2tp_anchor_ratio=0.10,
    ac2tp_alpha=0.50,
    ac2tp_beta=0.30,
    ac2tp_gamma=0.20,
    ac2tp_lambda_lap=0.40,
    ac2tp_lr=0.10,
    bird_rho=0.65,
    bird_steps=3,
    bird_landmarks=8,
    bird_landmark_tau=0.07,
    bird_lambda_local=0.70,
    bird_lambda_sem=0.30,
    bird_detail_ratio=0.15,
    bird_global_weight=0.70,
    bird_residual_weight=0.20,
    bird_seed_weight=0.10,
    bird_nms_radius=1,
    bird_use_nms=True,
    bird_bias_mode="rowcol",
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    sc_core_ratio_k64=0.66,
    sc_core_ratio_k128=0.64,
    sc_core_ratio_k192=0.60,
    sc_core_penalty_eta=0.50,
    sc_leaf_tau=1.0,
    sc_max_quota_shift=2,
    sc_ocr_anchor_ratio=0.05,
    sc_stripe_count=3,
    drc_comp_k64=6,
    drc_comp_k128=16,
    drc_comp_k192=20,
    drc_pool_k64=64,
    drc_pool_k128=96,
    drc_pool_k192=128,
    drc_alpha_quality=0.45,
    drc_beta_novelty=0.40,
    drc_gamma_coverage=0.15,
    drc_anchor_proto_max=64,
    drc_quality_quantile=0.40,
    drc_use_sim_cap=False,
    drc_sim_cap=0.88,
    hq_lambda=0.25,
    hq_norm="rank",
    hq_safety_floor_ratio=0.0,
    mars_repair_gain_margin=0.02,
    mars_eps_tag=0.006,
    mars_eps_detail=0.006,
    mars_eps_ocr=0.006,
    mars_lite_alpha_k64=0.10,
    mars_lite_beta_k64=0.10,
    mars_lite_gamma_k64=0.08,
    mars_lite_eta_k64=0.05,
    mars_lite_protect_top_k64=0.50,
    mars_lite_alpha_k128=0.08,
    mars_lite_beta_k128=0.08,
    mars_lite_gamma_k128=0.06,
    mars_lite_eta_k128=0.04,
    mars_lite_protect_top_k128=0.45,
    mars_lite_alpha_k192=0.06,
    mars_lite_beta_k192=0.10,
    mars_lite_gamma_k192=0.10,
    mars_lite_eta_k192=0.03,
    mars_lite_protect_top_k192=0.40,
    mars_lite_detail_protect_q=0.85,
    mars_lite_ocr_protect_q=0.85,
    mars_lite_candidate_mult=1.5,
    mars_lite_eps_tag=0.006,
    mars_lite_eps_detail=0.006,
    mars_lite_eps_ocr=0.006,
    mars_lite_use_fallback=True,
    veto_phi_k64=0.68,
    veto_phi_k128=0.64,
    veto_phi_k192=0.60,
    veto_protect_top_k64=0.50,
    veto_protect_top_k128=0.45,
    veto_protect_top_k192=0.40,
    veto_max_replace_k64=6,
    veto_max_replace_k128=10,
    veto_max_replace_k192=14,
    veto_detail_protect_q=0.85,
    veto_ocr_protect_q=0.85,
    veto_quality_lambda_h=0.25,
    veto_quality_eps=0.10,
    rank_veto_config="medium",
    rank_veto_detail_protect_q=0.90,
    rank_veto_ocr_protect_q=0.90,
    rank_veto_quality_lambda_h=0.25,
    rank_veto_quality_eps=0.15,
    rank_veto_use_saturation=True,
    qsent_text_features=None,
    qsent_text_token_ids=None,
    qsent_stop_token_ids=None,
    qsent_budget=0,
    qsent_budget_k64=1,
    qsent_budget_k128=3,
    qsent_budget_k192=4,
    qsent_use_conf_gate=False,
    qsent_conf_threshold=0.03,
    qsent_max_query_tokens=8,
    qsent_query_mode="subtoken_max",
    qsent_drop_mode="drop_value",
    qsent_bmax=3,
    qsent_gap_lambda=0.5,
    qsent_protect_core=True,
    qsent_protect_ocr=True,
    qsent_protect_top_attention=0.20,
    frag_support_budget_k64=4,
    frag_support_budget_k128=8,
    frag_support_budget_k192=12,
    frag_ring_radius=1,
    frag_seed_score_quantile=0.70,
    frag_attn_protect_quantile=0.80,
    frag_max_seed_component_size=2,
    frag_max_seed_degree=1,
    frag_protect_core=True,
    frag_protect_ocr=True,
    frag_drop_from_tail_only=True,
    frag_use_context_guard=False,
    pact_mode="normal",
    pact_component_threshold=0.65,
    pact_max_components=8,
    pact_relation_top_components=4,
    pact_semantic_ratio=0.30,
    pact_entity_ratio=0.18,
    pact_relation_ratio=0.08,
    pact_detail_ratio=0.06,
    pact_normal_semantic_ratio=0.30,
    pact_normal_entity_ratio=0.18,
    pact_normal_relation_ratio=0.08,
    pact_normal_detail_ratio=0.06,
    pact_yesno_semantic_ratio=0.36,
    pact_yesno_entity_ratio=0.22,
    pact_yesno_relation_ratio=0.08,
    pact_yesno_detail_ratio=0.03,
    pact_ocr_semantic_ratio=0.25,
    pact_ocr_entity_ratio=0.14,
    pact_ocr_relation_ratio=0.06,
    pact_ocr_detail_ratio=0.15,
    pact_relation_mode_semantic_ratio=0.30,
    pact_relation_mode_entity_ratio=0.18,
    pact_relation_mode_relation_ratio=0.12,
    pact_relation_mode_detail_ratio=0.05,
    pact_count_semantic_ratio=0.34,
    pact_count_entity_ratio=0.22,
    pact_count_relation_ratio=0.08,
    pact_count_detail_ratio=0.04,
    pact_choice_semantic_ratio=0.28,
    pact_choice_entity_ratio=0.17,
    pact_choice_relation_ratio=0.10,
    pact_choice_detail_ratio=0.07,
    prf_prior_dir=None,
    relres_prior_dir=None,
    relobj_prior_dir=None,
    qdh_generic_bias_path=None,
    qdh_heatmap_dir=None,
    qdh_heatmap_limit=0,
    qattn_contexts=None,
    qattn_generic_bias_path=None,
    qattn_heatmap_dir=None,
    qattn_heatmap_limit=0,
    force_indices=None,
    force_indices_json=None,
):
    B, N, D = image_tokens.shape
    device = image_tokens.device
    pruned_image_tokens_list = []
    mode = str(holov_mode or "original").lower()
    if mode in {"rb", "rb_holov", "cond_budget"} and B > 1:
        raise ValueError("RB-HoloV uses dynamic visual token lengths and currently requires batch_size=1.")

    for b in range(B):
        image_token = image_tokens[b]  # [N, D]
        image_attention = attention[b]  # [N]
        dynamic_output = False
        if mode in {"none", "base", "base_same_wrapper", "no_prune", "unpruned"}:
            selected = torch.arange(N, device=device, dtype=torch.long)
            dynamic_output = True
        elif mode in {"force_indices", "forced_indices", "forced"}:
            selected = _force_indices_select_indices(
                image_token,
                new_image_token_num,
                force_indices=force_indices,
                force_indices_json=force_indices_json,
                batch_index=b,
                batch_size=B,
            )
        elif mode in {"original", "holov", "holov_original"}:
            selected = _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
        elif mode in {"hired", "hired_cls", "hired_topk"}:
            # HiRED for LLaVA-1.5 keeps the top-k ViT patch tokens by CLS attention,
            # then preserves their original spatial/token order.
            keep = max(1, min(int(new_image_token_num), int(image_attention.shape[0])))
            selected = torch.topk(image_attention.float(), k=keep, largest=True).indices.sort().values
        elif mode in {"sor", "sor_holov"}:
            selected = _sor_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                sor_variant=sor_variant,
                max_split_crops=sor_max_split_crops,
                tau_split=sor_tau_split,
                max_quota_shift=sor_max_quota_shift,
                core_keep_ratio=sor_core_keep_ratio,
                ocr_safe=sor_ocr_safe,
            )
        elif mode in {"tor", "tor_holov"}:
            text_feature = _batch_text_features(tor_text_features, b, B)
            selected = _tor_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tor_variant=tor_variant,
                base_grid=tor_base_grid,
                min_leaf_size=tor_min_leaf_size,
                max_leaf_count=tor_max_leaf_count,
                core_keep_ratio=tor_core_keep_ratio,
                detail_weight=tor_detail_weight,
                attention_weight=tor_attention_weight,
                hetero_weight=tor_hetero_weight,
                query_weight=tor_query_weight,
                ocr_safe=tor_ocr_safe,
                virtual_merge=tor_virtual_merge,
                text_features=text_feature,
            )
        elif mode in {"slr", "slr_holov"}:
            text_feature = _batch_text_features(slr_text_features, b, B)
            selected = _slr_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                slr_variant=slr_variant,
                slr_backbone_tokens=slr_backbone_tokens,
                slr_refine_tokens=slr_refine_tokens,
                slr_max_refine_parents=slr_max_refine_parents,
                slr_query_weight=slr_query_weight,
                slr_ocr_safe=slr_ocr_safe,
                slr_evidence_floor=slr_evidence_floor,
                text_features=text_feature,
            )
        elif mode in {"sgr", "sgr_holov"}:
            text_feature = _batch_text_features(sgr_text_features, b, B)
            pre_projector = _batch_text_features(
                sgr_pre_projector_tokens if sgr_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _sgr_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                text_features=text_feature,
                sgr_variant=sgr_variant,
                sgr_rank=sgr_rank,
                sgr_max_swaps=sgr_max_swaps,
                sgr_eps_rec=sgr_eps_rec,
                sgr_leverage_floor=sgr_leverage_floor,
                sgr_holo_floor=sgr_holo_floor,
                sgr_top_p_holov=sgr_top_p_holov,
                sgr_top_p_leverage=sgr_top_p_leverage,
                sgr_top_p_contribution=sgr_top_p_contribution,
                sgr_top_p_detail=sgr_top_p_detail,
                sgr_crop_min_leverage_keep=sgr_crop_min_leverage_keep,
                sgr_crop_min_contribution_keep=sgr_crop_min_contribution_keep,
                sgr_eps_band=sgr_eps_band,
                sgr_subres_candidate_threshold=sgr_subres_candidate_threshold,
                sgr_detail_candidate_threshold=sgr_detail_candidate_threshold,
                sgr_w_h=sgr_w_h,
                sgr_w_detail=sgr_w_detail,
                sgr_w_subres=sgr_w_subres,
                sgr_w_query=sgr_w_query,
                sgr_w_leverage=sgr_w_leverage,
            )
        elif mode in {"marc", "marc_holov"}:
            pre_projector = _batch_text_features(
                marc_pre_projector_tokens if marc_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _marc_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                marc_multi_attentions=_batch_marc_signal(marc_multi_attentions, b, B),
                marc_multi_features=_batch_marc_signal(marc_multi_features, b, B),
                marc_variant=marc_variant,
                marc_attention_layers=marc_attention_layers,
                marc_rho_anchor=marc_rho_anchor,
                marc_rho_register=marc_rho_register,
                marc_rho_buffer=marc_rho_buffer,
                marc_anchor_position_weight=marc_anchor_position_weight,
                marc_anchor_stability_weight=marc_anchor_stability_weight,
                marc_register_persistence_weight=marc_register_persistence_weight,
                marc_register_low_drift_weight=marc_register_low_drift_weight,
                marc_buffer_detail_weight=marc_buffer_detail_weight,
                marc_buffer_subres_weight=marc_buffer_subres_weight,
                marc_buffer_holov_weight=marc_buffer_holov_weight,
            )
        elif mode in {"dpg", "dpg_holov"}:
            pre_projector = _batch_text_features(
                dpg_pre_projector_tokens if dpg_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _dpg_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                dpg_variant=dpg_variant,
                dpg_feature_source=dpg_feature_source,
                dpg_num_clusters=dpg_num_clusters,
                dpg_candidate_pool=dpg_candidate_pool,
                dpg_use_global=dpg_use_global,
                dpg_use_uniqueness=dpg_use_uniqueness,
                dpg_use_redundancy=dpg_use_redundancy,
                dpg_beam_size=dpg_beam_size,
            )
        elif mode.startswith("d2pruner"):
            selected = _d2pruner_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                d2_variant=_d2pruner_variant_from_mode(mode, d2_variant),
                d2_bias_path=d2_bias_path,
                d2_similarity_threshold=d2_similarity_threshold,
                d2_pivot_ratio=d2_pivot_ratio,
                d2_spatial_weight=d2_spatial_weight,
                d2_l1_weight=d2_l1_weight,
                d2_div_weight=d2_div_weight,
                d2_bias_eps=d2_bias_eps,
                d2_grid_size=d2_grid_size,
            )
        elif mode in {"stg", "stg_holov"}:
            pre_projector = _batch_text_features(
                stg_pre_projector_tokens if stg_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _stg_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                stg_multi_attentions=_batch_marc_signal(stg_multi_attentions, b, B),
                stg_variant=stg_variant,
                stg_attention_layers=stg_attention_layers,
                stg_knn=stg_knn,
                stg_num_clusters=stg_num_clusters,
                stg_alpha_importance=stg_alpha_importance,
                stg_beta_stability=stg_beta_stability,
                stg_gamma_backbone=stg_gamma_backbone,
                stg_eta_coverage=stg_eta_coverage,
                stg_delta_harmful_redundancy=stg_delta_harmful_redundancy,
            )
        elif mode in {"sdhg", "sdhg_holov"}:
            selected = _sdhg_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                sdhg_alpha=sdhg_alpha,
                sdhg_local_window=sdhg_local_window,
                sdhg_global_anchor_count=sdhg_global_anchor_count,
                sdhg_uniform_anchor_ratio=sdhg_uniform_anchor_ratio,
                sdhg_temperature=sdhg_temperature,
            )
        elif mode in {"t2vp", "t2vp_holov"}:
            selected = _t2vp_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                t2vp_lambda_lap=t2vp_lambda_lap,
                t2vp_alpha_grad=t2vp_alpha_grad,
                t2vp_energy_weight=t2vp_energy_weight,
                t2vp_anchor_ratio=t2vp_anchor_ratio,
            )
        elif mode in {"otbp", "otbp_holov"}:
            selected = _otbp_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                text_features=holov_text_features[b] if "holov_text_features" in locals() and isinstance(holov_text_features, list) and len(holov_text_features) == B else None,
                otbp_num_anchors=otbp_num_anchors,
                otbp_sinkhorn_iters=otbp_sinkhorn_iters,
                otbp_epsilon=otbp_epsilon,
                otbp_alpha_transport=otbp_alpha_transport,
                otbp_beta_query=otbp_beta_query,
                otbp_gamma_diversity=otbp_gamma_diversity,
            )
        elif mode in {"ac2tp", "ac2tp_holov"}:
            selected = _ac2tp_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                ac2tp_anchor_ratio=ac2tp_anchor_ratio,
                ac2tp_alpha=ac2tp_alpha,
                ac2tp_beta=ac2tp_beta,
                ac2tp_gamma=ac2tp_gamma,
                ac2tp_lambda_lap=ac2tp_lambda_lap,
                ac2tp_lr=ac2tp_lr,
            )
        elif mode in {"bird", "bird_holov"}:
            selected = _bird_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                bird_rho=bird_rho,
                bird_steps=bird_steps,
                bird_landmarks=bird_landmarks,
                bird_landmark_tau=bird_landmark_tau,
                bird_lambda_local=bird_lambda_local,
                bird_lambda_sem=bird_lambda_sem,
                bird_detail_ratio=bird_detail_ratio,
                bird_global_weight=bird_global_weight,
                bird_residual_weight=bird_residual_weight,
                bird_seed_weight=bird_seed_weight,
                bird_nms_radius=bird_nms_radius,
                bird_use_nms=bird_use_nms,
                bird_bias_mode=bird_bias_mode,
            )
        elif mode in {"tag", "tag_holov"}:
            selected = _tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
            )
        elif mode in {
            "tag_v2_global_detail",
            "tag_v2_global_first_detail_repair",
            "tag_v2_global_only",
            "tag_v2_g112_d12_seedonly",
            "tag_v2_g104_d16_seedonly",
            "tag_v2_g96_d24_seedonly",
            "tag_v2_g104_d16_support1",
            "tag_v2_g108_d12_contrast4",
        }:
            selected = _tag_v2_global_detail_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v2_variant=mode,
            )
        elif mode in {
            "tag_v3_object_guard",
            "tag_v3_global_obj_refill8",
            "tag_v3_global_obj_refill16",
            "tag_v3_obj24_g96_fill8",
            "tag_v3_global_relaxed_quota",
        }:
            selected = _tag_v3_object_guard_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v3_variant=mode,
            )
        elif mode in {
            "tag_v4_random_sentinel",
            "tag_v4_obj24_g96_lowscore_rand8",
            "tag_v4_obj24_g96_lowscore_rand12",
            "tag_v4_obj24_g96_far_rand8",
            "tag_v4_obj24_g96_ring_rand8",
            "tag_v4_obj24_g96_hybrid_rand8",
        }:
            selected = _tag_v4_random_sentinel_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v4_variant=mode,
            )
        elif mode in {
            "tag_v4_structlow_sentinel",
            "tag_v4_obj24_g96_structlow_r12",
        }:
            selected = _tag_v4_structlow_sentinel_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v4_variant=mode,
            )
        elif mode in {
            "tag_v5_rags",
            "tag_v5_rags_g80_tag40_f8",
            "tag_v5_rags_g72_tag48_f8",
            "tag_v5_rags_g88_tag32_f8",
        }:
            selected = _tag_v5_rags_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v5_variant=mode,
            )
        elif mode in {
            "tag_v5b_holoquota_tag",
            "tag_v5b_obj24_hq52_low12_tag32_f8",
            "tag_v5b_obj24_hq60_low12_tag24_f8",
            "tag_v5b_obj20_hq60_low12_tag28_f8",
        }:
            selected = _tag_v5b_holoquota_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_v5b_variant=mode,
            )
        elif mode in {
            "holocore_tag_supplement",
            "holocore64_tag64_tagv3_obj24_g96_fill8",
            "holocore80_tag48_tagv3_obj24_g96_fill8",
            "holocore96_tag32_tagv3_obj24_g96_fill8",
            "holocore112_tag16_tagv3_obj24_g96_fill8",
        }:
            selected = _holocore_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                holocore_variant=mode,
            )
        elif mode in {
            "globalcore_tag_supplement",
            "globalcore_dartlite112_tag16",
            "globalcore_vzipmedoid112_tag16",
            "globalcore_lifestable112_tag16",
        }:
            selected = _globalcore_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                globalcore_variant=mode,
                lifecycle_features=_batch_marc_signal(marc_multi_features, b, B),
            )
        elif mode in {
            "supportcore_tag",
            "supportcore_bisc112_tag16_v1",
            "supportcore_bisc112_tag16_v2",
            "supportcore_bisc112_tag16_v3",
            "supportcore_tiered112_tag16_v1",
            "supportcore_rel112_tag16_v1",
            "supportcore_hbtail112_tag16_v1",
        }:
            selected = _supportcore_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                supportcore_variant=mode,
            )
        elif mode in {
            "supportcore_goal_v2",
            "supportcore_goal_v2_celladaptive112_tag16",
            "supportcore_goal_v2_budgetstable112_tag16",
            "supportcore_goal_v2_reservoir112_tag16",
            "supportcore_goal_v2_relpos112_tag16",
            "supportcore_goal_v2_anchorcluster112_tag16",
            "supportcore_goal_v2_hybrid112_tag16",
        }:
            selected = _supportcore_goal_v2_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                supportcore_variant=mode,
            )
        elif mode in _R2C_TAG_ALIASES:
            selected = _r2c_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                r2c_variant=mode,
            )
        elif mode in _PRF_TAG_ALIASES:
            selected = _prf_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                prf_variant=mode,
                prf_prior_dir=prf_prior_dir,
            )
        elif mode in _RELRES_TAG_ALIASES:
            selected = _relres_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                relres_variant=mode,
                relres_prior_dir=relres_prior_dir,
            )
        elif mode in _RELOBJ_RATIO_ALIASES:
            selected = _relobj_ratio_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                relobj_variant=mode,
                relobj_prior_dir=relobj_prior_dir,
            )
        elif mode in _QATTN_QFLOW_ALIASES:
            qctx = None
            if isinstance(qattn_contexts, (list, tuple)):
                if b < len(qattn_contexts):
                    qctx = qattn_contexts[b]
            elif isinstance(qattn_contexts, dict):
                qctx = qattn_contexts
            selected = _qattn_qflow_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                qattn_variant=mode,
                qattn_context=qctx,
                qattn_generic_bias_path=qattn_generic_bias_path,
                qattn_heatmap_dir=qattn_heatmap_dir,
                qattn_heatmap_limit=qattn_heatmap_limit,
            )
        elif mode in _QDH_QFLOW_ALIASES:
            selected = _qdh_qflow_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                qdh_variant=mode,
                qdh_generic_bias_path=qdh_generic_bias_path,
                qdh_heatmap_dir=qdh_heatmap_dir,
                qdh_heatmap_limit=qdh_heatmap_limit,
            )
        elif mode in {
            "ds_bce_tag",
            "ds_bce_tag_balanced",
            "ds_bce_tag_support_heavy",
            "ds_bce_tag_pure",
            "ds_bce_tag_support_only",
            "ds_bce_tag_low_only",
            "ds_bce_tag_random_contrast",
        }:
            selected = _ds_bce_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                ds_bce_variant=mode,
            )
        elif mode in {
            "qsent_tag",
            "qsent_tag_holov",
            "query_sentinel_tag",
            "qsent_tag_current",
            "qsent_tag_obj_b1",
            "qsent_tag_obj_b2",
            "qsent_tag_obj_b3",
            "qsent_tag_obj_adaptive_bmax3",
            "qsent_tag_obj_adaptive_safe_drop",
            "qsent_tag_objrel_gqa_b3",
        }:
            text_feature = _batch_text_features(qsent_text_features, b, B)
            text_token_ids = _batch_text_features(qsent_text_token_ids, b, B)
            mode_query = qsent_query_mode
            mode_drop = qsent_drop_mode
            mode_budget = qsent_budget
            mode_bmax = qsent_bmax
            if mode == "qsent_tag_current":
                mode_query = "subtoken_max"
            elif mode == "qsent_tag_obj_b1":
                mode_query = "object_proxy"
                mode_budget = 1
            elif mode == "qsent_tag_obj_b2":
                mode_query = "object_proxy"
                mode_budget = 2
            elif mode == "qsent_tag_obj_b3":
                mode_query = "object_proxy"
                mode_budget = 3
            elif mode == "qsent_tag_obj_adaptive_bmax3":
                mode_query = "object_adaptive"
                mode_budget = 3
                mode_bmax = 3
            elif mode == "qsent_tag_obj_adaptive_safe_drop":
                mode_query = "object_safe"
                mode_drop = "safe"
                mode_budget = 3
                mode_bmax = 3
            elif mode == "qsent_tag_objrel_gqa_b3":
                mode_query = "object_relation"
                mode_drop = "safe"
                mode_budget = 3
            selected = _qsent_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                qsent_text_features=text_feature,
                qsent_text_token_ids=text_token_ids,
                qsent_stop_token_ids=qsent_stop_token_ids,
                qsent_budget=mode_budget,
                qsent_budget_k64=qsent_budget_k64,
                qsent_budget_k128=qsent_budget_k128,
                qsent_budget_k192=qsent_budget_k192,
                qsent_use_conf_gate=qsent_use_conf_gate,
                qsent_conf_threshold=qsent_conf_threshold,
                qsent_max_query_tokens=qsent_max_query_tokens,
                qsent_query_mode=mode_query,
                qsent_drop_mode=mode_drop,
                qsent_bmax=mode_bmax,
                qsent_gap_lambda=qsent_gap_lambda,
                qsent_protect_core=qsent_protect_core,
                qsent_protect_ocr=qsent_protect_ocr,
                qsent_protect_top_attention=qsent_protect_top_attention,
            )
        elif mode in {"frag_tag_lite", "frag_tag_lite_holov", "frag_lite"}:
            selected = _frag_tag_lite_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                frag_support_budget_k64=frag_support_budget_k64,
                frag_support_budget_k128=frag_support_budget_k128,
                frag_support_budget_k192=frag_support_budget_k192,
                frag_ring_radius=frag_ring_radius,
                frag_seed_score_quantile=frag_seed_score_quantile,
                frag_attn_protect_quantile=frag_attn_protect_quantile,
                frag_max_seed_component_size=frag_max_seed_component_size,
                frag_max_seed_degree=frag_max_seed_degree,
                frag_protect_core=frag_protect_core,
                frag_protect_ocr=frag_protect_ocr,
                frag_drop_from_tail_only=frag_drop_from_tail_only,
                frag_use_context_guard=frag_use_context_guard,
            )
        elif mode in {"sc_tag", "sc_tag_holov", "stable_core_tag", "stable_core_tag_holov"}:
            selected = _sc_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                sc_core_ratio_k64=sc_core_ratio_k64,
                sc_core_ratio_k128=sc_core_ratio_k128,
                sc_core_ratio_k192=sc_core_ratio_k192,
                sc_core_penalty_eta=sc_core_penalty_eta,
                sc_leaf_tau=sc_leaf_tau,
                sc_max_quota_shift=sc_max_quota_shift,
                sc_ocr_anchor_ratio=sc_ocr_anchor_ratio,
                sc_stripe_count=sc_stripe_count,
            )
        elif mode in {"drc_tag", "drc_tag_holov"}:
            selected = _drc_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                drc_comp_k64=drc_comp_k64,
                drc_comp_k128=drc_comp_k128,
                drc_comp_k192=drc_comp_k192,
                drc_pool_k64=drc_pool_k64,
                drc_pool_k128=drc_pool_k128,
                drc_pool_k192=drc_pool_k192,
                drc_alpha_quality=drc_alpha_quality,
                drc_beta_novelty=drc_beta_novelty,
                drc_gamma_coverage=drc_gamma_coverage,
                drc_anchor_proto_max=drc_anchor_proto_max,
                drc_quality_quantile=drc_quality_quantile,
                drc_use_sim_cap=drc_use_sim_cap,
                drc_sim_cap=drc_sim_cap,
            )
        elif mode in {"hq_tag", "hq_tag_holov", "holov_quota_tag_rerank"}:
            selected = _hq_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                hq_lambda=hq_lambda,
                hq_norm=hq_norm,
                hq_safety_floor_ratio=hq_safety_floor_ratio,
            )
        elif mode in {"mars_tag_safe", "mars_tag_safe_holov"}:
            selected = _mars_tag_safe_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                mars_repair_gain_margin=mars_repair_gain_margin,
                mars_eps_tag=mars_eps_tag,
                mars_eps_detail=mars_eps_detail,
                mars_eps_ocr=mars_eps_ocr,
            )
        elif mode in {"mars_tag_lite_safe", "mars_tag_lite_safe_holov", "mars_tag_lite"}:
            selected = _mars_tag_lite_safe_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                mars_lite_alpha_k64=mars_lite_alpha_k64,
                mars_lite_beta_k64=mars_lite_beta_k64,
                mars_lite_gamma_k64=mars_lite_gamma_k64,
                mars_lite_eta_k64=mars_lite_eta_k64,
                mars_lite_protect_top_k64=mars_lite_protect_top_k64,
                mars_lite_alpha_k128=mars_lite_alpha_k128,
                mars_lite_beta_k128=mars_lite_beta_k128,
                mars_lite_gamma_k128=mars_lite_gamma_k128,
                mars_lite_eta_k128=mars_lite_eta_k128,
                mars_lite_protect_top_k128=mars_lite_protect_top_k128,
                mars_lite_alpha_k192=mars_lite_alpha_k192,
                mars_lite_beta_k192=mars_lite_beta_k192,
                mars_lite_gamma_k192=mars_lite_gamma_k192,
                mars_lite_eta_k192=mars_lite_eta_k192,
                mars_lite_protect_top_k192=mars_lite_protect_top_k192,
                mars_lite_detail_protect_q=mars_lite_detail_protect_q,
                mars_lite_ocr_protect_q=mars_lite_ocr_protect_q,
                mars_lite_candidate_mult=mars_lite_candidate_mult,
                mars_lite_eps_tag=mars_lite_eps_tag,
                mars_lite_eps_detail=mars_lite_eps_detail,
                mars_lite_eps_ocr=mars_lite_eps_ocr,
                mars_lite_use_fallback=mars_lite_use_fallback,
            )
        elif mode in {"veto_tag", "veto_tag_holov"}:
            selected = _veto_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                veto_phi_k64=veto_phi_k64,
                veto_phi_k128=veto_phi_k128,
                veto_phi_k192=veto_phi_k192,
                veto_protect_top_k64=veto_protect_top_k64,
                veto_protect_top_k128=veto_protect_top_k128,
                veto_protect_top_k192=veto_protect_top_k192,
                veto_max_replace_k64=veto_max_replace_k64,
                veto_max_replace_k128=veto_max_replace_k128,
                veto_max_replace_k192=veto_max_replace_k192,
                veto_detail_protect_q=veto_detail_protect_q,
                veto_ocr_protect_q=veto_ocr_protect_q,
                veto_quality_lambda_h=veto_quality_lambda_h,
                veto_quality_eps=veto_quality_eps,
            )
        elif mode in {"rank_veto_tag", "rank_veto_tag_holov"}:
            selected = _rank_veto_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                rank_veto_config=rank_veto_config,
                rank_veto_detail_protect_q=rank_veto_detail_protect_q,
                rank_veto_ocr_protect_q=rank_veto_ocr_protect_q,
                rank_veto_quality_lambda_h=rank_veto_quality_lambda_h,
                rank_veto_quality_eps=rank_veto_quality_eps,
                rank_veto_use_saturation=rank_veto_use_saturation,
            )
        elif mode in {"pact_tag", "pact_tag_holov", "pact", "pact_holov"}:
            selected = _pact_tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                pact_mode=pact_mode,
                pact_component_threshold=pact_component_threshold,
                pact_max_components=pact_max_components,
                pact_relation_top_components=pact_relation_top_components,
                pact_semantic_ratio=pact_semantic_ratio,
                pact_entity_ratio=pact_entity_ratio,
                pact_relation_ratio=pact_relation_ratio,
                pact_detail_ratio=pact_detail_ratio,
                pact_normal_semantic_ratio=pact_normal_semantic_ratio,
                pact_normal_entity_ratio=pact_normal_entity_ratio,
                pact_normal_relation_ratio=pact_normal_relation_ratio,
                pact_normal_detail_ratio=pact_normal_detail_ratio,
                pact_yesno_semantic_ratio=pact_yesno_semantic_ratio,
                pact_yesno_entity_ratio=pact_yesno_entity_ratio,
                pact_yesno_relation_ratio=pact_yesno_relation_ratio,
                pact_yesno_detail_ratio=pact_yesno_detail_ratio,
                pact_ocr_semantic_ratio=pact_ocr_semantic_ratio,
                pact_ocr_entity_ratio=pact_ocr_entity_ratio,
                pact_ocr_relation_ratio=pact_ocr_relation_ratio,
                pact_ocr_detail_ratio=pact_ocr_detail_ratio,
                pact_relation_mode_semantic_ratio=pact_relation_mode_semantic_ratio,
                pact_relation_mode_entity_ratio=pact_relation_mode_entity_ratio,
                pact_relation_mode_relation_ratio=pact_relation_mode_relation_ratio,
                pact_relation_mode_detail_ratio=pact_relation_mode_detail_ratio,
                pact_count_semantic_ratio=pact_count_semantic_ratio,
                pact_count_entity_ratio=pact_count_entity_ratio,
                pact_count_relation_ratio=pact_count_relation_ratio,
                pact_count_detail_ratio=pact_count_detail_ratio,
                pact_choice_semantic_ratio=pact_choice_semantic_ratio,
                pact_choice_entity_ratio=pact_choice_entity_ratio,
                pact_choice_relation_ratio=pact_choice_relation_ratio,
                pact_choice_detail_ratio=pact_choice_detail_ratio,
            )
        elif mode in {"argh", "argh_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_variant=argh_variant,
                argh_attention_layers=argh_attention_layers,
                argh_route_topk=argh_route_topk,
                argh_num_clusters=argh_num_clusters,
                argh_dense_max_tokens=argh_dense_max_tokens,
                argh_alpha_importance=argh_alpha_importance,
                argh_beta_edge=argh_beta_edge,
                argh_gamma_path=argh_gamma_path,
                argh_eta_bridge=argh_eta_bridge,
                argh_rho_coverage=argh_rho_coverage,
                argh_delta_route_redundancy=argh_delta_route_redundancy,
            )
        elif mode in {"argh_v1_fast", "argh_v1_fast_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_select_indices_fast_exact(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_variant=argh_variant,
                argh_attention_layers=argh_attention_layers,
                argh_route_topk=argh_route_topk,
                argh_num_clusters=argh_num_clusters,
                argh_dense_max_tokens=argh_dense_max_tokens,
                argh_alpha_importance=argh_alpha_importance,
                argh_beta_edge=argh_beta_edge,
                argh_gamma_path=argh_gamma_path,
                argh_eta_bridge=argh_eta_bridge,
                argh_rho_coverage=argh_rho_coverage,
                argh_delta_route_redundancy=argh_delta_route_redundancy,
                argh_v1_fast_enable_cache=argh_v1_fast_enable_cache,
                argh_v1_fast_verify_equivalence=argh_v1_fast_verify_equivalence,
                argh_v1_fast_strict=argh_v1_fast_strict,
            )
        elif mode in {"argh_v1_fast_extreme", "argh_v1_fast_extreme_holov", "argh_v1_fast_extream", "argh_v1_fast_extream_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_select_indices_fast_extreme_exact(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_variant=argh_variant,
                argh_attention_layers=argh_attention_layers,
                argh_route_topk=argh_route_topk,
                argh_num_clusters=argh_num_clusters,
                argh_dense_max_tokens=argh_dense_max_tokens,
                argh_alpha_importance=argh_alpha_importance,
                argh_beta_edge=argh_beta_edge,
                argh_gamma_path=argh_gamma_path,
                argh_eta_bridge=argh_eta_bridge,
                argh_rho_coverage=argh_rho_coverage,
                argh_delta_route_redundancy=argh_delta_route_redundancy,
                argh_v1_fast_extreme_enable_route_sim_cache=argh_v1_fast_extreme_enable_route_sim_cache,
                argh_v1_fast_extreme_verify_equivalence=argh_v1_fast_extreme_verify_equivalence,
                argh_v1_fast_extreme_strict=argh_v1_fast_extreme_strict,
            )
        elif mode in {"argh_sparse_v1", "argh_sparse_v1_holov", "argh_v1_fast_ultra", "argh_v1_fast_ultra_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_select_indices_sparse_v1(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_variant=argh_variant,
                argh_attention_layers=argh_attention_layers,
                argh_route_topk=argh_route_topk,
                argh_num_clusters=argh_num_clusters,
                argh_dense_max_tokens=argh_dense_max_tokens,
                argh_alpha_importance=argh_alpha_importance,
                argh_beta_edge=argh_beta_edge,
                argh_gamma_path=argh_gamma_path,
                argh_eta_bridge=argh_eta_bridge,
                argh_rho_coverage=argh_rho_coverage,
                argh_delta_route_redundancy=argh_delta_route_redundancy,
                argh_sparse_v1_k_edges=argh_sparse_v1_k_edges,
                argh_sparse_v1_hops=argh_sparse_v1_hops,
                argh_sparse_v1_symmetric=argh_sparse_v1_symmetric,
                argh_sparse_v1_remove_repair=argh_sparse_v1_remove_repair,
                argh_sparse_v1_verify_against_v1=argh_sparse_v1_verify_against_v1,
                argh_sparse_v1_strict=argh_sparse_v1_strict,
                argh_sparse_v1_block_count=argh_sparse_v1_block_count,
                argh_sparse_v1_block_mode=argh_sparse_v1_block_mode,
            )
        elif mode in {"argh_fast_cache", "argh_fast_cache_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_fast_cache_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                num_patches=num_patches,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_attention_layers=argh_attention_layers,
                argh_fast_cache_topk_edges=argh_fast_cache_topk_edges,
                argh_fast_cache_steps=argh_fast_cache_steps,
                argh_fast_cache_lambda=argh_fast_cache_lambda,
                argh_fast_cache_entropy_scale=argh_fast_cache_entropy_scale,
                argh_dense_max_tokens=argh_dense_max_tokens,
            )
        elif mode in {"argh_fast", "argh_fast_holov", "argh_fast_renorm", "argh_fast_renorm_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            fast_norm_mode = argh_fast_flow_norm_mode
            if mode in {"argh_fast_renorm", "argh_fast_renorm_holov"} and str(fast_norm_mode or "plain").lower() in {"", "plain", "none"}:
                fast_norm_mode = "renorm"
            selected = _argh_fast_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                num_patches=num_patches,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_attention_layers=argh_attention_layers,
                argh_fast_topk_edges=argh_fast_topk_edges,
                argh_fast_flow_steps=argh_fast_flow_steps,
                argh_fast_beta_edge=argh_fast_beta_edge,
                argh_fast_gamma_flow=argh_fast_gamma_flow,
                argh_fast_rho_coverage=argh_fast_rho_coverage,
                argh_fast_delta_redundancy=argh_fast_delta_redundancy,
                argh_fast_use_bridge=argh_fast_use_bridge,
                argh_fast_flow_norm_mode=fast_norm_mode,
                argh_fast_k_ref=argh_fast_k_ref,
                argh_fast_k_scale_alpha=argh_fast_k_scale_alpha,
                argh_fast_entropy_damping=argh_fast_entropy_damping,
                argh_num_clusters=argh_num_clusters,
                argh_dense_max_tokens=argh_dense_max_tokens,
            )

        elif mode in {"argh_lite", "argh_lite_holov"}:
            pre_projector = _batch_text_features(
                argh_pre_projector_tokens if argh_pre_projector_tokens is not None else rb_pre_projector_tokens,
                b,
                B,
            )
            selected = _argh_lite_select_indices(
                image_token,
                image_attention,
                new_image_token_num,
                esp=esp,
                pre_projector_tokens=pre_projector,
                argh_routing_attentions=_batch_marc_signal(argh_routing_attentions, b, B),
                argh_lite_k_edges=argh_lite_k_edges,
                argh_lite_window_size=argh_lite_window_size,
                argh_lite_sampling_mode=argh_lite_sampling_mode,
                argh_lite_alpha_diversity=argh_lite_alpha_diversity,
                argh_lite_core_ratio=argh_lite_core_ratio,
                argh_lite_candidate_pool=argh_lite_candidate_pool,
                argh_lite_seed=argh_lite_seed,
            )
        elif mode in {"argh_lite2", "argh_lite2_holov"}:
            selected = _argh_lite2_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                argh_lite2_lambda_route=argh_lite2_lambda_route,
                argh_lite2_mu_diversity=argh_lite2_mu_diversity,
                argh_lite2_core_ratio=argh_lite2_core_ratio,
                argh_lite2_candidate_multiplier=argh_lite2_candidate_multiplier,
                argh_lite2_window_size=argh_lite2_window_size,
                argh_lite2_seed=argh_lite2_seed,
            )
        elif mode in {"argh_lite3", "argh_lite3_holov"}:
            selected = _argh_lite3_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                argh_lite3_lambda_flow=argh_lite3_lambda_flow,
                argh_lite3_replace_budget=argh_lite3_replace_budget,
                argh_lite3_candidate_multiplier=argh_lite3_candidate_multiplier,
                argh_lite3_window_size=argh_lite3_window_size,
                argh_lite3_flow_clip=argh_lite3_flow_clip,
            )
        elif mode in {"rb", "rb_holov", "cond_budget"}:
            text_feature = _batch_text_features(rb_text_features, b, B)
            pre_projector = _batch_text_features(rb_pre_projector_tokens, b, B)
            selected = _rb_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                rb_mode="cond_budget" if mode == "cond_budget" else "rb",
                rb_variant=rb_variant,
                rb_base_tokens=rb_base_tokens,
                rb_delta_tokens=rb_delta_tokens,
                rb_trigger_tau=rb_trigger_tau,
                rb_subspace_rank=rb_subspace_rank,
                rb_use_preproj=rb_use_preproj,
                rb_query_weight=rb_query_weight,
                rb_detail_weight=rb_detail_weight,
                rb_residual_weight=rb_residual_weight,
                rb_leaf_weight=rb_leaf_weight,
                text_features=text_feature,
                pre_projector_tokens=pre_projector,
            )
            dynamic_output = True
        else:
            raise ValueError(f"Unexpected holov_mode: {holov_mode}")

        if dynamic_output:
            selected = selected.to(device=image_token.device, dtype=torch.long)
            new_image_tokens = image_token[selected] if len(selected) > 0 else image_token[:0]
        else:
            new_image_tokens = _gather_and_pad(image_token, selected, new_image_token_num)
        pruned_image_tokens_list.append(new_image_tokens)

    # Stack batches
    return torch.stack(pruned_image_tokens_list, dim=0).to(image_tokens.dtype)


def _sdhg_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    sdhg_alpha=0.65,
    sdhg_local_window=3,
    sdhg_global_anchor_count=0,
    sdhg_uniform_anchor_ratio=0.05,
    sdhg_temperature=0.10,
):
    del num_patches, sdhg_temperature
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("sdhg", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        return selected
    try:
        attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
        bias = 0.5 * _sota_local_mean(attn, sdhg_local_window) + 0.5 * attn.mean()
        debiased = _minmax(attn / (bias + esp), esp=esp)
        local = _sota_local_mean(debiased, sdhg_local_window)
        score = _minmax(float(sdhg_alpha) * debiased + (1.0 - float(sdhg_alpha)) * local, esp=esp)
        anchors = _sota_anchor_indices(
            image_attention,
            score,
            keep,
            global_anchor_count=sdhg_global_anchor_count,
            uniform_anchor_ratio=sdhg_uniform_anchor_ratio,
        )
        selected = _sota_select_fixed(score, keep, image_attention, anchors)
        _sota_log("sdhg", keep, selected, score, len(anchors), started, "none")
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("sdhg", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        return selected


def _t2vp_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    t2vp_lambda_lap=0.35,
    t2vp_alpha_grad=0.50,
    t2vp_energy_weight=0.15,
    t2vp_anchor_ratio=0.05,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("t2vp", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        return selected
    try:
        attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
        energy = _minmax(image_token.float().norm(dim=1), esp=esp)
        field = attn + float(t2vp_energy_weight) * energy
        field = field + float(t2vp_lambda_lap) * (_sota_local_mean(field, 3) - field)
        grad = _sota_grid_gradient(field)
        score = _minmax(field - float(t2vp_alpha_grad) * grad, esp=esp)
        anchors = _sota_anchor_indices(
            image_attention,
            score,
            keep,
            global_anchor_count=max(1, int(round(keep * float(t2vp_anchor_ratio)))),
            uniform_anchor_ratio=float(t2vp_anchor_ratio),
        )
        selected = _sota_select_fixed(score, keep, image_attention, anchors)
        _sota_log("t2vp", keep, selected, score, len(anchors), started, "none")
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("t2vp", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        return selected


def _otbp_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    text_features=None,
    otbp_num_anchors=8,
    otbp_sinkhorn_iters=3,
    otbp_epsilon=0.07,
    otbp_alpha_transport=0.55,
    otbp_beta_query=0.25,
    otbp_gamma_diversity=0.20,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("otbp", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        return selected
    try:
        anchor_count = max(1, min(int(otbp_num_anchors), n))
        attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
        seed_indices = torch.topk(attn, k=anchor_count).indices
        visual = image_token.float()
        visual = visual / (visual.norm(dim=1, keepdim=True) + esp)
        anchors = visual[seed_indices]
        cost = 1.0 - torch.matmul(visual, anchors.transpose(0, 1)).clamp(-1.0, 1.0)
        kernel = torch.exp(-cost / max(float(otbp_epsilon), float(esp))).clamp_min(esp)
        transport = kernel
        row_target = torch.full((n, 1), 1.0 / n, device=image_token.device, dtype=transport.dtype)
        col_target = torch.full((1, anchor_count), 1.0 / anchor_count, device=image_token.device, dtype=transport.dtype)
        for _ in range(max(1, int(otbp_sinkhorn_iters))):
            transport = transport / (transport.sum(dim=1, keepdim=True) + esp) * row_target
            transport = transport / (transport.sum(dim=0, keepdim=True) + esp) * col_target
        mass = _minmax(transport.sum(dim=1), esp=esp)
        query = _query_relevance(image_token, text_features, esp=esp)
        if query.sum().item() <= esp:
            global_anchor = visual[seed_indices[:1]].mean(dim=0, keepdim=True)
            query = _minmax((visual * global_anchor).sum(dim=1).clamp(-1.0, 1.0), esp=esp)
        density = _sota_local_mean(mass + attn, 3)
        diversity = _minmax(1.0 - density, esp=esp)
        score = _minmax(
            float(otbp_alpha_transport) * mass
            + float(otbp_beta_query) * query
            + float(otbp_gamma_diversity) * diversity,
            esp=esp,
        )
        selected = _sota_select_fixed(score, keep, image_attention, seed_indices.tolist())
        _sota_log("otbp", keep, selected, score, anchor_count, started, "none")
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("otbp", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        return selected


def _ac2tp_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    ac2tp_anchor_ratio=0.10,
    ac2tp_alpha=0.50,
    ac2tp_beta=0.30,
    ac2tp_gamma=0.20,
    ac2tp_lambda_lap=0.40,
    ac2tp_lr=0.10,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("ac2tp", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        return selected
    try:
        attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
        norm = _minmax(image_token.float().norm(dim=1), esp=esp)
        grad = _minmax(_sota_grid_gradient(attn), esp=esp)
        anchor_score = _minmax(
            float(ac2tp_alpha) * attn
            + float(ac2tp_beta) * norm
            + float(ac2tp_gamma) * grad,
            esp=esp,
        )
        laplacian = _sota_local_mean(attn, 3) - attn
        field = _minmax(
            attn + float(ac2tp_beta) * norm + float(ac2tp_lambda_lap) * laplacian,
            esp=esp,
        )
        transport_grad = _sota_grid_gradient(field)
        transport_field = _minmax(field - float(ac2tp_lr) * transport_grad, esp=esp)
        anchor_ratio = max(0.0, float(ac2tp_anchor_ratio))
        anchor_count = max(1, min(keep, int(round(keep * anchor_ratio))))
        anchors = torch.topk(anchor_score, k=min(anchor_count, n)).indices.tolist()
        selected = _sota_select_fixed(transport_field, keep, image_attention, anchors)
        _sota_log("ac2tp", keep, selected, transport_field, len(anchors), started, "none")
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("ac2tp", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        return selected


def _bird_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    bird_rho=0.65,
    bird_steps=3,
    bird_landmarks=8,
    bird_landmark_tau=0.07,
    bird_lambda_local=0.70,
    bird_lambda_sem=0.30,
    bird_detail_ratio=0.15,
    bird_global_weight=0.70,
    bird_residual_weight=0.20,
    bird_seed_weight=0.10,
    bird_nms_radius=1,
    bird_use_nms=True,
    bird_bias_mode="rowcol",
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("bird", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        return selected
    try:
        with torch.no_grad():
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            token = image_token.float()
            norm = _minmax(token.norm(dim=1), esp=esp)
            bias_mode = str(bird_bias_mode or "rowcol").lower()
            if bias_mode == "rowcol":
                bias = _sota_rowcol_bias(attn, esp=esp)
            else:
                bias = torch.zeros_like(attn)
            seed = _minmax(attn + 0.20 * bias, esp=esp)

            residual = _minmax(
                _sota_grid_gradient(attn)
                + _sota_grid_gradient(norm)
                + (norm - _sota_local_mean(norm, 3)).abs(),
                esp=esp,
            )
            detail_count = max(1, min(keep, int(round(keep * max(0.0, float(bird_detail_ratio))))))
            detail_anchors = torch.topk(residual, k=min(detail_count, n)).indices.tolist()

            landmark_count = max(1, min(int(bird_landmarks), n))
            landmark_indices = torch.topk(seed, k=landmark_count).indices
            semantic = _bird_landmark_message(token, seed, landmark_indices, tau=bird_landmark_tau, esp=esp)

            field = seed
            rho = min(1.0, max(0.0, float(bird_rho)))
            local_weight = max(0.0, float(bird_lambda_local))
            sem_weight = max(0.0, float(bird_lambda_sem))
            mix_total = max(float(esp), local_weight + sem_weight)
            local_weight = local_weight / mix_total
            sem_weight = sem_weight / mix_total
            for _ in range(max(1, int(bird_steps))):
                local = _sota_local_mean(field, 3)
                propagated = local_weight * local + sem_weight * semantic
                field = _minmax(rho * field + (1.0 - rho) * propagated, esp=esp)

            score = _minmax(
                float(bird_global_weight) * field
                + float(bird_residual_weight) * residual
                + float(bird_seed_weight) * seed,
                esp=esp,
            )
            if _as_bool_like(bird_use_nms):
                selected = _sota_select_grid_nms(
                    score,
                    keep,
                    image_attention,
                    detail_anchors,
                    radius=max(0, int(bird_nms_radius)),
                )
            else:
                selected = _sota_select_fixed(score, keep, image_attention, detail_anchors)
        _sota_log("bird", keep, selected, score, len(detail_anchors), started, "none")
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("bird", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        return selected


def _tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    text_features=None,
    return_metadata=False,
):
    del num_patches, tag_max_quota_shift
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        print("[TAG-HoloV] leaf_count=1 core_count=0 ocr_leaf_count=0 avg_leaf_size=0.000", flush=True)
        if return_metadata:
            meta = _tag_make_metadata(
                n,
                image_token.device,
                image_attention.float(),
                image_attention.float(),
                torch.zeros(n, device=image_token.device),
                torch.zeros(n, device=image_token.device),
                [],
                rows=1,
                cols=n,
                core=[],
                stripe_picks=[],
                selected=selected,
                root_grid=tag_root_grid,
                esp=esp,
            )
            return selected, meta
        return selected
    try:
        with torch.no_grad():
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            token = image_token.float()
            norm = _minmax(token.norm(dim=1), esp=esp)
            local_attn = _sota_local_mean(attn, 3)
            local_norm = _sota_local_mean(norm, 3)
            detail = _minmax(
                _sota_grid_gradient(attn)
                + _sota_grid_gradient(norm)
                + (norm - local_norm).abs(),
                esp=esp,
            )
            hetero = _minmax((attn - local_attn).abs() + detail, esp=esp)
            ocr_proxy = _minmax(_sota_grid_gradient(attn + norm) + detail, esp=esp)
            query = _tag_query_score(token, text_features, esp=esp)
            risk = _minmax(
                0.55 * attn
                + float(tag_detail_weight) * detail
                + float(tag_hetero_weight) * hetero
                + float(tag_ocr_weight) * ocr_proxy
                + float(tag_query_weight) * query,
                esp=esp,
            )
            score = _minmax(0.70 * attn + 0.30 * risk + 0.15 * detail, esp=esp)
            rows, cols = _sota_grid_shape(n)
            target_leaf_count = int(tag_max_leaf_count or 0)
            if target_leaf_count <= 0:
                target_leaf_count = max(8, min(24, int(round(keep / 8.0))))
            leaves = _tag_build_leaves(
                n,
                rows,
                cols,
                risk,
                detail,
                root_grid=tag_root_grid,
                max_leaf_count=target_leaf_count,
                max_split_depth=tag_max_split_depth,
                min_leaf_tokens=tag_min_leaf_tokens,
            )
            core_count = max(0, min(keep, int(round(keep * max(0.0, min(1.0, float(tag_core_ratio)))))))
            core = []
            if core_count > 0:
                core = [int(idx) for idx in torch.topk(attn, k=min(core_count, n)).indices.tolist()]
            quotas = _tag_allocate_leaf_quotas(
                leaves,
                n,
                cols,
                risk,
                keep - len(core),
                excluded=set(core),
                eps=float(esp),
            )
            selected = list(core)
            seen = set(selected)
            stripe_picks = []
            ocr_leaf_count = 0
            use_ocr = _as_bool_like(tag_use_ocr_safe)
            for leaf, quota in zip(leaves, quotas):
                quota = int(quota)
                if quota <= 0:
                    continue
                leaf_indices = _tag_leaf_indices(leaf, n, cols)
                candidates = [idx for idx in leaf_indices if idx not in seen]
                if not candidates:
                    continue
                if use_ocr and float(ocr_proxy[torch.tensor(candidates, device=ocr_proxy.device)].mean().item()) > 0.35:
                    stripe = _tag_stripe_select(
                        leaf,
                        candidates,
                        score,
                        n,
                        cols,
                        quota,
                        stripe_count=tag_stripe_count,
                    )
                    ocr_leaf_count += 1 if stripe else 0
                    for idx in stripe:
                        if idx not in seen:
                            selected.append(idx)
                            seen.add(idx)
                            stripe_picks.append(int(idx))
                        if len(selected) >= keep or sum(1 for item in selected if item in candidates) >= quota:
                            break
                if len(selected) >= keep:
                    break
                leaf_need = max(0, quota - sum(1 for item in selected if item in candidates))
                if leaf_need > 0:
                    order = sorted(candidates, key=lambda idx: float(score[int(idx)].item()), reverse=True)
                    for idx in order:
                        if idx in seen:
                            continue
                        selected.append(idx)
                        seen.add(idx)
                        leaf_need -= 1
                        if leaf_need <= 0 or len(selected) >= keep:
                            break
                if len(selected) >= keep:
                    break
            selected = _sota_select_fixed(score, keep, image_attention, selected)
            if return_metadata:
                meta = _tag_make_metadata(
                    n,
                    image_token.device,
                    attn,
                    score,
                    detail,
                    ocr_proxy,
                    leaves,
                    rows=rows,
                    cols=cols,
                    core=core,
                    stripe_picks=stripe_picks,
                    selected=selected,
                    root_grid=tag_root_grid,
                    esp=esp,
                )
        _sota_log("tag", keep, selected, score, core_count, started, "none")
        avg_leaf_size = sum(len(_tag_leaf_indices(leaf, n, cols)) for leaf in leaves) / max(1, len(leaves))
        print(
            "[TAG-HoloV] "
            f"leaf_count={len(leaves)} core_count={core_count} "
            f"ocr_leaf_count={ocr_leaf_count} avg_leaf_size={avg_leaf_size:.3f}",
            flush=True,
        )
        if return_metadata:
            return selected, meta
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        print("[TAG-HoloV] leaf_count=0 core_count=0 ocr_leaf_count=0 avg_leaf_size=0.000", flush=True)
        if return_metadata:
            meta = _tag_make_metadata(
                n,
                image_token.device,
                image_attention.float(),
                image_attention.float(),
                torch.zeros(n, device=image_token.device),
                torch.zeros(n, device=image_token.device),
                [],
                rows=1,
                cols=n,
                core=[],
                stripe_picks=[],
                selected=selected,
                root_grid=tag_root_grid,
                esp=esp,
            )
            return selected, meta
        return selected


def _ds_bce_8neighbor_similarity(image_token, rows, cols, esp=1e-6):
    token = image_token.float()
    n = int(token.shape[0])
    device = token.device
    rows = int(rows)
    cols = int(cols)
    if rows <= 0 or cols <= 0 or rows * cols < n:
        rows, cols = _sota_grid_shape(n)
    z = token / (token.norm(dim=-1, keepdim=True).clamp_min(float(esp)))
    ids = torch.arange(n, device=device)
    row_ids = ids // cols
    col_ids = ids % cols
    sim_parts = []
    idx_parts = []
    valid_parts = []
    for dr, dc in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]:
        nr = row_ids + int(dr)
        nc = col_ids + int(dc)
        raw_neigh = nr * cols + nc
        valid = (nr >= 0) & (nr < rows) & (nc >= 0) & (nc < cols) & (raw_neigh >= 0) & (raw_neigh < n)
        neigh = raw_neigh.clamp(0, max(0, n - 1)).long()
        sim = (z * z[neigh]).sum(dim=-1)
        sim_parts.append(torch.where(valid, sim, torch.zeros_like(sim)))
        idx_parts.append(neigh)
        valid_parts.append(valid)
    return torch.stack(sim_parts, dim=-1), torch.stack(idx_parts, dim=-1), torch.stack(valid_parts, dim=-1)


def _ds_bce_variant_params(variant, keep):
    variant = str(variant or "balanced").lower()
    params = {
        "a": 1,
        "b": 1,
        "expand_ratio": 0.8,
        "seed_mode": "balanced",
        "contrast_mode": "low",
        "drop_name": variant,
    }
    if variant in {"ds_bce_tag_balanced", "balanced"}:
        pass
    elif variant in {"ds_bce_tag_support_heavy", "support_heavy"}:
        params["a"] = 2
        params["b"] = 1
    elif variant in {"ds_bce_tag_pure", "pure"}:
        params["seed_mode"] = "detail_only"
    elif variant in {"ds_bce_tag_support_only", "support_only"}:
        params["a"] = 2
        params["b"] = 0
    elif variant in {"ds_bce_tag_low_only", "low_only", "contrast_only"}:
        params["a"] = 0
        params["b"] = 1
    elif variant in {"ds_bce_tag_random_contrast", "random_contrast"}:
        params["contrast_mode"] = "random"
    params["n_seed"] = max(1, int((int(keep) * float(params["expand_ratio"])) // max(1, 1 + params["a"] + params["b"])))
    return params


def _ds_bce_coords(idx, cols):
    return int(idx) // int(cols), int(idx) % int(cols)


def _ds_bce_nms_ok(idx, selected, cols, radius):
    if int(radius) <= 0:
        return True
    row, col = _ds_bce_coords(idx, cols)
    for old in selected:
        old_row, old_col = _ds_bce_coords(old, cols)
        if abs(row - old_row) <= int(radius) and abs(col - old_col) <= int(radius):
            return False
    return True


def _ds_bce_balanced_seeds(seed_score, total, rows, cols, coarse_grid=4, nms_radius=1):
    total = max(1, min(int(total), int(seed_score.numel())))
    coarse_grid = max(1, int(coarse_grid or 4))
    per_cell_cap = max(1, int(math.ceil(float(total) / float(coarse_grid * coarse_grid))))
    order = torch.argsort(seed_score.float(), descending=True).tolist()
    selected = []
    cell_counts = [0 for _ in range(coarse_grid * coarse_grid)]
    for idx in order:
        row, col = _ds_bce_coords(idx, cols)
        cell = min(coarse_grid - 1, int(row * coarse_grid / max(1, int(rows)))) * coarse_grid + min(
            coarse_grid - 1,
            int(col * coarse_grid / max(1, int(cols))),
        )
        if cell_counts[cell] >= per_cell_cap:
            continue
        if not _ds_bce_nms_ok(idx, selected, cols, nms_radius):
            continue
        selected.append(int(idx))
        cell_counts[cell] += 1
        if len(selected) >= total:
            break
    if len(selected) < total:
        for idx in order:
            if int(idx) in selected:
                continue
            if not _ds_bce_nms_ok(idx, selected, cols, nms_radius):
                continue
            selected.append(int(idx))
            if len(selected) >= total:
                break
    if len(selected) < total:
        for idx in order:
            if int(idx) not in selected:
                selected.append(int(idx))
            if len(selected) >= total:
                break
    return selected


def _ds_bce_fill_order(score, selected_set, rows, cols, coarse_grid=4, saturation_gamma=1.0):
    device = score.device
    coarse_grid = max(1, int(coarse_grid or 4))
    selected_mask = torch.zeros(int(score.numel()), device=device, dtype=torch.bool)
    if selected_set:
        selected_mask[torch.tensor(sorted(selected_set), device=device, dtype=torch.long)] = True
    cell_counts = torch.zeros(coarse_grid * coarse_grid, device=device, dtype=torch.float32)
    for idx in selected_set:
        row, col = _ds_bce_coords(idx, cols)
        cell = min(coarse_grid - 1, int(row * coarse_grid / max(1, int(rows)))) * coarse_grid + min(
            coarse_grid - 1,
            int(col * coarse_grid / max(1, int(cols))),
        )
        cell_counts[cell] += 1.0
    priorities = []
    for idx in range(int(score.numel())):
        if bool(selected_mask[idx].item()):
            continue
        row, col = _ds_bce_coords(idx, cols)
        cell = min(coarse_grid - 1, int(row * coarse_grid / max(1, int(rows)))) * coarse_grid + min(
            coarse_grid - 1,
            int(col * coarse_grid / max(1, int(cols))),
        )
        priority = float(score[idx].item()) / ((1.0 + float(cell_counts[cell].item())) ** float(saturation_gamma))
        priorities.append((priority, int(idx)))
    priorities.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [idx for _priority, idx in priorities]


def _ds_bce_tag_log(diag):
    print(
        "[DS-BCE-TAG] "
        f"ds_bce_variant={diag.get('variant', 'balanced')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"n_seed={int(diag.get('n_seed', 0))} "
        f"theoretical_expand={int(diag.get('theoretical_expand', 0))} "
        f"actual_expand={int(diag.get('actual_expand', 0))} "
        f"duplicate_rate={float(diag.get('duplicate_rate', 0.0)):.6f} "
        f"global_eff={int(diag.get('global_eff', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _ds_bce_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    ds_bce_variant="balanced",
    ds_bce_expand_ratio=None,
    ds_bce_coarse_grid=4,
    ds_bce_seed_nms_radius=1,
    ds_bce_saturation_gamma=1.0,
    ds_bce_contrast_quality_floor=None,
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(ds_bce_variant or "balanced").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "n_seed": 0,
            "theoretical_expand": 0,
            "actual_expand": int(selected.numel()),
            "duplicate_rate": 0.0,
            "global_eff": 0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("ds_bce_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _ds_bce_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            rows, cols = _sota_grid_shape(n)
            params = _ds_bce_variant_params(variant, keep)
            if ds_bce_expand_ratio is not None:
                params["expand_ratio"] = max(0.0, min(1.0, float(ds_bce_expand_ratio)))
                params["n_seed"] = max(
                    1,
                    int((int(keep) * float(params["expand_ratio"])) // max(1, 1 + params["a"] + params["b"])),
                )
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            token = image_token.float()
            norm = _minmax(token.norm(dim=1), esp=esp)
            sim_map, neighbor_idx, valid_mask = _ds_bce_8neighbor_similarity(token, rows, cols, esp=esp)
            valid_f = valid_mask.float()
            detail_raw = ((1.0 - sim_map) * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
            detail = _minmax(detail_raw, esp=esp)
            ocr_proxy = _minmax(_sota_grid_gradient(attn + norm) + detail, esp=esp)
            if params["seed_mode"] == "detail_only":
                seed_score = detail
            else:
                seed_score = _minmax(0.60 * detail + 0.30 * attn + 0.10 * ocr_proxy, esp=esp)
            quality = _minmax(0.50 * attn + 0.30 * detail + 0.20 * norm, esp=esp)
            n_seed = max(1, min(int(params["n_seed"]), n))
            seed_indices = _ds_bce_balanced_seeds(
                seed_score,
                n_seed,
                rows,
                cols,
                coarse_grid=ds_bce_coarse_grid,
                nms_radius=ds_bce_seed_nms_radius,
            )
            selected = set()
            support_set = set()
            contrast_set = set()
            group_records = []
            a = int(params["a"])
            b = int(params["b"])
            floor = ds_bce_contrast_quality_floor
            if isinstance(floor, str) and floor.startswith("percentile"):
                try:
                    q = float(floor.replace("percentile", "")) / 100.0
                except ValueError:
                    q = 0.20
                floor_value = float(torch.quantile(quality.float(), max(0.0, min(1.0, q))).item())
            elif floor is None:
                floor_value = None
            else:
                floor_value = float(floor)
            for seed in seed_indices:
                selected.add(int(seed))
                neigh = neighbor_idx[int(seed)]
                sims = sim_map[int(seed)]
                valid = valid_mask[int(seed)]
                cand = neigh[valid].long()
                cand_sims = sims[valid].float()
                if cand.numel() == 0:
                    group_records.append({"seed": int(seed), "pos": [], "neg": [], "seed_score": float(seed_score[int(seed)].item())})
                    continue
                pos = []
                if a > 0:
                    pos_score = 0.70 * cand_sims + 0.30 * quality[cand]
                    for local_idx in torch.argsort(pos_score, descending=True).tolist():
                        idx = int(cand[int(local_idx)].item())
                        if idx in selected:
                            continue
                        pos.append(idx)
                        selected.add(idx)
                        support_set.add(idx)
                        if len(pos) >= a:
                            break
                neg = []
                if b > 0:
                    taken = set(selected)
                    if params["contrast_mode"] == "random":
                        seed_key = (int(seed) * 1103515245 + 12345) & 0x7FFFFFFF
                        order = sorted(range(int(cand.numel())), key=lambda local_idx: ((seed_key + int(cand[int(local_idx)].item()) * 2654435761) & 0xFFFFFFFF))
                    else:
                        neg_score = 0.70 * (1.0 - cand_sims) + 0.30 * quality[cand]
                        order = torch.argsort(neg_score, descending=True).tolist()
                    for local_idx in order:
                        idx = int(cand[int(local_idx)].item())
                        if idx in taken:
                            continue
                        if floor_value is not None and float(quality[idx].item()) < floor_value:
                            continue
                        neg.append(idx)
                        selected.add(idx)
                        contrast_set.add(idx)
                        if len(neg) >= b:
                            break
                group_records.append(
                    {
                        "seed": int(seed),
                        "pos": [int(x) for x in pos],
                        "neg": [int(x) for x in neg],
                        "seed_score": float(seed_score[int(seed)].item()),
                    }
                )
            theoretical_expand = len(seed_indices) * max(1, 1 + a + b)
            if len(selected) > keep:
                protected = set(seed_indices)
                trim_score = _minmax(0.50 * seed_score + 0.50 * (0.70 * attn + 0.30 * detail), esp=esp)
                removable = sorted([idx for idx in selected if idx not in protected], key=lambda idx: float(trim_score[idx].item()))
                for idx in removable:
                    if len(selected) <= keep:
                        break
                    selected.remove(int(idx))
            actual_expand = min(len(selected), keep)
            global_indices = []
            if len(selected) < keep:
                global_score = _minmax(0.70 * attn + 0.30 * detail, esp=esp)
                for idx in _ds_bce_fill_order(
                    global_score,
                    selected,
                    rows,
                    cols,
                    coarse_grid=ds_bce_coarse_grid,
                    saturation_gamma=ds_bce_saturation_gamma,
                ):
                    if len(selected) >= keep:
                        break
                    selected.add(int(idx))
                    global_indices.append(int(idx))
            selected_tensor = _sota_select_fixed(seed_score + 0.25 * attn, keep, image_attention, list(selected))
            final_set = set(int(x) for x in selected_tensor.tolist())
            global_eff = max(0, keep - actual_expand)
            diag = {
                "variant": variant,
                "final_tokens": int(selected_tensor.numel()),
                "a": a,
                "b": b,
                "expand_ratio": float(params["expand_ratio"]),
                "n_seed": int(len(seed_indices)),
                "theoretical_expand": int(theoretical_expand),
                "actual_expand": int(actual_expand),
                "duplicate_count": int(max(0, theoretical_expand - actual_expand)),
                "duplicate_rate": float(1.0 - (float(actual_expand) / max(1.0, float(theoretical_expand)))),
                "global_eff": int(global_eff),
                "seed_indices": [int(x) for x in seed_indices],
                "support_indices": sorted(int(x) for x in support_set if int(x) in final_set),
                "contrast_indices": sorted(int(x) for x in contrast_set if int(x) in final_set),
                "global_indices": [int(x) for x in global_indices if int(x) in final_set],
                "group_records": group_records,
                "fallback_reason": "none",
            }
        _sota_log("ds_bce_tag", keep, selected_tensor, seed_score, len(seed_indices), started, "none")
        _ds_bce_tag_log(diag)
        return (selected_tensor, diag) if return_diagnostics else selected_tensor
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "n_seed": 0,
            "theoretical_expand": 0,
            "actual_expand": int(selected.numel()),
            "duplicate_rate": 0.0,
            "global_eff": 0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("ds_bce_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _ds_bce_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected


def _tag_v2_scaled(value, keep, base=128):
    return max(0, int(round(float(value) * float(keep) / float(base))))


def _tag_v2_variant_config(variant, keep):
    variant = str(variant or "tag_v2_g104_d16_seedonly").lower()
    keep = max(1, int(keep))
    cfg = {
        "variant": variant,
        "k_global": keep,
        "k_detail": 0,
        "detail_seed_count": 0,
        "support_mode": "none",
        "support_extra": 0,
        "contrast_extra_max": 0,
        "coarse_grid": 4,
        "min_per_cell": 1,
        "max_per_cell_pad": 2,
        "cell_cap_detail": 1,
        "seed_nms_radius": 1,
    }
    if variant in {"tag_v2_global_only", "tag_v2_global", "global_only"}:
        pass
    elif variant in {"tag_v2_g112_d12_seedonly", "g112_d12_seedonly"}:
        cfg["k_global"] = min(keep, _tag_v2_scaled(112, keep))
        cfg["k_detail"] = min(keep - cfg["k_global"], max(1, _tag_v2_scaled(12, keep)))
        cfg["detail_seed_count"] = cfg["k_detail"]
        cfg["support_mode"] = "seedonly"
    elif variant in {"tag_v2_g104_d16_seedonly", "g104_d16_seedonly"}:
        cfg["k_global"] = min(keep, _tag_v2_scaled(104, keep))
        cfg["k_detail"] = min(keep - cfg["k_global"], max(1, _tag_v2_scaled(16, keep)))
        cfg["detail_seed_count"] = cfg["k_detail"]
        cfg["support_mode"] = "seedonly"
    elif variant in {"tag_v2_g96_d24_seedonly", "g96_d24_seedonly"}:
        cfg["k_global"] = min(keep, _tag_v2_scaled(96, keep))
        cfg["k_detail"] = min(keep - cfg["k_global"], max(1, _tag_v2_scaled(24, keep)))
        cfg["detail_seed_count"] = cfg["k_detail"]
        cfg["support_mode"] = "seedonly"
        cfg["cell_cap_detail"] = 2
    elif variant in {"tag_v2_g104_d16_support1", "g104_d16_support1"}:
        cfg["k_global"] = min(keep, _tag_v2_scaled(104, keep))
        detail_total = min(keep - cfg["k_global"], max(2, _tag_v2_scaled(16, keep)))
        cfg["k_detail"] = detail_total
        cfg["detail_seed_count"] = max(1, detail_total // 2)
        cfg["support_extra"] = detail_total - cfg["detail_seed_count"]
        cfg["support_mode"] = "support1"
    elif variant in {"tag_v2_g108_d12_contrast4", "g108_d12_contrast4"}:
        cfg["k_global"] = min(keep, _tag_v2_scaled(108, keep))
        seed_count = min(keep - cfg["k_global"], max(1, _tag_v2_scaled(12, keep)))
        contrast_max = min(max(0, keep - cfg["k_global"] - seed_count), max(1, _tag_v2_scaled(4, keep)))
        cfg["k_detail"] = seed_count + contrast_max
        cfg["detail_seed_count"] = seed_count
        cfg["contrast_extra_max"] = contrast_max
        cfg["support_mode"] = "contrast4"
    else:
        cfg["variant"] = "tag_v2_g104_d16_seedonly"
        cfg["k_global"] = min(keep, _tag_v2_scaled(104, keep))
        cfg["k_detail"] = min(keep - cfg["k_global"], max(1, _tag_v2_scaled(16, keep)))
        cfg["detail_seed_count"] = cfg["k_detail"]
        cfg["support_mode"] = "seedonly"
    cfg["k_global"] = max(0, min(keep, int(cfg["k_global"])))
    cfg["k_detail"] = max(0, min(keep - cfg["k_global"], int(cfg["k_detail"])))
    cfg["detail_seed_count"] = max(0, min(cfg["k_detail"], int(cfg["detail_seed_count"])))
    return cfg


_TAG_V2_CELL_ID_CACHE = {}


def _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=None):
    device_key = str(torch.device("cpu") if device is None else device)
    key = (int(n), int(rows), int(cols), int(coarse_grid or 4), device_key)
    cached = _TAG_V2_CELL_ID_CACHE.get(key)
    if cached is not None:
        return cached
    root = max(1, int(coarse_grid or 4))
    ids = torch.arange(int(n), device=device)
    row = ids // int(cols)
    col = ids % int(cols)
    r_bin = torch.clamp((row * root) // max(1, int(rows)), 0, root - 1)
    c_bin = torch.clamp((col * root) // max(1, int(cols)), 0, root - 1)
    cell_id = (r_bin * root + c_bin).long()
    _TAG_V2_CELL_ID_CACHE[key] = cell_id
    return cell_id


def _tag_v2_local_detail_score(image_token, rows, cols, esp=1e-6):
    sim, neighbor_idx, neighbor_mask = _ds_bce_8neighbor_similarity(image_token.float(), rows, cols, esp=esp)
    valid = neighbor_mask.float()
    detail = ((1.0 - sim).clamp_min(0.0) * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    return _minmax(detail, esp=esp), neighbor_idx, neighbor_mask, sim


def _tag_v2_select_global_by_cell_quota(score, cell_id, k_global, min_per_cell=1, max_per_cell=None):
    device = score.device
    n = int(score.numel())
    k_global = max(0, min(int(k_global), n))
    if k_global <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    min_per_cell = int(min_per_cell if k_global >= num_cells else 0)
    if max_per_cell is None:
        max_per_cell = max(1, int(math.ceil(float(k_global) / max(1.0, float(num_cells)))) + 2)
    max_per_cell = max(min_per_cell, int(max_per_cell))
    selected = []
    selected_set = set()
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0 or min_per_cell <= 0:
            continue
        take = min(int(min_per_cell), int(ids.numel()), k_global - len(selected))
        if take <= 0:
            break
        local = ids[torch.argsort(score[ids].float(), descending=True)[:take]]
        for idx in local.tolist():
            idx = int(idx)
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                cell_counts[cell] += 1
    order = torch.argsort(score.float(), descending=True).tolist()
    for idx in order:
        if len(selected) >= k_global:
            break
        idx = int(idx)
        if idx in selected_set:
            continue
        cell = int(cell_id[idx].item())
        if int(cell_counts[cell].item()) >= max_per_cell:
            continue
        selected.append(idx)
        selected_set.add(idx)
        cell_counts[cell] += 1
    if len(selected) < k_global:
        for idx in order:
            if len(selected) >= k_global:
                break
            idx = int(idx)
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
    return torch.tensor(selected[:k_global], device=device, dtype=torch.long)


def _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=1e-6):
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    selected_ids = torch.nonzero(selected_mask, as_tuple=False).view(-1)
    if selected_ids.numel() == 0:
        counts = torch.zeros(num_cells, device=cell_id.device, dtype=torch.float32)
    else:
        counts = torch.bincount(cell_id[selected_ids], minlength=num_cells).float()
    bonus = 1.0 / torch.sqrt(1.0 + counts[cell_id].float())
    return _minmax(bonus, esp=esp)


def _tag_v2_select_detail_seed_nms(score, candidate_mask, cell_id, neighbor_idx, neighbor_mask, k_seed, cell_cap=1):
    device = score.device
    k_seed = max(0, min(int(k_seed), int(score.numel())))
    if k_seed <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    cell_cap = max(1, int(cell_cap))
    selected = []
    blocked = torch.zeros(int(score.numel()), device=device, dtype=torch.bool)
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    masked = torch.where(candidate_mask.bool(), score.float(), torch.full_like(score.float(), float("-inf")))
    for idx in torch.argsort(masked, descending=True).tolist():
        idx = int(idx)
        if len(selected) >= k_seed:
            break
        if not math.isfinite(float(masked[idx].item())):
            break
        if bool(blocked[idx].item()):
            continue
        cell = int(cell_id[idx].item())
        if int(cell_counts[cell].item()) >= cell_cap:
            continue
        selected.append(idx)
        cell_counts[cell] += 1
        blocked[idx] = True
        valid_neigh = neighbor_idx[idx][neighbor_mask[idx]].long()
        if valid_neigh.numel() > 0:
            blocked[valid_neigh] = True
    return torch.tensor(selected, device=device, dtype=torch.long)


def _tag_v2_add_support1(seeds, selected_mask, neighbor_idx, neighbor_mask, sim_map, attn, norm, budget):
    added = []
    if int(budget) <= 0:
        return torch.empty(0, device=attn.device, dtype=torch.long)
    for seed in seeds.tolist():
        if len(added) >= int(budget):
            break
        seed = int(seed)
        cand = neighbor_idx[seed][neighbor_mask[seed]].long()
        if cand.numel() == 0:
            continue
        cand = cand[~selected_mask[cand]]
        if cand.numel() == 0:
            continue
        seed_neigh = neighbor_idx[seed][neighbor_mask[seed]].long()
        seed_sim = sim_map[seed][neighbor_mask[seed]].float()
        sim_lookup = {int(idx): float(seed_sim[pos].item()) for pos, idx in enumerate(seed_neigh.tolist())}
        support_score = torch.tensor(
            [0.50 * sim_lookup[int(idx)] + 0.30 * float(attn[int(idx)].item()) + 0.20 * float(norm[int(idx)].item()) for idx in cand.tolist()],
            device=attn.device,
            dtype=torch.float32,
        )
        idx = int(cand[int(torch.argmax(support_score).item())].item())
        if not bool(selected_mask[idx].item()):
            added.append(idx)
            selected_mask[idx] = True
    return torch.tensor(added, device=attn.device, dtype=torch.long)


def _tag_v2_add_contrast4(seeds, selected_mask, neighbor_idx, neighbor_mask, sim_map, attn, norm, budget):
    if int(budget) <= 0:
        return torch.empty(0, device=attn.device, dtype=torch.long)
    candidates = []
    attn_floor = float(attn.float().mean().item())
    norm_floor = float(norm.float().mean().item())
    for seed in seeds.tolist():
        seed = int(seed)
        cand = neighbor_idx[seed][neighbor_mask[seed]].long()
        sims = sim_map[seed][neighbor_mask[seed]].float()
        for pos, idx in enumerate(cand.tolist()):
            idx = int(idx)
            if bool(selected_mask[idx].item()):
                continue
            if float(attn[idx].item()) < attn_floor or float(norm[idx].item()) < norm_floor:
                continue
            score = 0.60 * (1.0 - float(sims[int(pos)].item())) + 0.25 * float(attn[idx].item()) + 0.15 * float(norm[idx].item())
            candidates.append((score, idx))
    candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    added = []
    for _score, idx in candidates:
        if len(added) >= int(budget):
            break
        if bool(selected_mask[int(idx)].item()):
            continue
        selected_mask[int(idx)] = True
        added.append(int(idx))
    return torch.tensor(added, device=attn.device, dtype=torch.long)


def _tag_v2_top_unselected(score, selected_mask, count):
    count = max(0, int(count))
    if count <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    masked = torch.where(~selected_mask.bool(), score.float(), torch.full_like(score.float(), float("-inf")))
    finite = int(torch.isfinite(masked).sum().item())
    if finite <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    return torch.topk(masked, k=min(count, finite)).indices.long()


def _tag_v2_tensor_mean(score, indices):
    if indices is None or int(indices.numel()) == 0:
        return 0.0
    return float(score[indices.long()].float().mean().item())


def _tag_v2_log(diag):
    print(
        "[TAG-V2] "
        f"tag_v2_variant={diag.get('variant', 'tag_v2_g104_d16_seedonly')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"global_target={int(diag.get('global_target', 0))} "
        f"detail_target={int(diag.get('detail_target', 0))} "
        f"fill_target={int(diag.get('fill_target', 0))} "
        f"global_actual={int(diag.get('global_actual', 0))} "
        f"detail_actual={int(diag.get('detail_actual', 0))} "
        f"fill_actual={int(diag.get('fill_actual', 0))} "
        f"duplicate_count={int(diag.get('duplicate_count', 0))} "
        f"cell_coverage_count={int(diag.get('cell_coverage_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v2_global_detail_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v2_variant="tag_v2_g104_d16_seedonly",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v2_variant or "tag_v2_g104_d16_seedonly").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "global_target": int(keep),
            "detail_target": 0,
            "fill_target": 0,
            "global_actual": int(selected.numel()),
            "detail_actual": 0,
            "fill_actual": 0,
            "duplicate_count": 0,
            "cell_coverage_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v2_global_detail", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            device = image_token.device
            rows, cols = _sota_grid_shape(n)
            cfg = _tag_v2_variant_config(variant, keep)
            token = image_token.float()
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            norm = _minmax(token.norm(dim=-1), esp=esp)
            detail, neighbor_idx, neighbor_mask, sim_map = _tag_v2_local_detail_score(token, rows, cols, esp=esp)
            cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=cfg["coarse_grid"], device=device)
            num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
            k_global = int(cfg["k_global"])
            max_per_cell = max(1, int(math.ceil(float(k_global) / max(1.0, float(num_cells)))) + int(cfg["max_per_cell_pad"]))
            global_score = _minmax(0.70 * attn + 0.20 * norm, esp=esp)
            global_ids = _tag_v2_select_global_by_cell_quota(
                global_score,
                cell_id,
                k_global,
                min_per_cell=int(cfg["min_per_cell"]),
                max_per_cell=max_per_cell,
            )
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            if global_ids.numel() > 0:
                selected_mask[global_ids.long()] = True
            under = _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=esp)
            detail_score = _minmax(0.50 * detail + 0.30 * attn + 0.10 * norm + 0.10 * under, esp=esp)
            q20 = torch.quantile(attn.float(), 0.20)
            candidate_mask = (~selected_mask) & (attn >= q20)
            seed_count = int(cfg["detail_seed_count"])
            detail_cap = int(cfg["cell_cap_detail"])
            seed_ids = _tag_v2_select_detail_seed_nms(
                detail_score,
                candidate_mask,
                cell_id,
                neighbor_idx,
                neighbor_mask,
                seed_count,
                cell_cap=detail_cap,
            )
            if seed_ids.numel() > 0:
                selected_mask[seed_ids.long()] = True
            extra_ids = torch.empty(0, device=device, dtype=torch.long)
            if cfg["support_mode"] == "support1":
                extra_ids = _tag_v2_add_support1(
                    seed_ids,
                    selected_mask,
                    neighbor_idx,
                    neighbor_mask,
                    sim_map,
                    attn,
                    norm,
                    int(cfg["support_extra"]),
                )
            elif cfg["support_mode"] == "contrast4":
                extra_ids = _tag_v2_add_contrast4(
                    seed_ids,
                    selected_mask,
                    neighbor_idx,
                    neighbor_mask,
                    sim_map,
                    attn,
                    norm,
                    int(cfg["contrast_extra_max"]),
                )
            detail_ids = torch.cat([seed_ids.long(), extra_ids.long()]) if extra_ids.numel() > 0 else seed_ids.long()
            current_count = int(selected_mask.sum().item())
            under_fill = _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=esp)
            fill_score = _minmax(0.75 * attn + 0.15 * norm + 0.10 * under_fill, esp=esp)
            fill_needed = max(0, keep - current_count)
            fill_ids = _tag_v2_top_unselected(fill_score, selected_mask, fill_needed)
            if fill_ids.numel() > 0:
                selected_mask[fill_ids.long()] = True
            selected = torch.nonzero(selected_mask, as_tuple=False).view(-1).long()
            if selected.numel() != keep:
                selected = _sota_select_fixed(fill_score, keep, image_attention, selected.tolist())
                selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
                selected_mask[selected.long()] = True
            else:
                selected = torch.sort(selected).values
            global_final = int(sum(1 for idx in global_ids.tolist() if bool(selected_mask[int(idx)].item())))
            detail_final = int(sum(1 for idx in detail_ids.tolist() if bool(selected_mask[int(idx)].item())))
            fill_final = max(0, int(selected.numel()) - global_final - detail_final)
            selected_cells = torch.unique(cell_id[selected.long()]).numel() if selected.numel() > 0 else 0
            duplicate_count = int(global_ids.numel() + detail_ids.numel() + fill_ids.numel() - selected.numel())
            diag = {
                "variant": cfg["variant"],
                "final_tokens": int(selected.numel()),
                "global_target": int(cfg["k_global"]),
                "detail_target": int(cfg["k_detail"]),
                "fill_target": max(0, keep - int(cfg["k_global"]) - int(cfg["k_detail"])),
                "global_actual": global_final,
                "detail_actual": detail_final,
                "fill_actual": fill_final,
                "duplicate_count": max(0, duplicate_count),
                "cell_coverage_count": int(selected_cells),
                "selector_ms": (time.perf_counter() - started) * 1000.0,
                "mean_A_rel_global": _tag_v2_tensor_mean(attn, global_ids),
                "mean_A_rel_detail": _tag_v2_tensor_mean(attn, detail_ids),
                "mean_D_global": _tag_v2_tensor_mean(detail, global_ids),
                "mean_D_detail": _tag_v2_tensor_mean(detail, detail_ids),
                "fallback_reason": "none",
            }
        _sota_log("tag_v2_global_detail", keep, selected, fill_score, detail_final, started, "none")
        _tag_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "global_target": int(keep),
            "detail_target": 0,
            "fill_target": 0,
            "global_actual": int(selected.numel()),
            "detail_actual": 0,
            "fill_actual": 0,
            "duplicate_count": 0,
            "cell_coverage_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v2_global_detail", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected


_TAG_V3_NEIGHBOR_CACHE = {}


def _tag_v3_neighbor_table(rows, cols, device=None):
    rows = int(rows)
    cols = int(cols)
    device = device if device is not None else torch.device("cpu")
    key = (rows, cols, str(device))
    cached = _TAG_V3_NEIGHBOR_CACHE.get(key)
    if cached is not None:
        return cached
    n = max(0, rows * cols)
    ids = torch.arange(n, device=device)
    row_ids = ids // max(1, cols)
    col_ids = ids % max(1, cols)
    idx_parts = []
    valid_parts = []
    for dr, dc in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]:
        nr = row_ids + int(dr)
        nc = col_ids + int(dc)
        raw = nr * max(1, cols) + nc
        valid = (nr >= 0) & (nr < rows) & (nc >= 0) & (nc < cols) & (raw >= 0) & (raw < n)
        idx_parts.append(raw.clamp(0, max(0, n - 1)).long())
        valid_parts.append(valid)
    table = (torch.stack(idx_parts, dim=-1), torch.stack(valid_parts, dim=-1))
    _TAG_V3_NEIGHBOR_CACHE[key] = table
    return table


def _tag_v3_local_saliency(image_token, rows, cols, esp=1e-6):
    token = image_token.float()
    n = int(token.shape[0])
    device = token.device
    rows = int(rows)
    cols = int(cols)
    if rows <= 0 or cols <= 0 or rows * cols < n:
        rows, cols = _sota_grid_shape(n)
    neighbor_idx, neighbor_mask = _tag_v3_neighbor_table(rows, cols, device)
    neighbor_idx = neighbor_idx[:n].clamp(0, max(0, n - 1))
    neighbor_mask = neighbor_mask[:n]
    z = token / token.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    zn = z[neighbor_idx]
    cos = (z[:, None, :] * zn).sum(dim=-1)
    diff = (1.0 - cos).clamp_min(0.0).masked_fill(~neighbor_mask, 0.0)
    local = diff.sum(dim=-1) / neighbor_mask.float().sum(dim=-1).clamp_min(1.0)
    return _minmax(local, esp=esp), neighbor_idx, neighbor_mask


def _tag_v3_object_score(image_token, image_attention, rows, cols, esp=1e-6, tag_detail_scale=1.0):
    object_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score_parts(
        image_token, image_attention, rows, cols, esp=esp, tag_detail_scale=tag_detail_scale
    )
    global_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    return object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask


def _tag_v3_object_score_parts(image_token, image_attention, rows, cols, esp=1e-6, tag_detail_scale=1.0):
    token = image_token.float()
    attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
    norm = _minmax(token.norm(dim=-1), esp=esp)
    local, neighbor_idx, neighbor_mask = _tag_v3_local_saliency(token, rows, cols, esp=esp)
    detail = local.float() * float(tag_detail_scale)
    object_score = _minmax(0.60 * attn + 0.25 * norm + 0.15 * detail, esp=esp)
    return object_score, attn, norm, local, neighbor_idx, neighbor_mask


def _tag_v3_finalize_indices(selected, keep, fallback_scores, priority_scores=None):
    keep = max(0, int(keep))
    device = fallback_scores.device
    n = int(fallback_scores.numel())
    if keep <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if selected is None:
        selected = torch.empty(0, device=device, dtype=torch.long)
    selected = torch.as_tensor(selected, device=device, dtype=torch.long).view(-1)
    selected = selected[(selected >= 0) & (selected < n)]
    if selected.numel() > 0:
        selected = torch.unique(selected, sorted=True)
    if selected.numel() > keep:
        score = fallback_scores.float() if priority_scores is None else priority_scores.float()
        selected = selected[torch.argsort(score[selected].float(), descending=True)[:keep]]
        selected = torch.sort(selected).values
    if selected.numel() < keep:
        mask = torch.zeros(n, device=device, dtype=torch.bool)
        if selected.numel() > 0:
            mask[selected.long()] = True
        fill = _tag_v2_top_unselected(fallback_scores.float(), mask, keep - int(selected.numel()))
        if fill.numel() > 0:
            selected = torch.cat([selected.long(), fill.long()])
        selected = torch.unique(selected.long(), sorted=True)
    if selected.numel() != keep:
        selected = torch.argsort(fallback_scores.float(), descending=True)[:keep]
        selected = torch.sort(selected.long()).values
    return selected.long()


def _tag_v3_select_object_nms(score, candidate_mask, cell_id, neighbor_idx, neighbor_mask, count, cell_cap=4, local_cap=2):
    device = score.device
    count = max(0, min(int(count), int(score.numel())))
    if count <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    cell_cap = max(1, int(cell_cap))
    local_cap = max(1, int(local_cap))
    masked = torch.where(candidate_mask.bool(), score.float(), torch.full_like(score.float(), float("-inf")))
    finite = int(torch.isfinite(masked).sum().item())
    if finite <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    pool = torch.topk(masked, k=min(finite, max(count * 8, count))).indices.long()
    selected = []
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    local_counts = torch.zeros(int(score.numel()), device=device, dtype=torch.long)
    for idx in pool.tolist():
        if len(selected) >= count:
            break
        idx = int(idx)
        if not math.isfinite(float(masked[idx].item())):
            continue
        cell = int(cell_id[idx].item())
        if int(cell_counts[cell].item()) >= cell_cap:
            continue
        neigh = neighbor_idx[idx][neighbor_mask[idx]].long()
        local_total = int(local_counts[idx].item())
        if neigh.numel() > 0:
            local_total += int(local_counts[neigh].sum().item())
        if local_total >= local_cap:
            continue
        selected.append(idx)
        cell_counts[cell] += 1
        local_counts[idx] += 1
        if neigh.numel() > 0:
            local_counts[neigh] += 1
    if len(selected) < count:
        for idx in torch.argsort(masked, descending=True).tolist():
            if len(selected) >= count:
                break
            idx = int(idx)
            if not math.isfinite(float(masked[idx].item())) or idx in selected:
                continue
            cell = int(cell_id[idx].item())
            if int(cell_counts[cell].item()) >= cell_cap:
                continue
            selected.append(idx)
            cell_counts[cell] += 1
    return torch.tensor(selected[:count], device=device, dtype=torch.long)


def _tag_v3_select_object_nms_cpu_exact(score, candidate_mask, cell_id, neighbor_idx, neighbor_mask, count, cell_cap=4, local_cap=2):
    device = score.device
    count = max(0, min(int(count), int(score.numel())))
    if count <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().detach().cpu().item()) + 1 if int(cell_id.numel()) > 0 else 1
    cell_cap = max(1, int(cell_cap))
    local_cap = max(1, int(local_cap))
    masked = torch.where(candidate_mask.bool(), score.float(), torch.full_like(score.float(), float("-inf")))
    finite = int(torch.isfinite(masked).sum().detach().cpu().item())
    if finite <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    pool = torch.topk(masked, k=min(finite, max(count * 8, count))).indices.long()
    masked_cpu = masked.detach().cpu()
    cell_cpu = cell_id.detach().cpu().long()
    neighbor_idx_cpu = neighbor_idx.detach().cpu().long()
    neighbor_mask_cpu = neighbor_mask.detach().cpu().bool()
    selected: list[int] = []
    selected_set: set[int] = set()
    cell_counts = [0 for _ in range(max(1, num_cells))]
    local_counts = [0 for _ in range(int(score.numel()))]
    for idx_val in pool.detach().cpu().tolist():
        if len(selected) >= count:
            break
        idx = int(idx_val)
        if not math.isfinite(float(masked_cpu[idx].item())):
            continue
        cell = int(cell_cpu[idx].item())
        if cell_counts[cell] >= cell_cap:
            continue
        neigh = neighbor_idx_cpu[idx][neighbor_mask_cpu[idx]].tolist()
        local_total = local_counts[idx]
        if neigh:
            local_total += sum(local_counts[int(j)] for j in neigh)
        if local_total >= local_cap:
            continue
        selected.append(idx)
        selected_set.add(idx)
        cell_counts[cell] += 1
        local_counts[idx] += 1
        for j in neigh:
            local_counts[int(j)] += 1
    if len(selected) < count:
        for idx_val in torch.argsort(masked, descending=True).detach().cpu().tolist():
            if len(selected) >= count:
                break
            idx = int(idx_val)
            if not math.isfinite(float(masked_cpu[idx].item())) or idx in selected_set:
                continue
            cell = int(cell_cpu[idx].item())
            if cell_counts[cell] >= cell_cap:
                continue
            selected.append(idx)
            selected_set.add(idx)
            cell_counts[cell] += 1
    return torch.tensor(selected[:count], device=device, dtype=torch.long)


def _tag_v3_refill_from_global(global_ids, object_score, global_score, keep, budget, esp=1e-6):
    device = object_score.device
    n = int(object_score.numel())
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if global_ids.numel() > 0:
        selected_mask[global_ids.long()] = True
    budget = max(0, min(int(budget), int(keep)))
    if budget <= 0:
        selected = _tag_v3_finalize_indices(global_ids, keep, global_score)
        return selected, torch.empty(0, device=device, dtype=torch.long), torch.empty(0, device=device, dtype=torch.long)
    obj_gate = torch.quantile(object_score.float(), 0.80)
    global_gate = torch.quantile(global_score.float(), 0.35)
    cand_mask = (~selected_mask) & (object_score > obj_gate)
    rem_mask = selected_mask & (global_score < global_gate)
    cand = _tag_v2_top_unselected(object_score, ~cand_mask.bool(), budget)
    rem_score = torch.where(rem_mask.bool(), -global_score.float(), torch.full_like(global_score.float(), float("-inf")))
    rem = torch.topk(rem_score, k=min(budget, int(torch.isfinite(rem_score).sum().item()))).indices.long()
    valid = min(int(cand.numel()), int(rem.numel()), budget)
    if valid > 0:
        selected_mask[rem[:valid].long()] = False
        selected_mask[cand[:valid].long()] = True
    selected = _tag_v3_finalize_indices(torch.nonzero(selected_mask, as_tuple=False).view(-1), keep, global_score)
    return selected, cand[:valid].long(), rem[:valid].long()


def _tag_v3_relaxed_quota(object_score, cell_id, keep, base_value=64, mean_top_m=4, tau=0.7, q_min=3, q_max=14):
    device = object_score.device
    keep = max(1, int(keep))
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    base_total = min(keep, _tag_v2_scaled(base_value, keep))
    base_per_cell = max(1, int(base_total // max(1, num_cells)))
    residual = max(0, keep - base_per_cell * num_cells)
    masses = torch.zeros(num_cells, device=device, dtype=torch.float32)
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        take = min(int(mean_top_m), int(ids.numel()))
        masses[cell] = torch.topk(object_score[ids].float(), k=take).values.mean()
    weights = torch.softmax(masses / max(float(tau), 1e-6), dim=0)
    quota = torch.round(weights * float(residual)).long() + int(base_per_cell)
    q_min = max(0, min(int(q_min), keep))
    q_max = max(q_min, int(q_max))
    quota = quota.clamp(q_min, q_max)
    while int(quota.sum().item()) < keep:
        eligible = torch.where(quota < q_max, masses, torch.full_like(masses, float("-inf")))
        idx = int(torch.argmax(eligible).item())
        if not math.isfinite(float(eligible[idx].item())):
            break
        quota[idx] += 1
    while int(quota.sum().item()) > keep:
        eligible = torch.where(quota > q_min, -masses, torch.full_like(masses, float("-inf")))
        idx = int(torch.argmax(eligible).item())
        if not math.isfinite(float(eligible[idx].item())):
            break
        quota[idx] -= 1
    probs = quota.float() / quota.float().sum().clamp_min(1.0)
    entropy = float((-(probs * torch.log(probs.clamp_min(1e-8))).sum()).item())
    return quota.long(), entropy


def _tag_v3_select_by_cell_quota(score, cell_id, quota):
    selected = []
    for cell in range(int(quota.numel())):
        take = int(quota[cell].item())
        if take <= 0:
            continue
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        local = ids[torch.argsort(score[ids].float(), descending=True)[: min(take, int(ids.numel()))]]
        selected.extend(int(x) for x in local.tolist())
    if not selected:
        return torch.empty(0, device=score.device, dtype=torch.long)
    return torch.tensor(selected, device=score.device, dtype=torch.long)


def _tag_v3_log(diag):
    print(
        "[TAG-V3] "
        f"variant={diag.get('variant', 'tag_v3_global_obj_refill8')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"object_actual={int(diag.get('object_actual', 0))} "
        f"global_actual={int(diag.get('global_actual', 0))} "
        f"fill_actual={int(diag.get('fill_actual', 0))} "
        f"refill_actual={int(diag.get('refill_actual', 0))} "
        f"replace_valid={int(diag.get('replace_valid', 0))} "
        f"q_min_actual={int(diag.get('q_min_actual', 0))} "
        f"q_max_actual={int(diag.get('q_max_actual', 0))} "
        f"num_cells_nonzero={int(diag.get('num_cells_nonzero', 0))} "
        f"quota_entropy={float(diag.get('quota_entropy', 0.0)):.4f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v3_object_guard_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v3_variant="tag_v3_global_obj_refill8",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v3_variant or "tag_v3_global_obj_refill8").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "object_actual": 0,
            "global_actual": int(selected.numel()),
            "fill_actual": 0,
            "refill_actual": 0,
            "replace_valid": 0,
            "q_min_actual": 0,
            "q_max_actual": 0,
            "num_cells_nonzero": 0,
            "quota_entropy": 0.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v3_object_guard", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v3_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            device = image_token.device
            rows, cols = _sota_grid_shape(n)
            token = image_token.float()
            object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
                token, image_attention, rows, cols, esp=esp
            )
            cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            object_ids = torch.empty(0, device=device, dtype=torch.long)
            global_ids = torch.empty(0, device=device, dtype=torch.long)
            fill_ids = torch.empty(0, device=device, dtype=torch.long)
            refill_ids = torch.empty(0, device=device, dtype=torch.long)
            removed_ids = torch.empty(0, device=device, dtype=torch.long)
            quota = None
            quota_entropy = 0.0

            if variant in {"tag_v3_global_obj_refill16", "global_obj_refill16"}:
                global_ids = _tag_v2_select_global_by_cell_quota(global_score, cell_id, keep, min_per_cell=1)
                selected, refill_ids, removed_ids = _tag_v3_refill_from_global(
                    global_ids, object_score, global_score, keep, _tag_v2_scaled(16, keep), esp=esp
                )
                selected_mask[selected.long()] = True
            elif variant in {"tag_v3_obj24_g96_fill8", "obj24_g96_fill8"}:
                object_target = min(keep, max(1, _tag_v2_scaled(24, keep)))
                global_target = min(keep - object_target, max(1, _tag_v2_scaled(96, keep)))
                object_ids = _tag_v3_select_object_nms(
                    object_score,
                    torch.ones(n, device=device, dtype=torch.bool),
                    cell_id,
                    neighbor_idx,
                    neighbor_mask,
                    object_target,
                    cell_cap=4,
                    local_cap=2,
                )
                if object_ids.numel() > 0:
                    selected_mask[object_ids.long()] = True
                masked_global = torch.where(~selected_mask, global_score, torch.full_like(global_score, float("-inf")))
                global_ids = _tag_v2_select_global_by_cell_quota(masked_global, cell_id, global_target, min_per_cell=1)
                if global_ids.numel() > 0:
                    selected_mask[global_ids.long()] = True
                fill_ids = _tag_v2_top_unselected(global_score, selected_mask, keep - int(selected_mask.sum().item()))
                if fill_ids.numel() > 0:
                    selected_mask[fill_ids.long()] = True
                selected = _tag_v3_finalize_indices(torch.nonzero(selected_mask, as_tuple=False).view(-1), keep, global_score)
                selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
                selected_mask[selected.long()] = True
            elif variant in {"tag_v3_global_relaxed_quota", "global_relaxed_quota"}:
                quota, quota_entropy = _tag_v3_relaxed_quota(object_score, cell_id, keep)
                global_ids = _tag_v3_select_by_cell_quota(global_score, cell_id, quota)
                selected = _tag_v3_finalize_indices(global_ids, keep, global_score)
                selected_mask[selected.long()] = True
            else:
                variant = "tag_v3_global_obj_refill8"
                global_ids = _tag_v2_select_global_by_cell_quota(global_score, cell_id, keep, min_per_cell=1)
                selected, refill_ids, removed_ids = _tag_v3_refill_from_global(
                    global_ids, object_score, global_score, keep, _tag_v2_scaled(8, keep), esp=esp
                )
                selected_mask[selected.long()] = True

            selected = torch.sort(torch.nonzero(selected_mask, as_tuple=False).view(-1).long()).values
            selected = _tag_v3_finalize_indices(selected, keep, global_score)
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            selected_mask[selected.long()] = True
            object_actual = int(sum(1 for idx in object_ids.tolist() if bool(selected_mask[int(idx)].item())))
            refill_actual = int(sum(1 for idx in refill_ids.tolist() if bool(selected_mask[int(idx)].item())))
            global_actual = int(sum(1 for idx in global_ids.tolist() if bool(selected_mask[int(idx)].item())))
            fill_actual = max(0, int(selected.numel()) - object_actual - refill_actual - global_actual)
            if quota is not None and int(quota.numel()) > 0:
                q_min_actual = int(quota.min().item())
                q_max_actual = int(quota.max().item())
                num_cells_nonzero = int((quota > 0).sum().item())
            else:
                selected_cells = torch.unique(cell_id[selected.long()]).numel() if selected.numel() > 0 else 0
                q_min_actual = 0
                q_max_actual = 0
                num_cells_nonzero = int(selected_cells)
            diag = {
                "variant": variant,
                "final_tokens": int(selected.numel()),
                "object_actual": object_actual,
                "global_actual": global_actual,
                "fill_actual": fill_actual,
                "refill_actual": refill_actual,
                "replace_valid": int(min(refill_ids.numel(), removed_ids.numel())),
                "q_min_actual": q_min_actual,
                "q_max_actual": q_max_actual,
                "num_cells_nonzero": num_cells_nonzero,
                "quota_entropy": float(quota_entropy),
                "selector_ms": (time.perf_counter() - started) * 1000.0,
                "mean_object_selected": _tag_v2_tensor_mean(object_score, selected),
                "mean_global_selected": _tag_v2_tensor_mean(global_score, selected),
                "fallback_reason": "none",
            }
        _sota_log("tag_v3_object_guard", keep, selected, object_score, object_actual + refill_actual, started, "none")
        _tag_v3_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "variant": variant,
            "final_tokens": int(selected.numel()),
            "object_actual": 0,
            "global_actual": int(selected.numel()),
            "fill_actual": 0,
            "refill_actual": 0,
            "replace_valid": 0,
            "q_min_actual": 0,
            "q_max_actual": 0,
            "num_cells_nonzero": 0,
            "quota_entropy": 0.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v3_object_guard", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v3_log(diag)
        return (selected, diag) if return_diagnostics else selected


def _tag_splitmix64(x):
    x = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _tag_stable_hash_float(sample_key, token_idx, seed, policy_id):
    x = int(sample_key) & 0xFFFFFFFFFFFFFFFF
    x ^= (int(token_idx) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x ^= ((int(seed) + 0xBF58476D1CE4E5B9) << 1) & 0xFFFFFFFFFFFFFFFF
    x ^= ((int(policy_id) + 0x94D049BB133111EB) << 2) & 0xFFFFFFFFFFFFFFFF
    return _tag_splitmix64(x) / float(0xFFFFFFFFFFFFFFFF)


def _tag_hash_scores_for_indices(indices, sample_key, seed, policy_id, device=None):
    vals = [_tag_stable_hash_float(sample_key, int(i), seed, policy_id) for i in indices]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def _tag_rank_norm(x):
    x = x.float().flatten()
    if x.numel() <= 1:
        return torch.zeros_like(x)
    order = torch.argsort(x, stable=True)
    ranks = torch.empty(x.numel(), device=x.device, dtype=torch.float32)
    ranks[order] = torch.arange(x.numel(), device=x.device, dtype=torch.float32)
    return ranks / max(float(x.numel() - 1), 1.0)


def _tag_infer_grid_hw(num_tokens):
    side = int(round(float(num_tokens) ** 0.5))
    if side * side == int(num_tokens):
        return side, side
    return 1, int(num_tokens)


def _tag_grid_distance_to_selected(num_tokens, selected_idx, grid_h, grid_w, device=None):
    device = device if device is not None else selected_idx.device
    grid_h = max(1, int(grid_h))
    grid_w = max(1, int(grid_w))
    rows = torch.arange(grid_h, device=device).repeat_interleave(grid_w)[: int(num_tokens)]
    cols = torch.arange(grid_w, device=device).repeat(grid_h)[: int(num_tokens)]
    if selected_idx is None or int(selected_idx.numel()) == 0:
        return torch.full((int(num_tokens),), max(grid_h, grid_w), device=device, dtype=torch.long)
    selected_idx = selected_idx.to(device=device, dtype=torch.long).view(-1)
    selected_idx = selected_idx[(selected_idx >= 0) & (selected_idx < int(num_tokens))]
    if int(selected_idx.numel()) == 0:
        return torch.full((int(num_tokens),), max(grid_h, grid_w), device=device, dtype=torch.long)
    s_rows = rows[selected_idx]
    s_cols = cols[selected_idx]
    dist = torch.maximum((rows[:, None] - s_rows[None, :]).abs(), (cols[:, None] - s_cols[None, :]).abs())
    return dist.min(dim=1).values


def _tag_v4_sample_key(attn, norm):
    attn = attn.detach().float().cpu()
    norm = norm.detach().float().cpu()
    n = int(attn.numel())
    parts = [
        n,
        int(float(attn.sum().item()) * 1000003.0),
        int(float(norm.sum().item()) * 1000033.0),
    ]
    if n > 0:
        parts.extend(
            [
                int(float(attn[0].item()) * 10000019.0),
                int(float(attn[-1].item()) * 10000079.0),
                int(float(norm[0].item()) * 10000103.0),
                int(float(norm[-1].item()) * 10000121.0),
            ]
        )
    x = 0
    for value in parts:
        x ^= _tag_splitmix64(value)
    return x & 0xFFFFFFFFFFFFFFFF


def _tag_v4_candidate_mask_from_policy(
    policy,
    selected_idx,
    attn,
    object_score,
    global_score,
    norm_score,
    grid_h,
    grid_w,
):
    n = int(attn.numel())
    device = attn.device
    selected_mask = torch.zeros(n, dtype=torch.bool, device=device)
    if selected_idx is not None and int(selected_idx.numel()) > 0:
        selected_mask[selected_idx.to(device=device, dtype=torch.long)] = True
    unselected = ~selected_mask

    attn_r = _tag_rank_norm(attn)
    obj_r = _tag_rank_norm(object_score)
    glob_r = _tag_rank_norm(global_score)
    norm_r = _tag_rank_norm(norm_score)
    norm_floor = torch.quantile(norm_r.float(), 0.20)
    attn_floor = torch.quantile(attn_r.float(), 0.05)
    obj_mid = torch.quantile(obj_r.float(), 0.50)
    glob_mid = torch.quantile(glob_r.float(), 0.50)

    policy = str(policy or "uniform").lower()
    if policy == "low_score":
        mask = unselected & (norm_r >= norm_floor) & (attn_r >= attn_floor) & (obj_r <= obj_mid) & (glob_r <= glob_mid)
    elif policy == "far":
        dist = _tag_grid_distance_to_selected(n, selected_idx.long(), grid_h, grid_w, device=device)
        mask = unselected & (dist >= 2) & (norm_r >= norm_floor) & (attn_r >= attn_floor)
    elif policy == "ring":
        dist = _tag_grid_distance_to_selected(n, selected_idx.long(), grid_h, grid_w, device=device)
        mask = unselected & (dist >= 1) & (dist <= 2) & (norm_r >= norm_floor) & (attn_r >= attn_floor)
    elif policy in {"cell_balanced", "undercovered_cell", "uniform"}:
        mask = unselected
    else:
        mask = unselected

    if int(mask.sum().item()) == 0:
        mask = unselected & (norm_r >= norm_floor)
    if int(mask.sum().item()) == 0:
        mask = unselected
    return mask


def _tag_v4_sentinel_pool(
    policy,
    selected_idx,
    attn,
    object_score,
    global_score,
    norm_score,
    sample_key=0,
    seed=17,
    grid_h=24,
    grid_w=24,
):
    del sample_key, seed
    mask = _tag_v4_candidate_mask_from_policy(
        policy,
        selected_idx,
        attn,
        object_score,
        global_score,
        norm_score,
        grid_h,
        grid_w,
    )
    return torch.nonzero(mask, as_tuple=False).view(-1).long()


def _tag_hash_select_topk(candidate_idx, k, sample_key, seed, policy_id):
    if k <= 0 or candidate_idx is None or int(candidate_idx.numel()) == 0:
        return candidate_idx[:0] if torch.is_tensor(candidate_idx) else torch.empty(0, dtype=torch.long)
    candidate_idx = candidate_idx.long().view(-1)
    scores = _tag_hash_scores_for_indices(
        candidate_idx.detach().cpu().tolist(),
        sample_key,
        seed,
        policy_id,
        device=candidate_idx.device,
    )
    order = torch.argsort(scores, descending=True, stable=True)
    return candidate_idx[order[: min(int(k), int(candidate_idx.numel()))]].long()


def _tag_v4_ordered_hash_candidates(candidate_idx, sample_key, seed, policy_id):
    if candidate_idx is None or int(candidate_idx.numel()) == 0:
        return torch.empty(0, dtype=torch.long)
    candidate_idx = candidate_idx.long().view(-1)
    scores = _tag_hash_scores_for_indices(
        candidate_idx.detach().cpu().tolist(),
        sample_key,
        seed,
        policy_id,
        device=candidate_idx.device,
    )
    return candidate_idx[torch.argsort(scores, descending=True, stable=True)].long()


def _tag_v4_choose_drop_tokens(
    selected_idx,
    num_drop,
    attn,
    object_score,
    global_score,
    norm_score,
    object_protected_idx=None,
    coarse=4,
    grid_h=24,
    grid_w=24,
    cell_min=4,
):
    device = attn.device
    selected_idx = selected_idx.to(device=device, dtype=torch.long).view(-1)
    selected_idx = torch.unique(selected_idx[(selected_idx >= 0) & (selected_idx < int(attn.numel()))], sorted=True)
    num_drop = max(0, min(int(num_drop), int(selected_idx.numel())))
    if num_drop <= 0:
        return torch.empty(0, device=device, dtype=torch.long), int(cell_min)

    attn_r = _tag_rank_norm(attn)
    obj_r = _tag_rank_norm(object_score)
    glob_r = _tag_rank_norm(global_score)
    norm_r = _tag_rank_norm(norm_score)
    removable = 0.45 * glob_r + 0.25 * obj_r + 0.15 * attn_r + 0.15 * norm_r
    cell_ids = _tag_v2_cell_ids(int(attn.numel()), int(grid_h), int(grid_w), coarse_grid=coarse, device=device).long()
    num_cells = max(1, int(coarse) * int(coarse))

    protected = set()
    if object_protected_idx is not None and torch.is_tensor(object_protected_idx) and int(object_protected_idx.numel()) > 0:
        protected.update(int(x) for x in object_protected_idx.detach().cpu().view(-1).tolist())
    else:
        selected_obj = obj_r[selected_idx]
        order = torch.argsort(selected_obj, descending=True, stable=True)
        top = selected_idx[order[: min(24, int(selected_idx.numel()))]]
        protected.update(int(x) for x in top.detach().cpu().tolist())

    order = selected_idx[torch.argsort(removable[selected_idx], descending=False, stable=True)]
    for current_min in [int(cell_min), 3, 2, 1, 0]:
        drops = []
        counts = torch.bincount(cell_ids[selected_idx], minlength=num_cells).long()
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            if current_min > 0 and idx in protected:
                continue
            cell = int(cell_ids[idx].item())
            if int(counts[cell].item()) <= current_min:
                continue
            drops.append(idx)
            counts[cell] -= 1
            if len(drops) >= num_drop:
                return torch.tensor(drops, device=device, dtype=torch.long), int(current_min)
    fallback = order[:num_drop].long()
    return fallback, 0


_TAG_V4_RANDOM_SENTINEL_CONFIG = {
    "tag_v4_random_sentinel": {"policy": "low_score", "k": 8, "seed": 17, "policy_id": 41},
    "tag_v4_obj24_g96_lowscore_rand8": {"policy": "low_score", "k": 8, "seed": 17, "policy_id": 41},
    "tag_v4_obj24_g96_lowscore_rand12": {"policy": "low_score", "k": 12, "seed": 17, "policy_id": 42},
    "tag_v4_obj24_g96_far_rand8": {"policy": "far", "k": 8, "seed": 17, "policy_id": 43},
    "tag_v4_obj24_g96_ring_rand8": {"policy": "ring", "k": 8, "seed": 17, "policy_id": 44},
    "tag_v4_obj24_g96_hybrid_rand8": {"policy": "hybrid", "k": 8, "seed": 17, "policy_id": 45},
}


def _tag_v4_select_policy_tokens(
    policy,
    count,
    selected_base,
    excluded,
    attn,
    object_score,
    global_score,
    norm_score,
    sample_key,
    seed,
    policy_id,
    grid_h,
    grid_w,
):
    if count <= 0:
        return torch.empty(0, device=attn.device, dtype=torch.long), 0
    pool = _tag_v4_sentinel_pool(
        policy,
        selected_base,
        attn,
        object_score,
        global_score,
        norm_score,
        sample_key=sample_key,
        seed=seed,
        grid_h=grid_h,
        grid_w=grid_w,
    )
    if excluded:
        keep_mask = torch.tensor([int(x) not in excluded for x in pool.detach().cpu().tolist()], device=pool.device, dtype=torch.bool)
        pool = pool[keep_mask]
    ordered = _tag_v4_ordered_hash_candidates(pool, sample_key, seed, policy_id)
    return ordered[: min(int(count), int(ordered.numel()))].long(), int(pool.numel())


def _tag_v4_random_sentinel_complement(
    base_indices,
    attn,
    object_score,
    global_score,
    norm_score,
    K,
    variant,
    sample_key=0,
    seed=17,
    object_protected_idx=None,
    grid_h=None,
    grid_w=None,
):
    device = attn.device
    n = int(attn.numel())
    K = max(0, min(int(K), n))
    variant = str(variant or "tag_v4_obj24_g96_lowscore_rand8").lower()
    cfg = dict(_TAG_V4_RANDOM_SENTINEL_CONFIG.get(variant, _TAG_V4_RANDOM_SENTINEL_CONFIG["tag_v4_random_sentinel"]))
    policy = str(cfg["policy"])
    target = min(int(cfg["k"]), max(0, n - int(base_indices.numel())))
    seed = int(cfg.get("seed", seed))
    policy_id = int(cfg.get("policy_id", 40))
    grid_h, grid_w = (int(grid_h), int(grid_w)) if grid_h is not None and grid_w is not None else _tag_infer_grid_hw(n)
    base = torch.unique(base_indices.to(device=device, dtype=torch.long).view(-1), sorted=True)
    base = _tag_v3_finalize_indices(base, K, global_score)
    excluded = set(int(x) for x in base.detach().cpu().tolist())

    sentinel_parts = []
    pool_size = 0
    if policy == "hybrid":
        for sub_policy, sub_k, sub_policy_id in [("low_score", 4, 101), ("far", 2, 102), ("ring", 2, 103)]:
            chosen, sub_pool = _tag_v4_select_policy_tokens(
                sub_policy,
                min(sub_k, target - sum(int(p.numel()) for p in sentinel_parts)),
                base,
                excluded,
                attn,
                object_score,
                global_score,
                norm_score,
                sample_key,
                seed,
                sub_policy_id,
                grid_h,
                grid_w,
            )
            pool_size += sub_pool
            if chosen.numel() > 0:
                sentinel_parts.append(chosen)
                excluded.update(int(x) for x in chosen.detach().cpu().tolist())
            if sum(int(p.numel()) for p in sentinel_parts) >= target:
                break
    else:
        chosen, pool_size = _tag_v4_select_policy_tokens(
            policy,
            target,
            base,
            excluded,
            attn,
            object_score,
            global_score,
            norm_score,
            sample_key,
            seed,
            policy_id,
            grid_h,
            grid_w,
        )
        if chosen.numel() > 0:
            sentinel_parts.append(chosen)
            excluded.update(int(x) for x in chosen.detach().cpu().tolist())

    sentinel = torch.cat(sentinel_parts).long() if sentinel_parts else torch.empty(0, device=device, dtype=torch.long)
    sentinel = torch.unique(sentinel, sorted=True)
    if int(sentinel.numel()) < target:
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        blocked = set(int(x) for x in base.detach().cpu().tolist())
        blocked.update(int(x) for x in sentinel.detach().cpu().tolist())
        fallback = all_idx[torch.tensor([int(x) not in blocked for x in all_idx.detach().cpu().tolist()], device=device)]
        fallback_order = _tag_v4_ordered_hash_candidates(fallback, sample_key, seed + 29, policy_id + 29)
        need = target - int(sentinel.numel())
        if fallback_order.numel() > 0:
            sentinel = torch.unique(torch.cat([sentinel, fallback_order[:need].long()]), sorted=True)

    sentinel = sentinel[:target].long()
    drops, drop_cell_min = _tag_v4_choose_drop_tokens(
        base,
        int(sentinel.numel()),
        attn,
        object_score,
        global_score,
        norm_score,
        object_protected_idx=object_protected_idx,
        grid_h=grid_h,
        grid_w=grid_w,
    )
    final_mask = torch.zeros(n, device=device, dtype=torch.bool)
    final_mask[base.long()] = True
    if drops.numel() > 0:
        final_mask[drops.long()] = False
    if sentinel.numel() > 0:
        final_mask[sentinel.long()] = True
    final = torch.nonzero(final_mask, as_tuple=False).view(-1).long()
    final = _tag_v3_finalize_indices(final, K, global_score)
    diag = {
        "selector_mode": "tag_v4_random_sentinel",
        "tag_v4_variant": variant,
        "base_tokens": int(base.numel()),
        "sentinel_policy": policy,
        "sentinel_target": int(target),
        "sentinel_actual": int(sentinel.numel()),
        "drop_actual": int(drops.numel()),
        "candidate_pool_size": int(pool_size),
        "drop_cell_min_final": int(drop_cell_min),
        "sample_key": int(sample_key),
        "sentinel_tokens": [int(x) for x in sentinel.detach().cpu().tolist()],
        "drop_tokens": [int(x) for x in drops.detach().cpu().tolist()],
        "fallback_reason": "none",
    }
    return final.long(), diag


def _tag_v4_log(diag):
    print(
        "[TAG-V4-RANDOM-SENTINEL] "
        f"variant={diag.get('tag_v4_variant', 'tag_v4_obj24_g96_lowscore_rand8')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"base_tokens={int(diag.get('base_tokens', 0))} "
        f"sentinel_policy={diag.get('sentinel_policy', 'low_score')} "
        f"sentinel_target={int(diag.get('sentinel_target', 0))} "
        f"sentinel_actual={int(diag.get('sentinel_actual', 0))} "
        f"drop_actual={int(diag.get('drop_actual', 0))} "
        f"candidate_pool_size={int(diag.get('candidate_pool_size', 0))} "
        f"drop_cell_min_final={int(diag.get('drop_cell_min_final', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v4_random_sentinel_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v4_variant="tag_v4_obj24_g96_lowscore_rand8",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v4_variant or "tag_v4_obj24_g96_lowscore_rand8").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "tag_v4_variant": variant,
            "final_tokens": int(selected.numel()),
            "base_tokens": int(selected.numel()),
            "sentinel_policy": "none",
            "sentinel_target": 0,
            "sentinel_actual": 0,
            "drop_actual": 0,
            "candidate_pool_size": 0,
            "drop_cell_min_final": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v4_random_sentinel", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v4_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            device = image_token.device
            rows, cols = _sota_grid_shape(n)
            token = image_token.float()
            object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
                token, image_attention, rows, cols, esp=esp
            )
            del local
            cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            object_target = min(keep, max(1, _tag_v2_scaled(24, keep)))
            global_target = min(keep - object_target, max(1, _tag_v2_scaled(96, keep)))
            object_ids = _tag_v3_select_object_nms(
                object_score,
                torch.ones(n, device=device, dtype=torch.bool),
                cell_id,
                neighbor_idx,
                neighbor_mask,
                object_target,
                cell_cap=4,
                local_cap=2,
            )
            if object_ids.numel() > 0:
                selected_mask[object_ids.long()] = True
            masked_global = torch.where(~selected_mask, global_score, torch.full_like(global_score, float("-inf")))
            global_ids = _tag_v2_select_global_by_cell_quota(masked_global, cell_id, global_target, min_per_cell=1)
            if global_ids.numel() > 0:
                selected_mask[global_ids.long()] = True
            fill_ids = _tag_v2_top_unselected(global_score, selected_mask, keep - int(selected_mask.sum().item()))
            if fill_ids.numel() > 0:
                selected_mask[fill_ids.long()] = True
            base = _tag_v3_finalize_indices(torch.nonzero(selected_mask, as_tuple=False).view(-1), keep, global_score)
            object_protected = object_ids
            sample_key = _tag_v4_sample_key(attn, norm)
            selected, diag = _tag_v4_random_sentinel_complement(
                base,
                attn,
                object_score,
                global_score,
                norm,
                keep,
                variant,
                sample_key=sample_key,
                object_protected_idx=object_protected,
                grid_h=rows,
                grid_w=cols,
            )
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            selected_mask[selected.long()] = True
            object_actual = int(sum(1 for idx in object_ids.tolist() if bool(selected_mask[int(idx)].item())))
            global_actual = int(sum(1 for idx in global_ids.tolist() if bool(selected_mask[int(idx)].item())))
            fill_actual = max(0, int(selected.numel()) - object_actual - global_actual)
            diag.update(
                {
                    "final_tokens": int(selected.numel()),
                    "object_actual": object_actual,
                    "global_actual": global_actual,
                    "fill_actual": fill_actual,
                    "selector_ms": (time.perf_counter() - started) * 1000.0,
                    "fallback_reason": "none",
                }
            )
        _sota_log("tag_v4_random_sentinel", keep, selected, object_score, diag.get("sentinel_actual", 0), started, "none")
        _tag_v4_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "tag_v4_variant": variant,
            "final_tokens": int(selected.numel()),
            "base_tokens": 0,
            "sentinel_policy": "fallback",
            "sentinel_target": 0,
            "sentinel_actual": 0,
            "drop_actual": 0,
            "candidate_pool_size": 0,
            "drop_cell_min_final": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v4_random_sentinel", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v4_log(diag)
        return (selected, diag) if return_diagnostics else selected


_TAG_V4_STRUCTLOW_CONFIG = {
    "tag_v4_structlow_sentinel": {"k": 12, "seed": 17, "policy_id": 61},
    "tag_v4_obj24_g96_structlow_r12": {"k": 12, "seed": 17, "policy_id": 61},
}


def _tag_v4_structlow_candidate_pool(
    selected_idx,
    attn,
    object_score,
    global_score,
    norm_score,
    target=12,
):
    device = attn.device
    n = int(attn.numel())
    selected_mask = torch.zeros(n, dtype=torch.bool, device=device)
    if selected_idx is not None and int(selected_idx.numel()) > 0:
        selected_idx = selected_idx.to(device=device, dtype=torch.long).view(-1)
        selected_idx = selected_idx[(selected_idx >= 0) & (selected_idx < n)]
        selected_mask[selected_idx] = True
    unselected = ~selected_mask

    obj_r = _tag_rank_norm(object_score)
    glob_r = _tag_rank_norm(global_score)
    norm_r = _tag_rank_norm(norm_score)
    target = max(0, int(target))
    stages = [
        unselected & (norm_r >= 0.20) & (obj_r <= 0.60) & (glob_r <= 0.60),
        unselected & (norm_r >= 0.20) & (obj_r <= 0.75) & (glob_r <= 0.75),
        unselected & (norm_r >= 0.10) & (obj_r <= 0.80) & (glob_r <= 0.80),
        unselected & (norm_r >= 0.10),
        unselected,
    ]
    last_pool = torch.empty(0, device=device, dtype=torch.long)
    last_stage = len(stages) - 1
    for stage, mask in enumerate(stages):
        pool = torch.nonzero(mask, as_tuple=False).view(-1).long()
        last_pool = pool
        last_stage = stage
        if int(pool.numel()) >= target:
            return pool, stage
    return last_pool, last_stage


def _tag_v4_structlow_pivots(selected_idx, object_protected_idx, importance_score, cell_ids, max_pivots=48):
    device = importance_score.device
    selected_idx = selected_idx.to(device=device, dtype=torch.long).view(-1)
    selected_idx = torch.unique(selected_idx[(selected_idx >= 0) & (selected_idx < int(importance_score.numel()))], sorted=True)
    pivot_values = []
    if object_protected_idx is not None and torch.is_tensor(object_protected_idx) and int(object_protected_idx.numel()) > 0:
        pivot_values.extend(int(x) for x in object_protected_idx.detach().cpu().view(-1).tolist())

    if int(selected_idx.numel()) > 0:
        selected_cells = torch.unique(cell_ids[selected_idx.long()]).detach().cpu().tolist()
        for cell in selected_cells:
            in_cell = selected_idx[cell_ids[selected_idx.long()] == int(cell)]
            if int(in_cell.numel()) <= 0:
                continue
            best = in_cell[torch.argmax(importance_score[in_cell.long()].float())]
            pivot_values.append(int(best.item()))

    seen = set()
    deduped = []
    for idx in pivot_values:
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        deduped.append(idx)
        if len(deduped) >= int(max_pivots):
            break
    return torch.tensor(deduped, device=device, dtype=torch.long)


def _tag_v4_structlow_redundancy_gap(image_token, candidate_idx, pivot_idx, esp=1e-6):
    device = image_token.device
    if candidate_idx is None or int(candidate_idx.numel()) == 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    candidate_idx = candidate_idx.to(device=device, dtype=torch.long).view(-1)
    if pivot_idx is None or int(pivot_idx.numel()) == 0:
        return torch.zeros(int(candidate_idx.numel()), device=device, dtype=torch.float32)
    pivot_idx = pivot_idx.to(device=device, dtype=torch.long).view(-1)
    token = image_token.float()
    cand = token[candidate_idx]
    piv = token[pivot_idx]
    cand = cand / cand.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    piv = piv / piv.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    sims = cand @ piv.transpose(0, 1)
    gap = 1.0 - sims.max(dim=1).values
    return _tag_rank_norm(gap.clamp_min(0.0))


def _tag_v4_structlow_select_sentinels(
    candidate_idx,
    score,
    cell_ids,
    target,
    sample_key=0,
    seed=17,
    policy_id=61,
):
    if target <= 0 or candidate_idx is None or int(candidate_idx.numel()) == 0:
        device = score.device if torch.is_tensor(score) else None
        return torch.empty(0, device=device, dtype=torch.long), 0
    candidate_idx = candidate_idx.long().view(-1)
    target = min(int(target), int(candidate_idx.numel()))
    local_score = score[candidate_idx].float()
    hash_scores = _tag_hash_scores_for_indices(
        candidate_idx.detach().cpu().tolist(),
        sample_key,
        seed,
        policy_id,
        device=candidate_idx.device,
    )
    order_score = local_score + 1e-6 * hash_scores
    order = candidate_idx[torch.argsort(order_score, descending=True, stable=True)]

    for cap in [2, 3, max(999999, target)]:
        chosen = []
        counts = {}
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            cell = int(cell_ids[idx].item())
            if counts.get(cell, 0) >= int(cap):
                continue
            chosen.append(idx)
            counts[cell] = counts.get(cell, 0) + 1
            if len(chosen) >= target:
                return torch.tensor(chosen, device=candidate_idx.device, dtype=torch.long), int(cap)
    return order[:target].long(), 0


def _tag_v4_structlow_sentinel_complement(
    base_indices,
    image_token,
    attn,
    object_score,
    global_score,
    norm_score,
    local_score,
    K,
    variant,
    sample_key=0,
    seed=17,
    object_protected_idx=None,
    grid_h=None,
    grid_w=None,
    esp=1e-6,
):
    device = attn.device
    n = int(attn.numel())
    K = max(0, min(int(K), n))
    variant = str(variant or "tag_v4_obj24_g96_structlow_r12").lower()
    cfg = dict(_TAG_V4_STRUCTLOW_CONFIG.get(variant, _TAG_V4_STRUCTLOW_CONFIG["tag_v4_structlow_sentinel"]))
    target = min(int(cfg.get("k", 12)), max(0, n - int(base_indices.numel())))
    seed = int(cfg.get("seed", seed))
    policy_id = int(cfg.get("policy_id", 61))
    grid_h, grid_w = (int(grid_h), int(grid_w)) if grid_h is not None and grid_w is not None else _tag_infer_grid_hw(n)

    base = torch.unique(base_indices.to(device=device, dtype=torch.long).view(-1), sorted=True)
    base = _tag_v3_finalize_indices(base, K, global_score)
    cell_ids = _tag_v2_cell_ids(n, grid_h, grid_w, coarse_grid=4, device=device).long()
    candidate_pool, relax_stage = _tag_v4_structlow_candidate_pool(
        base,
        attn,
        object_score,
        global_score,
        norm_score,
        target=target,
    )

    importance = _minmax(0.45 * global_score.float() + 0.25 * object_score.float() + 0.15 * attn.float() + 0.15 * norm_score.float(), esp=esp)
    score = torch.full((n,), float("-inf"), device=device, dtype=torch.float32)
    if int(candidate_pool.numel()) > 0:
        base_cell_counts = torch.bincount(cell_ids[base.long()], minlength=16).float()
        coverage_raw = 1.0 / torch.sqrt(base_cell_counts[cell_ids[candidate_pool.long()]].float() + 1.0)
        low_raw = 1.0 - _tag_rank_norm(0.5 * object_score[candidate_pool.long()].float() + 0.5 * global_score[candidate_pool.long()].float())
        coverage = _tag_rank_norm(coverage_raw)
        boundary = _tag_rank_norm(local_score[candidate_pool.long()].float())
        pivots = _tag_v4_structlow_pivots(base, object_protected_idx, importance, cell_ids, max_pivots=48)
        redundancy_gap = _tag_v4_structlow_redundancy_gap(image_token, candidate_pool, pivots, esp=esp)
        weak_importance = _tag_rank_norm(importance[candidate_pool.long()].float())
        pool_score = (
            0.30 * low_raw
            + 0.25 * coverage
            + 0.20 * boundary
            + 0.15 * redundancy_gap
            + 0.10 * weak_importance
        )
        score[candidate_pool.long()] = pool_score.float()

    sentinel, cell_cap_final = _tag_v4_structlow_select_sentinels(
        candidate_pool,
        score,
        cell_ids,
        target,
        sample_key=sample_key,
        seed=seed,
        policy_id=policy_id,
    )
    sentinel = torch.unique(sentinel.long(), sorted=True)
    if int(sentinel.numel()) < target:
        blocked = set(int(x) for x in base.detach().cpu().tolist())
        blocked.update(int(x) for x in sentinel.detach().cpu().tolist())
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        fallback = all_idx[torch.tensor([int(x) not in blocked for x in all_idx.detach().cpu().tolist()], device=device)]
        fallback_order = _tag_v4_ordered_hash_candidates(fallback, sample_key, seed + 31, policy_id + 31)
        need = target - int(sentinel.numel())
        if fallback_order.numel() > 0:
            sentinel = torch.unique(torch.cat([sentinel, fallback_order[:need].long()]), sorted=True)

    sentinel = sentinel[:target].long()
    drops, drop_cell_min = _tag_v4_choose_drop_tokens(
        base,
        int(sentinel.numel()),
        attn,
        object_score,
        global_score,
        norm_score,
        object_protected_idx=object_protected_idx,
        grid_h=grid_h,
        grid_w=grid_w,
    )
    final_mask = torch.zeros(n, device=device, dtype=torch.bool)
    final_mask[base.long()] = True
    if drops.numel() > 0:
        final_mask[drops.long()] = False
    if sentinel.numel() > 0:
        final_mask[sentinel.long()] = True
    final = torch.nonzero(final_mask, as_tuple=False).view(-1).long()
    final = _tag_v3_finalize_indices(final, K, global_score)
    diag = {
        "selector_mode": "tag_v4_structlow_sentinel",
        "tag_v4_variant": variant,
        "base_tokens": int(base.numel()),
        "sentinel_policy": "structlow",
        "sentinel_target": int(target),
        "sentinel_actual": int(sentinel.numel()),
        "drop_actual": int(drops.numel()),
        "candidate_pool_size": int(candidate_pool.numel()),
        "candidate_relax_stage": int(relax_stage),
        "selection_cell_cap_final": int(cell_cap_final),
        "drop_cell_min_final": int(drop_cell_min),
        "sample_key": int(sample_key),
        "sentinel_tokens": [int(x) for x in sentinel.detach().cpu().tolist()],
        "drop_tokens": [int(x) for x in drops.detach().cpu().tolist()],
        "fallback_reason": "none",
    }
    return final.long(), diag


def _tag_v4_structlow_log(diag):
    print(
        "[TAG-V4-STRUCTLOW-SENTINEL] "
        f"variant={diag.get('tag_v4_variant', 'tag_v4_obj24_g96_structlow_r12')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"base_tokens={int(diag.get('base_tokens', 0))} "
        f"sentinel_target={int(diag.get('sentinel_target', 0))} "
        f"sentinel_actual={int(diag.get('sentinel_actual', 0))} "
        f"drop_actual={int(diag.get('drop_actual', 0))} "
        f"candidate_pool_size={int(diag.get('candidate_pool_size', 0))} "
        f"candidate_relax_stage={int(diag.get('candidate_relax_stage', 0))} "
        f"selection_cell_cap_final={int(diag.get('selection_cell_cap_final', 0))} "
        f"drop_cell_min_final={int(diag.get('drop_cell_min_final', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v4_structlow_sentinel_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v4_variant="tag_v4_obj24_g96_structlow_r12",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v4_variant or "tag_v4_obj24_g96_structlow_r12").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "tag_v4_structlow_sentinel",
            "tag_v4_variant": variant,
            "final_tokens": int(selected.numel()),
            "base_tokens": int(selected.numel()),
            "sentinel_policy": "none",
            "sentinel_target": 0,
            "sentinel_actual": 0,
            "drop_actual": 0,
            "candidate_pool_size": 0,
            "candidate_relax_stage": 0,
            "selection_cell_cap_final": 0,
            "drop_cell_min_final": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v4_structlow_sentinel", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v4_structlow_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            device = image_token.device
            rows, cols = _sota_grid_shape(n)
            token = image_token.float()
            object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
                token, image_attention, rows, cols, esp=esp
            )
            cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            object_target = min(keep, max(1, _tag_v2_scaled(24, keep)))
            global_target = min(keep - object_target, max(1, _tag_v2_scaled(96, keep)))
            object_ids = _tag_v3_select_object_nms(
                object_score,
                torch.ones(n, device=device, dtype=torch.bool),
                cell_id,
                neighbor_idx,
                neighbor_mask,
                object_target,
                cell_cap=4,
                local_cap=2,
            )
            if object_ids.numel() > 0:
                selected_mask[object_ids.long()] = True
            masked_global = torch.where(~selected_mask, global_score, torch.full_like(global_score, float("-inf")))
            global_ids = _tag_v2_select_global_by_cell_quota(masked_global, cell_id, global_target, min_per_cell=1)
            if global_ids.numel() > 0:
                selected_mask[global_ids.long()] = True
            fill_ids = _tag_v2_top_unselected(global_score, selected_mask, keep - int(selected_mask.sum().item()))
            if fill_ids.numel() > 0:
                selected_mask[fill_ids.long()] = True
            base = _tag_v3_finalize_indices(torch.nonzero(selected_mask, as_tuple=False).view(-1), keep, global_score)
            sample_key = _tag_v4_sample_key(attn, norm)
            selected, diag = _tag_v4_structlow_sentinel_complement(
                base,
                token,
                attn,
                object_score,
                global_score,
                norm,
                local,
                keep,
                variant,
                sample_key=sample_key,
                object_protected_idx=object_ids,
                grid_h=rows,
                grid_w=cols,
                esp=esp,
            )
            selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
            selected_mask[selected.long()] = True
            object_actual = int(sum(1 for idx in object_ids.tolist() if bool(selected_mask[int(idx)].item())))
            global_actual = int(sum(1 for idx in global_ids.tolist() if bool(selected_mask[int(idx)].item())))
            fill_actual = max(0, int(selected.numel()) - object_actual - global_actual)
            diag.update(
                {
                    "final_tokens": int(selected.numel()),
                    "object_actual": object_actual,
                    "global_actual": global_actual,
                    "fill_actual": fill_actual,
                    "selector_ms": (time.perf_counter() - started) * 1000.0,
                    "fallback_reason": "none",
                }
            )
        _sota_log("tag_v4_structlow_sentinel", keep, selected, object_score, diag.get("sentinel_actual", 0), started, "none")
        _tag_v4_structlow_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "selector_mode": "tag_v4_structlow_sentinel",
            "tag_v4_variant": variant,
            "final_tokens": int(selected.numel()),
            "base_tokens": 0,
            "sentinel_policy": "fallback",
            "sentinel_target": 0,
            "sentinel_actual": 0,
            "drop_actual": 0,
            "candidate_pool_size": 0,
            "candidate_relax_stage": 0,
            "selection_cell_cap_final": 0,
            "drop_cell_min_final": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v4_structlow_sentinel", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v4_structlow_log(diag)
        return (selected, diag) if return_diagnostics else selected


_TAG_V5_RAGS_BASE_CONFIG = {
    "tag_v5_rags": {"anchor": 16, "layout": 16, "low": 16, "bridge": 16, "extra": 16, "tag": 40, "fill": 8},
    "tag_v5_rags_g80_tag40_f8": {"anchor": 16, "layout": 16, "low": 16, "bridge": 16, "extra": 16, "tag": 40, "fill": 8},
    "tag_v5_rags_g72_tag48_f8": {"anchor": 16, "layout": 16, "low": 16, "bridge": 12, "extra": 12, "tag": 48, "fill": 8},
    "tag_v5_rags_g88_tag32_f8": {"anchor": 16, "layout": 16, "low": 16, "bridge": 20, "extra": 20, "tag": 32, "fill": 8},
}


def _tag_v5_rags_variant_config(variant, keep):
    variant = str(variant or "tag_v5_rags_g80_tag40_f8").lower()
    base = dict(_TAG_V5_RAGS_BASE_CONFIG.get(variant, _TAG_V5_RAGS_BASE_CONFIG["tag_v5_rags_g80_tag40_f8"]))
    keep = max(0, int(keep))
    base_total = int(sum(base.values()))
    if keep == base_total:
        cfg = base
    elif keep <= 0:
        cfg = {key: 0 for key in base}
    else:
        raw = {key: float(value) * float(keep) / float(max(1, base_total)) for key, value in base.items()}
        cfg = {key: int(math.floor(value)) for key, value in raw.items()}
        diff = int(keep - sum(cfg.values()))
        order = sorted(raw, key=lambda key: (raw[key] - cfg[key], base[key]), reverse=True)
        while diff > 0:
            for key in order:
                if diff <= 0:
                    break
                cfg[key] += 1
                diff -= 1
        while diff < 0:
            for key in reversed(order):
                if diff >= 0:
                    break
                if cfg[key] > 0:
                    cfg[key] -= 1
                    diff += 1
    cfg["global"] = int(cfg.get("anchor", 0) + cfg.get("layout", 0) + cfg.get("low", 0) + cfg.get("bridge", 0) + cfg.get("extra", 0))
    cfg["keep"] = keep
    return cfg


def _tag_v5_hash01(token_idx, sample_seed, policy_seed=20260623):
    idx = token_idx.to(dtype=torch.int64)
    modulus = 2147483647
    sample_seed = int(sample_seed) % modulus
    policy_seed = int(policy_seed) % modulus
    value = (idx * 1103515245 + sample_seed * 12345 + policy_seed) % modulus
    return value.to(dtype=torch.float32) / 2147483647.0


def _tag_v5_selected_mask(n, selected_idx, device):
    mask = torch.zeros(int(n), device=device, dtype=torch.bool)
    if selected_idx is not None and int(selected_idx.numel()) > 0:
        idx = selected_idx.to(device=device, dtype=torch.long).view(-1)
        idx = idx[(idx >= 0) & (idx < int(n))]
        if int(idx.numel()) > 0:
            mask[idx] = True
    return mask


def _tag_v5_masked_topk(score, candidate_mask, count):
    count = max(0, int(count))
    if count <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    masked = torch.where(candidate_mask.bool(), score.float(), torch.full_like(score.float(), float("-inf")))
    finite = int(torch.isfinite(masked).sum().item())
    if finite <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    return torch.topk(masked, k=min(count, finite)).indices.long()


def _tag_v5_add_indices(selected_mask, idx):
    if idx is not None and int(idx.numel()) > 0:
        selected_mask[idx.to(device=selected_mask.device, dtype=torch.long).view(-1)] = True
    return selected_mask


def _tag_v5_select_one_per_block(score, selected_mask, cell_id, target):
    device = score.device
    target = max(0, min(int(target), int(score.numel())))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    chosen = []
    candidate_mask = ~selected_mask.bool()
    for cell in range(num_cells):
        ids = torch.nonzero((cell_id == int(cell)) & candidate_mask, as_tuple=False).view(-1)
        if ids.numel() <= 0:
            ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() <= 0:
            continue
        chosen.append(ids[torch.argmax(score[ids].float())])
    if not chosen:
        return _tag_v5_masked_topk(score, candidate_mask, target)
    chosen = torch.stack(chosen).long()
    if int(chosen.numel()) > target:
        chosen = chosen[torch.argsort(score[chosen].float(), descending=True)[:target]]
    if int(chosen.numel()) < target:
        temp_mask = selected_mask.clone()
        temp_mask[chosen.long()] = True
        fill = _tag_v5_masked_topk(score, ~temp_mask, target - int(chosen.numel()))
        if int(fill.numel()) > 0:
            chosen = torch.unique(torch.cat([chosen, fill.long()]), sorted=True)
    return chosen[:target].long()


def _tag_v5_select_layout(score, selected_mask, cell_id, object_score, norm_score, target):
    device = score.device
    target = max(0, min(int(target), int(score.numel())))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    n = int(score.numel())
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    p20 = torch.quantile(norm_score.float(), 0.20)
    p70 = torch.quantile(object_score.float(), 0.70)
    selected = []
    used = selected_mask.clone()
    stage_masks = [
        (~used) & (norm_score.float() >= p20) & (object_score.float() <= p70),
        (~used) & (norm_score.float() >= p20),
        ~used,
    ]
    for cell in range(num_cells):
        local = torch.empty(0, device=device, dtype=torch.long)
        for mask in stage_masks:
            local = torch.nonzero((cell_id == int(cell)) & mask, as_tuple=False).view(-1)
            if int(local.numel()) > 0:
                break
        if int(local.numel()) <= 0:
            continue
        idx = local[torch.argmax(score[local].float())]
        selected.append(idx)
        used[idx.long()] = True
    if selected:
        selected = torch.stack(selected).long()
        if int(selected.numel()) > target:
            selected = selected[torch.argsort(score[selected].float(), descending=True)[:target]]
    else:
        selected = torch.empty(0, device=device, dtype=torch.long)
    if int(selected.numel()) < target:
        used = selected_mask.clone()
        if int(selected.numel()) > 0:
            used[selected.long()] = True
        fill = _tag_v5_masked_topk(score, ~used, target - int(selected.numel()))
        if int(fill.numel()) > 0:
            selected = torch.unique(torch.cat([selected, fill.long()]), sorted=True)
    return selected[:target].long()


def _tag_v5_select_low_by_block(selected_mask, cell_id, object_score, global_score, norm_score, target, sample_key):
    device = object_score.device
    target = max(0, min(int(target), int(object_score.numel())))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), 0.0
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    obj_r = _tag_rank_norm(object_score.float())
    glob_r = _tag_rank_norm(global_score.float())
    norm_r = _tag_rank_norm(norm_score.float())
    stage_defs = [
        (0.60, 0.60, 0.20),
        (0.70, 0.70, 0.15),
        (0.80, 0.80, 0.10),
        (1.01, 1.01, -0.01),
    ]
    selected = []
    stages_used = []
    used = selected_mask.clone()
    hash_score = _tag_v5_hash01(torch.arange(int(object_score.numel()), device=device), sample_key, policy_seed=20260623)
    for cell in range(num_cells):
        local = torch.empty(0, device=device, dtype=torch.long)
        used_stage = len(stage_defs) - 1
        for stage, (obj_thr, glob_thr, norm_thr) in enumerate(stage_defs):
            mask = (
                (~used)
                & (cell_id == int(cell))
                & (obj_r <= float(obj_thr))
                & (glob_r <= float(glob_thr))
                & (norm_r >= float(norm_thr))
            )
            local = torch.nonzero(mask, as_tuple=False).view(-1)
            if int(local.numel()) > 0:
                used_stage = stage
                break
        if int(local.numel()) <= 0:
            continue
        idx = local[torch.argmax(hash_score[local].float())]
        selected.append(idx)
        stages_used.append(float(used_stage))
        used[idx.long()] = True
    if selected:
        selected = torch.stack(selected).long()
    else:
        selected = torch.empty(0, device=device, dtype=torch.long)
    if int(selected.numel()) > target:
        selected = selected[torch.argsort(hash_score[selected].float(), descending=True)[:target]]
    if int(selected.numel()) < target:
        used = selected_mask.clone()
        if int(selected.numel()) > 0:
            used[selected.long()] = True
        fill = _tag_v5_masked_topk(hash_score, ~used, target - int(selected.numel()))
        if int(fill.numel()) > 0:
            selected = torch.unique(torch.cat([selected, fill.long()]), sorted=True)
            stages_used.extend([float(len(stage_defs) - 1)] * int(fill.numel()))
    mean_stage = sum(stages_used) / max(1, len(stages_used))
    return selected[:target].long(), float(mean_stage)


def _tag_v5_select_with_cell_cap(score, selected_mask, cell_id, target, cell_cap=2):
    device = score.device
    target = max(0, min(int(target), int(score.numel())))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    order = _tag_v5_masked_topk(score, ~selected_mask.bool(), int(score.numel()))
    chosen = []
    counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    for cap in [max(1, int(cell_cap)), max(2, int(cell_cap) + 1), 999999]:
        chosen = []
        counts.zero_()
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            cell = int(cell_id[idx].item())
            if int(counts[cell].item()) >= cap:
                continue
            chosen.append(idx)
            counts[cell] += 1
            if len(chosen) >= target:
                return torch.tensor(chosen, device=device, dtype=torch.long)
    return torch.tensor(chosen[:target], device=device, dtype=torch.long)


def _tag_v5_relation_anchor_pool(selected_mask, rel_score, rows, cols, max_anchors=8):
    device = rel_score.device
    n = int(rel_score.numel())
    ids = torch.arange(n, device=device, dtype=torch.long)
    row = ids // max(1, int(cols))
    col = ids % max(1, int(cols))
    selected_idx = torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1)
    pool_score = torch.where(selected_mask.bool(), rel_score.float() + 0.05, rel_score.float())
    order = torch.argsort(pool_score.float(), descending=True)
    for min_dist in [3.0, 2.0, 0.0]:
        chosen = []
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            if chosen and min_dist > 0:
                prev = torch.tensor(chosen, device=device, dtype=torch.long)
                dist = torch.sqrt((row[prev].float() - float(row[idx].item())) ** 2 + (col[prev].float() - float(col[idx].item())) ** 2)
                if bool((dist < float(min_dist)).any().item()):
                    continue
            chosen.append(idx)
            if len(chosen) >= int(max_anchors):
                return torch.tensor(chosen, device=device, dtype=torch.long)
        if len(chosen) >= min(4, int(max_anchors)) or min_dist == 0.0:
            return torch.tensor(chosen[: int(max_anchors)], device=device, dtype=torch.long)
    if int(selected_idx.numel()) > 0:
        return selected_idx[: int(max_anchors)].long()
    return torch.empty(0, device=device, dtype=torch.long)


def _tag_v5_anchor_pairs(anchor_idx, rel_score, rows, cols, max_pairs=32):
    device = rel_score.device
    if anchor_idx is None or int(anchor_idx.numel()) < 2:
        return [], 0
    anchor_idx = anchor_idx.to(device=device, dtype=torch.long).view(-1)
    row = anchor_idx // max(1, int(cols))
    col = anchor_idx % max(1, int(cols))
    pairs = []
    max_dist = math.sqrt(float(max(1, rows * rows + cols * cols)))
    for i in range(int(anchor_idx.numel())):
        for j in range(i + 1, int(anchor_idx.numel())):
            dr = float((row[i] - row[j]).abs().item())
            dc = float((col[i] - col[j]).abs().item())
            dist = math.sqrt(dr * dr + dc * dc)
            if dist < 4.0:
                continue
            score = float(rel_score[anchor_idx[i]].item()) + float(rel_score[anchor_idx[j]].item()) + 0.10 * (dist / max_dist)
            pairs.append((score, int(anchor_idx[i].item()), int(anchor_idx[j].item())))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [(a, b) for _score, a, b in pairs[: int(max_pairs)]], len(pairs)


def _tag_v5_corridor_mask(a, b, rows_vec, cols_vec, rows, cols, width):
    ar = float(a // max(1, int(cols)))
    ac = float(a % max(1, int(cols)))
    br = float(b // max(1, int(cols)))
    bc = float(b % max(1, int(cols)))
    vr = br - ar
    vc = bc - ac
    denom = vr * vr + vc * vc + 1e-6
    ur = rows_vec.float() - ar
    uc = cols_vec.float() - ac
    t = ((ur * vr + uc * vc) / denom).clamp(0.0, 1.0)
    proj_r = ar + t * vr
    proj_c = ac + t * vc
    dist = torch.sqrt((rows_vec.float() - proj_r) ** 2 + (cols_vec.float() - proj_c) ** 2)
    return dist <= float(width)


def _tag_v5_select_bridge(
    selected_mask,
    image_token,
    rel_score,
    object_score,
    global_score,
    norm_score,
    local_score,
    neighbor_idx,
    neighbor_mask,
    rows,
    cols,
    target,
    sample_key,
    esp=1e-6,
):
    device = rel_score.device
    n = int(rel_score.numel())
    target = max(0, min(int(target), n))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), 0, 0
    ids = torch.arange(n, device=device, dtype=torch.long)
    row = ids // max(1, int(cols))
    col = ids % max(1, int(cols))
    anchors = _tag_v5_relation_anchor_pool(selected_mask, rel_score, rows, cols, max_anchors=8)
    pairs, pair_count = _tag_v5_anchor_pairs(anchors, rel_score, rows, cols, max_pairs=32)
    low_prior = 1.0 - _tag_rank_norm(object_score.float() + global_score.float())
    hash_score = _tag_v5_hash01(ids, sample_key, policy_seed=20260624)
    base_score = 0.35 * _tag_rank_norm(local_score.float()) + 0.25 * _tag_rank_norm(norm_score.float()) + 0.20 * low_prior + 0.20 * hash_score
    selected = []
    blocked = selected_mask.clone()
    local_blocked = torch.zeros(n, device=device, dtype=torch.bool)
    p20 = torch.quantile(norm_score.float(), 0.20)
    fallback_stage = 0
    for stage, (width, norm_floor) in enumerate([(1.25, p20), (1.75, torch.quantile(norm_score.float(), 0.10))]):
        fallback_stage = stage
        for a, b in pairs:
            if len(selected) >= target:
                break
            corridor = _tag_v5_corridor_mask(a, b, row, col, rows, cols, width)
            mask = corridor & (~blocked) & (~local_blocked) & (norm_score.float() >= norm_floor)
            cand = torch.nonzero(mask, as_tuple=False).view(-1)
            if int(cand.numel()) <= 0:
                continue
            idx = cand[torch.argmax(base_score[cand].float())]
            idx_int = int(idx.item())
            selected.append(idx_int)
            blocked[idx.long()] = True
            local_blocked[idx.long()] = True
            neigh = neighbor_idx[idx.long()][neighbor_mask[idx.long()]].long()
            if int(neigh.numel()) > 0:
                local_blocked[neigh] = True
        if len(selected) >= target:
            break
    if len(selected) < target:
        fallback_stage = 2
        used = selected_mask.clone()
        if selected:
            used[torch.tensor(selected, device=device, dtype=torch.long)] = True
        fill = _tag_v5_masked_topk(base_score, ~used, target - len(selected))
        if int(fill.numel()) > 0:
            selected.extend(int(x) for x in fill.detach().cpu().tolist())
    selected = selected[:target]
    return torch.tensor(selected, device=device, dtype=torch.long), int(pair_count), int(fallback_stage)


def _tag_v5_block_min_max(selected_mask, cell_id):
    selected_idx = torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    if int(selected_idx.numel()) <= 0:
        return 0, 0
    counts = torch.bincount(cell_id[selected_idx.long()], minlength=num_cells)
    return int(counts.min().item()), int(counts.max().item())


def _tag_v5_rags_select(
    image_token,
    attn,
    object_score,
    global_score,
    norm_score,
    local_score,
    keep,
    variant="tag_v5_rags_g80_tag40_f8",
    sample_key=0,
    grid_h=None,
    grid_w=None,
    neighbor_idx=None,
    neighbor_mask=None,
    esp=1e-6,
):
    device = attn.device
    n = int(attn.numel())
    keep = max(0, min(int(keep), n))
    variant = str(variant or "tag_v5_rags_g80_tag40_f8").lower()
    cfg = _tag_v5_rags_variant_config(variant, keep)
    grid_h, grid_w = (int(grid_h), int(grid_w)) if grid_h is not None and grid_w is not None else _tag_infer_grid_hw(n)
    if neighbor_idx is None or neighbor_mask is None:
        neighbor_idx, neighbor_mask = _tag_v3_neighbor_table(grid_h, grid_w, device)
    neighbor_idx = neighbor_idx[:n].clamp(0, max(0, n - 1))
    neighbor_mask = neighbor_mask[:n]
    cell_id = _tag_v2_cell_ids(n, grid_h, grid_w, coarse_grid=4, device=device).long()
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)

    under = _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=esp)
    anchor_score = _minmax(0.50 * global_score.float() + 0.30 * object_score.float() + 0.20 * norm_score.float(), esp=esp)
    anchor = _tag_v5_select_one_per_block(anchor_score, selected_mask, cell_id, cfg["anchor"])
    _tag_v5_add_indices(selected_mask, anchor)

    under = _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=esp)
    layout_score = _minmax(0.45 * global_score.float() + 0.35 * norm_score.float() + 0.20 * under.float() - 0.20 * object_score.float(), esp=esp)
    layout = _tag_v5_select_layout(layout_score, selected_mask, cell_id, object_score, norm_score, cfg["layout"])
    _tag_v5_add_indices(selected_mask, layout)

    low, low_relax = _tag_v5_select_low_by_block(selected_mask, cell_id, object_score, global_score, norm_score, cfg["low"], sample_key)
    _tag_v5_add_indices(selected_mask, low)

    rel_score = _minmax(0.55 * object_score.float() + 0.25 * global_score.float() + 0.20 * norm_score.float(), esp=esp)
    bridge, pair_count, bridge_stage = _tag_v5_select_bridge(
        selected_mask,
        image_token,
        rel_score,
        object_score,
        global_score,
        norm_score,
        local_score,
        neighbor_idx,
        neighbor_mask,
        grid_h,
        grid_w,
        cfg["bridge"],
        sample_key,
        esp=esp,
    )
    _tag_v5_add_indices(selected_mask, bridge)

    under = _tag_v2_undercovered_bonus(selected_mask, cell_id, esp=esp)
    low_prior = 1.0 - _tag_rank_norm(object_score.float() + global_score.float())
    extra_score = _minmax(0.40 * global_score.float() + 0.25 * norm_score.float() + 0.20 * under.float() + 0.15 * low_prior.float(), esp=esp)
    extra = _tag_v5_select_with_cell_cap(extra_score, selected_mask, cell_id, cfg["extra"], cell_cap=2)
    _tag_v5_add_indices(selected_mask, extra)

    tag_score = _minmax(0.45 * local_score.float() + 0.25 * attn.float() + 0.15 * object_score.float() + 0.10 * local_score.float() + 0.05 * norm_score.float(), esp=esp)
    tag_ids = _tag_v5_masked_topk(tag_score, ~selected_mask, cfg["tag"])
    _tag_v5_add_indices(selected_mask, tag_ids)

    fill_score = _minmax(0.50 * global_score.float() + 0.25 * object_score.float() + 0.15 * norm_score.float() + 0.10 * low_prior.float(), esp=esp)
    fill_target = max(0, keep - int(selected_mask.sum().item()))
    cfg_fill = min(int(cfg["fill"]), fill_target)
    fill = _tag_v5_masked_topk(fill_score, ~selected_mask, cfg_fill)
    _tag_v5_add_indices(selected_mask, fill)

    final = torch.nonzero(selected_mask, as_tuple=False).view(-1).long()
    final = _tag_v3_finalize_indices(final, keep, fill_score)
    final_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if int(final.numel()) > 0:
        final_mask[final.long()] = True
    block_min, block_max = _tag_v5_block_min_max(final_mask, cell_id)
    diag = {
        "selector_mode": "tag_v5_rags",
        "tag_v5_variant": variant,
        "anchor_actual": int(anchor.numel()),
        "layout_actual": int(layout.numel()),
        "low_actual": int(low.numel()),
        "bridge_actual": int(bridge.numel()),
        "extra_actual": int(extra.numel()),
        "tag_actual": int(tag_ids.numel()),
        "fill_actual": int(fill.numel()),
        "global_actual": int(anchor.numel() + layout.numel() + low.numel() + bridge.numel() + extra.numel()),
        "global_unique_actual": int(torch.nonzero(selected_mask, as_tuple=False).numel() - int(tag_ids.numel()) - int(fill.numel())),
        "final_tokens": int(final.numel()),
        "block_min_final": int(block_min),
        "block_max_final": int(block_max),
        "bridge_pair_count": int(pair_count),
        "bridge_fallback_stage": int(bridge_stage),
        "low_relax_stage_mean": float(low_relax),
        "fallback_reason": "none",
    }
    return final.long(), diag


def _tag_v5_rags_log(diag):
    print(
        "[TAG-V5-RAGS] "
        "selector_mode=tag_v5_rags "
        f"variant={diag.get('tag_v5_variant', 'tag_v5_rags_g80_tag40_f8')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"global_actual={int(diag.get('global_actual', 0))} "
        f"anchor_actual={int(diag.get('anchor_actual', 0))} "
        f"layout_actual={int(diag.get('layout_actual', 0))} "
        f"low_actual={int(diag.get('low_actual', 0))} "
        f"bridge_actual={int(diag.get('bridge_actual', 0))} "
        f"extra_actual={int(diag.get('extra_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"fill_actual={int(diag.get('fill_actual', 0))} "
        f"block_min_final={int(diag.get('block_min_final', 0))} "
        f"block_max_final={int(diag.get('block_max_final', 0))} "
        f"bridge_pair_count={int(diag.get('bridge_pair_count', 0))} "
        f"bridge_fallback_stage={int(diag.get('bridge_fallback_stage', 0))} "
        f"low_relax_stage_mean={float(diag.get('low_relax_stage_mean', 0.0)):.3f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v5_rags_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v5_variant="tag_v5_rags_g80_tag40_f8",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v5_variant or "tag_v5_rags_g80_tag40_f8").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "tag_v5_rags",
            "tag_v5_variant": variant,
            "anchor_actual": 0,
            "layout_actual": 0,
            "low_actual": 0,
            "bridge_actual": 0,
            "extra_actual": 0,
            "tag_actual": 0,
            "fill_actual": 0,
            "global_actual": int(selected.numel()),
            "global_unique_actual": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "block_min_final": 0,
            "block_max_final": 0,
            "bridge_pair_count": 0,
            "bridge_fallback_stage": 0,
            "low_relax_stage_mean": 0.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v5_rags", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v5_rags_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            rows, cols = _sota_grid_shape(n)
            token = image_token.float()
            object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
                token, image_attention, rows, cols, esp=esp
            )
            sample_key = _tag_v4_sample_key(attn, norm)
            selected, diag = _tag_v5_rags_select(
                token,
                attn,
                object_score,
                global_score,
                norm,
                local,
                keep,
                variant=variant,
                sample_key=sample_key,
                grid_h=rows,
                grid_w=cols,
                neighbor_idx=neighbor_idx,
                neighbor_mask=neighbor_mask,
                esp=esp,
            )
            diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
            diag["fallback_reason"] = "none"
        _sota_log("tag_v5_rags", keep, selected, global_score, diag.get("global_actual", 0), started, "none")
        _tag_v5_rags_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "selector_mode": "tag_v5_rags",
            "tag_v5_variant": variant,
            "anchor_actual": 0,
            "layout_actual": 0,
            "low_actual": 0,
            "bridge_actual": 0,
            "extra_actual": 0,
            "tag_actual": 0,
            "fill_actual": 0,
            "global_actual": 0,
            "global_unique_actual": 0,
            "final_tokens": int(selected.numel()),
            "block_min_final": 0,
            "block_max_final": 0,
            "bridge_pair_count": 0,
            "bridge_fallback_stage": 0,
            "low_relax_stage_mean": 0.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v5_rags", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v5_rags_log(diag)
        return (selected, diag) if return_diagnostics else selected


_TAG_V5B_HOLOQUOTA_BASE_CONFIG = {
    "tag_v5b_holoquota_tag": {"object": 24, "hq": 52, "low": 12, "tag": 32, "fill": 8},
    "tag_v5b_obj24_hq52_low12_tag32_f8": {"object": 24, "hq": 52, "low": 12, "tag": 32, "fill": 8},
    "tag_v5b_obj24_hq60_low12_tag24_f8": {"object": 24, "hq": 60, "low": 12, "tag": 24, "fill": 8},
    "tag_v5b_obj20_hq60_low12_tag28_f8": {"object": 20, "hq": 60, "low": 12, "tag": 28, "fill": 8},
}


def _tag_v5b_holoquota_variant_config(variant, keep):
    variant = str(variant or "tag_v5b_obj24_hq52_low12_tag32_f8").lower()
    base = dict(
        _TAG_V5B_HOLOQUOTA_BASE_CONFIG.get(
            variant,
            _TAG_V5B_HOLOQUOTA_BASE_CONFIG["tag_v5b_obj24_hq52_low12_tag32_f8"],
        )
    )
    keep = max(0, int(keep))
    base_total = int(sum(base.values()))
    if keep == base_total:
        cfg = base
    elif keep <= 0:
        cfg = {key: 0 for key in base}
    else:
        raw = {key: float(value) * float(keep) / float(max(1, base_total)) for key, value in base.items()}
        cfg = {key: int(math.floor(value)) for key, value in raw.items()}
        diff = int(keep - sum(cfg.values()))
        order = sorted(raw, key=lambda key: (raw[key] - cfg[key], base[key]), reverse=True)
        while diff > 0:
            for key in order:
                if diff <= 0:
                    break
                cfg[key] += 1
                diff -= 1
        while diff < 0:
            for key in reversed(order):
                if diff >= 0:
                    break
                if cfg[key] > 0:
                    cfg[key] -= 1
                    diff += 1
    cfg["keep"] = keep
    cfg["crop_rows"] = 2
    cfg["crop_cols"] = 4
    return cfg


def _tag_v5b_crop_ids(n, rows, cols, crop_rows=2, crop_cols=4, device=None):
    device = device if device is not None else torch.device("cpu")
    n = int(n)
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    crop_rows = max(1, int(crop_rows))
    crop_cols = max(1, int(crop_cols))
    idx = torch.arange(n, device=device, dtype=torch.long)
    row = idx // cols
    col = idx % cols
    r_bin = torch.div(row * crop_rows, rows, rounding_mode="floor").clamp(0, crop_rows - 1)
    c_bin = torch.div(col * crop_cols, cols, rounding_mode="floor").clamp(0, crop_cols - 1)
    return (r_bin * crop_cols + c_bin).long()


def _tag_v5b_allocate_crop_quota(utility, target, q_min=4, q_max=None, tau=1.0, eps=1e-6):
    device = utility.device
    utility = utility.float().flatten()
    crop_count = int(utility.numel())
    target = max(0, int(target))
    if crop_count <= 0 or target <= 0:
        return torch.zeros(crop_count, device=device, dtype=torch.long)
    q_min = max(0, int(q_min))
    if target < crop_count * q_min:
        q_min = max(0, target // max(1, crop_count))
    if q_max is None:
        q_max = int(math.ceil(1.75 * float(target) / float(max(1, crop_count))))
    q_max = max(int(q_min), int(q_max))
    base = min(target, crop_count * q_min)
    quota = torch.full((crop_count,), int(q_min), device=device, dtype=torch.long)
    if base < crop_count * q_min:
        quota.zero_()
        base = 0
    remaining = target - int(base)
    if remaining > 0:
        weights = (utility.clamp_min(0.0) + float(eps)).pow(float(tau))
        weights = weights / weights.sum().clamp_min(float(eps))
        raw = weights * float(remaining)
        add = torch.floor(raw).long()
        quota = quota + add
        residual = raw - add.float()
        quota = torch.minimum(quota, torch.full_like(quota, int(q_max)))
        while int(quota.sum().item()) < target:
            eligible = torch.where(quota < int(q_max), residual + 0.001 * utility.float(), torch.full_like(utility.float(), float("-inf")))
            idx = int(torch.argmax(eligible).item())
            if not math.isfinite(float(eligible[idx].item())):
                break
            quota[idx] += 1
            residual[idx] = -1.0
        while int(quota.sum().item()) > target:
            eligible = torch.where(quota > int(q_min), utility.float(), torch.full_like(utility.float(), float("inf")))
            idx = int(torch.argmin(eligible).item())
            if not math.isfinite(float(eligible[idx].item())):
                break
            quota[idx] -= 1
    if int(quota.sum().item()) != target:
        diff = target - int(quota.sum().item())
        order = torch.argsort(utility.float(), descending=(diff > 0), stable=True)
        for idx_val in order.detach().cpu().tolist():
            if diff == 0:
                break
            idx = int(idx_val)
            if diff > 0 and int(quota[idx].item()) < int(q_max):
                quota[idx] += 1
                diff -= 1
            elif diff < 0 and int(quota[idx].item()) > int(q_min):
                quota[idx] -= 1
                diff += 1
    return quota.long()


def _tag_v5b_low_mask_for_stage(selected_mask, object_score, global_score, norm_score, stage):
    obj_r = _tag_rank_norm(object_score.float())
    glob_r = _tag_rank_norm(global_score.float())
    norm_r = _tag_rank_norm(norm_score.float())
    stage_defs = [
        (0.60, 0.60, 0.20),
        (0.70, 0.70, 0.15),
        (0.80, 0.80, 0.10),
        (1.01, 1.01, 0.10),
    ]
    obj_thr, glob_thr, norm_thr = stage_defs[min(max(0, int(stage)), len(stage_defs) - 1)]
    return (~selected_mask.bool()) & (obj_r <= float(obj_thr)) & (glob_r <= float(glob_thr)) & (norm_r >= float(norm_thr))


def _tag_v5b_select_low_per_crop(
    selected_mask,
    crop_id,
    object_score,
    global_score,
    norm_score,
    target,
    sample_key=0,
    policy_seed=20260625,
):
    device = object_score.device
    n = int(object_score.numel())
    target = max(0, min(int(target), n))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), 0.0, 0
    crop_count = int(crop_id.max().item()) + 1 if int(crop_id.numel()) > 0 else 1
    hash_score = _tag_v5_hash01(torch.arange(n, device=device, dtype=torch.long), sample_key, policy_seed=policy_seed)
    stage_masks = [_tag_v5b_low_mask_for_stage(selected_mask, object_score, global_score, norm_score, stage) for stage in range(4)]
    low_mass = torch.zeros(crop_count, device=device, dtype=torch.float32)
    for crop in range(crop_count):
        crop_mask = crop_id == int(crop)
        denom = max(1, int(crop_mask.sum().item()))
        low_mass[crop] = float((stage_masks[0] & crop_mask).sum().item()) / float(denom)
    quota = torch.zeros(crop_count, device=device, dtype=torch.long)
    if target >= crop_count:
        quota += 1
        remaining = target - crop_count
    else:
        remaining = target
    if remaining > 0:
        order = torch.argsort(low_mass, descending=True, stable=True)
        pos = 0
        while remaining > 0 and int(order.numel()) > 0:
            quota[order[pos % int(order.numel())]] += 1
            remaining -= 1
            pos += 1
    selected = []
    used = selected_mask.clone()
    stages_used = []
    pool_size = 0
    for crop in range(crop_count):
        need = int(quota[crop].item())
        if need <= 0:
            continue
        chosen_local = torch.empty(0, device=device, dtype=torch.long)
        used_stage = 3
        for stage, stage_mask in enumerate(stage_masks):
            local = torch.nonzero((crop_id == int(crop)) & stage_mask & (~used), as_tuple=False).view(-1)
            if int(local.numel()) > 0:
                used_stage = stage
                order = local[torch.argsort(hash_score[local].float(), descending=True, stable=True)]
                chosen_local = order[: min(need, int(order.numel()))].long()
                break
        if int(chosen_local.numel()) > 0:
            selected.extend(int(x) for x in chosen_local.detach().cpu().tolist())
            used[chosen_local.long()] = True
            stages_used.extend([float(used_stage)] * int(chosen_local.numel()))
        pool_size += int(torch.nonzero((crop_id == int(crop)) & stage_masks[min(used_stage, 3)], as_tuple=False).numel())
    if len(selected) < target:
        used = selected_mask.clone()
        if selected:
            used[torch.tensor(selected, device=device, dtype=torch.long)] = True
        fallback_mask = stage_masks[-1] & (~used)
        fallback = torch.nonzero(fallback_mask, as_tuple=False).view(-1)
        if int(fallback.numel()) <= 0:
            fallback = torch.nonzero(~used, as_tuple=False).view(-1)
        ordered = fallback[torch.argsort(hash_score[fallback].float(), descending=True, stable=True)]
        need = target - len(selected)
        extra = ordered[: min(need, int(ordered.numel()))].long()
        if int(extra.numel()) > 0:
            selected.extend(int(x) for x in extra.detach().cpu().tolist())
            stages_used.extend([3.0] * int(extra.numel()))
    if not selected:
        return torch.empty(0, device=device, dtype=torch.long), 0.0, int(pool_size)
    out = torch.tensor(selected[:target], device=device, dtype=torch.long)
    out = torch.unique(out, sorted=True)
    return out.long(), float(max(stages_used) if stages_used else 0.0), int(max(pool_size, int(out.numel())))


def _tag_v5b_select_hq_by_crop(hq_score, selected_mask, crop_id, quota):
    device = hq_score.device
    selected = []
    used = selected_mask.clone()
    crop_count = int(quota.numel())
    for crop in range(crop_count):
        need = int(quota[crop].item())
        if need <= 0:
            continue
        local = torch.nonzero((crop_id == int(crop)) & (~used), as_tuple=False).view(-1)
        if int(local.numel()) <= 0:
            continue
        order = local[torch.argsort(hq_score[local].float(), descending=True, stable=True)]
        chosen = order[: min(need, int(order.numel()))].long()
        selected.extend(int(x) for x in chosen.detach().cpu().tolist())
        used[chosen.long()] = True
    target = int(quota.sum().item())
    if len(selected) < target:
        used = selected_mask.clone()
        if selected:
            used[torch.tensor(selected, device=device, dtype=torch.long)] = True
        fill = _tag_v5_masked_topk(hq_score, ~used, target - len(selected))
        if int(fill.numel()) > 0:
            selected.extend(int(x) for x in fill.detach().cpu().tolist())
    if not selected:
        return torch.empty(0, device=device, dtype=torch.long)
    return torch.unique(torch.tensor(selected[:target], device=device, dtype=torch.long), sorted=True)


def _tag_v5b_crop_utility(hq_score, crop_id, low_stage0_mask, crop_count, top_m=8):
    device = hq_score.device
    utility = torch.zeros(crop_count, device=device, dtype=torch.float32)
    for crop in range(crop_count):
        ids = torch.nonzero(crop_id == int(crop), as_tuple=False).view(-1)
        if int(ids.numel()) <= 0:
            continue
        take = min(int(top_m), int(ids.numel()))
        top_mean = torch.topk(hq_score[ids].float(), k=take).values.mean()
        hetero = hq_score[ids].float().std(unbiased=False)
        low_mass = float((low_stage0_mask[ids].bool()).sum().item()) / float(max(1, int(ids.numel())))
        utility[crop] = top_mean + 0.25 * hetero + 0.10 * float(low_mass)
    return utility


def _tag_v5b_quota_entropy(quota, eps=1e-6):
    quota = quota.float()
    total = quota.sum()
    if int(quota.numel()) <= 1 or float(total.item()) <= eps:
        return 0.0
    p = quota / total.clamp_min(float(eps))
    ent = -(p * torch.log(p + float(eps))).sum()
    return float((ent / math.log(float(int(quota.numel())))).item())


def _tag_v5b_holoquota_select(
    image_token,
    attn,
    object_score,
    global_score,
    norm_score,
    local_score,
    keep,
    variant="tag_v5b_obj24_hq52_low12_tag32_f8",
    sample_key=0,
    grid_h=None,
    grid_w=None,
    neighbor_idx=None,
    neighbor_mask=None,
    esp=1e-6,
):
    device = attn.device
    n = int(attn.numel())
    keep = max(0, min(int(keep), n))
    variant = str(variant or "tag_v5b_obj24_hq52_low12_tag32_f8").lower()
    cfg = _tag_v5b_holoquota_variant_config(variant, keep)
    grid_h, grid_w = (int(grid_h), int(grid_w)) if grid_h is not None and grid_w is not None else _tag_infer_grid_hw(n)
    if neighbor_idx is None or neighbor_mask is None:
        neighbor_idx, neighbor_mask = _tag_v3_neighbor_table(grid_h, grid_w, device)
    neighbor_idx = neighbor_idx[:n].clamp(0, max(0, n - 1))
    neighbor_mask = neighbor_mask[:n]
    cell_id = _tag_v2_cell_ids(n, grid_h, grid_w, coarse_grid=4, device=device).long()
    crop_id = _tag_v5b_crop_ids(n, grid_h, grid_w, crop_rows=cfg["crop_rows"], crop_cols=cfg["crop_cols"], device=device)
    crop_count = int(crop_id.max().item()) + 1 if int(crop_id.numel()) > 0 else 1

    attn_r = _tag_rank_norm(attn.float())
    global_r = _tag_rank_norm(global_score.float())
    object_r = _tag_rank_norm(object_score.float())
    norm_r = _tag_rank_norm(norm_score.float())
    local_r = _tag_rank_norm(local_score.float())
    tag_score = _minmax(0.45 * local_score.float() + 0.25 * attn.float() + 0.15 * object_score.float() + 0.10 * norm_score.float() + 0.05 * global_score.float(), esp=esp)
    tag_r = _tag_rank_norm(tag_score.float())
    hq_score = _minmax(0.40 * global_r + 0.25 * tag_r + 0.20 * object_r + 0.10 * norm_r + 0.05 * local_r, esp=esp)
    fill_score = _minmax(0.50 * global_r + 0.25 * object_r + 0.15 * tag_r + 0.10 * norm_r, esp=esp)
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)

    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        cfg["object"],
        cell_cap=4,
        local_cap=2,
    )
    _tag_v5_add_indices(selected_mask, object_ids)

    low_stage0_mask = _tag_v5b_low_mask_for_stage(selected_mask, object_score, global_score, norm_score, 0)
    utility = _tag_v5b_crop_utility(hq_score, crop_id, low_stage0_mask, crop_count, top_m=8)
    q_max = max(1, int(math.ceil(1.75 * float(max(1, cfg["hq"])) / float(max(1, crop_count)))))
    quota = _tag_v5b_allocate_crop_quota(utility, cfg["hq"], q_min=4, q_max=q_max, tau=1.0, eps=esp)
    hq_ids = _tag_v5b_select_hq_by_crop(hq_score, selected_mask, crop_id, quota)
    _tag_v5_add_indices(selected_mask, hq_ids)

    low_ids, low_relax_stage, low_pool = _tag_v5b_select_low_per_crop(
        selected_mask,
        crop_id,
        object_score,
        global_score,
        norm_score,
        cfg["low"],
        sample_key=sample_key,
        policy_seed=20260625,
    )
    _tag_v5_add_indices(selected_mask, low_ids)

    tag_ids = _tag_v5_masked_topk(tag_score, ~selected_mask, cfg["tag"])
    _tag_v5_add_indices(selected_mask, tag_ids)

    fill_target = max(0, keep - int(selected_mask.sum().item()))
    fill_ids = _tag_v5_masked_topk(fill_score, ~selected_mask, min(int(cfg["fill"]), fill_target))
    _tag_v5_add_indices(selected_mask, fill_ids)

    final = torch.nonzero(selected_mask, as_tuple=False).view(-1).long()
    final = _tag_v3_finalize_indices(final, keep, fill_score)
    final_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if int(final.numel()) > 0:
        final_mask[final.long()] = True

    object_actual = int(sum(1 for idx in object_ids.detach().cpu().tolist() if bool(final_mask[int(idx)].item())))
    hq_actual = int(sum(1 for idx in hq_ids.detach().cpu().tolist() if bool(final_mask[int(idx)].item())))
    low_actual = int(sum(1 for idx in low_ids.detach().cpu().tolist() if bool(final_mask[int(idx)].item())))
    tag_actual = int(sum(1 for idx in tag_ids.detach().cpu().tolist() if bool(final_mask[int(idx)].item())))
    fill_actual = max(0, int(final.numel()) - object_actual - hq_actual - low_actual - tag_actual)
    if int(final.numel()) == keep and keep == int(sum(cfg[key] for key in ["object", "hq", "low", "tag", "fill"])):
        # Component selections are disjoint by construction; this keeps diagnostics stable after exact-K finalization.
        fill_actual = int(cfg["fill"])
    diag = {
        "selector_mode": "tag_v5b_holoquota_tag",
        "tag_v5b_variant": variant,
        "object_actual": int(object_actual),
        "hq_actual": int(hq_actual),
        "low_actual": int(low_actual),
        "tag_actual": int(tag_actual),
        "fill_actual": int(fill_actual),
        "final_tokens": int(final.numel()),
        "crop_count": int(crop_count),
        "crop_q_min": int(quota.min().item()) if int(quota.numel()) > 0 else 0,
        "crop_q_max": int(quota.max().item()) if int(quota.numel()) > 0 else 0,
        "crop_q_entropy": _tag_v5b_quota_entropy(quota, eps=esp),
        "crop_q_values": ",".join(str(int(x)) for x in quota.detach().cpu().tolist()),
        "low_relax_stage_max": float(low_relax_stage),
        "candidate_low_pool_size": int(low_pool),
        "fallback_reason": "none",
    }
    return final.long(), diag


def _tag_v5b_holoquota_log(diag):
    print(
        "[TAG-V5B-HOLOQUOTA] "
        "selector_mode=tag_v5b_holoquota_tag "
        f"variant={diag.get('tag_v5b_variant', 'tag_v5b_obj24_hq52_low12_tag32_f8')} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"object_actual={int(diag.get('object_actual', 0))} "
        f"hq_actual={int(diag.get('hq_actual', 0))} "
        f"low_actual={int(diag.get('low_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"fill_actual={int(diag.get('fill_actual', 0))} "
        f"crop_count={int(diag.get('crop_count', 0))} "
        f"crop_q_min={int(diag.get('crop_q_min', 0))} "
        f"crop_q_max={int(diag.get('crop_q_max', 0))} "
        f"crop_q_entropy={float(diag.get('crop_q_entropy', 0.0)):.4f} "
        f"crop_q_values={diag.get('crop_q_values', '')} "
        f"low_relax_stage_max={float(diag.get('low_relax_stage_max', 0.0)):.3f} "
        f"candidate_low_pool_size={int(diag.get('candidate_low_pool_size', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')}",
        flush=True,
    )


def _tag_v5b_holoquota_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_v5b_variant="tag_v5b_obj24_hq52_low12_tag32_f8",
    return_diagnostics=False,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(tag_v5b_variant or "tag_v5b_obj24_hq52_low12_tag32_f8").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "tag_v5b_holoquota_tag",
            "tag_v5b_variant": variant,
            "object_actual": 0,
            "hq_actual": int(selected.numel()),
            "low_actual": 0,
            "tag_actual": 0,
            "fill_actual": 0,
            "final_tokens": int(selected.numel()),
            "crop_count": 0,
            "crop_q_min": 0,
            "crop_q_max": 0,
            "crop_q_entropy": 0.0,
            "crop_q_values": "",
            "low_relax_stage_max": 0.0,
            "candidate_low_pool_size": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": "no_prune_needed",
        }
        _sota_log("tag_v5b_holoquota_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _tag_v5b_holoquota_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            rows, cols = _sota_grid_shape(n)
            token = image_token.float()
            object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
                token, image_attention, rows, cols, esp=esp
            )
            sample_key = _tag_v4_sample_key(attn, norm)
            selected, diag = _tag_v5b_holoquota_select(
                token,
                attn,
                object_score,
                global_score,
                norm,
                local,
                keep,
                variant=variant,
                sample_key=sample_key,
                grid_h=rows,
                grid_w=cols,
                neighbor_idx=neighbor_idx,
                neighbor_mask=neighbor_mask,
                esp=esp,
            )
            diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
            diag["fallback_reason"] = "none"
        _sota_log("tag_v5b_holoquota_tag", keep, selected, global_score, diag.get("hq_actual", 0), started, "none")
        _tag_v5b_holoquota_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "selector_mode": "tag_v5b_holoquota_tag",
            "tag_v5b_variant": variant,
            "object_actual": 0,
            "hq_actual": 0,
            "low_actual": 0,
            "tag_actual": 0,
            "fill_actual": 0,
            "final_tokens": int(selected.numel()),
            "crop_count": 0,
            "crop_q_min": 0,
            "crop_q_max": 0,
            "crop_q_entropy": 0.0,
            "crop_q_values": "",
            "low_relax_stage_max": 0.0,
            "candidate_low_pool_size": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "fallback_reason": exc.__class__.__name__,
        }
        _sota_log("tag_v5b_holoquota_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _tag_v5b_holoquota_log(diag)
        return (selected, diag) if return_diagnostics else selected


_HOLOCORE_TAG_BASE_CONFIG = {
    "holocore_tag_supplement": {"core": 96, "tag": 32, "source": "tag_v3_obj24_g96_fill8"},
    "holocore64_tag64_tagv3_obj24_g96_fill8": {"core": 64, "tag": 64, "source": "tag_v3_obj24_g96_fill8"},
    "holocore80_tag48_tagv3_obj24_g96_fill8": {"core": 80, "tag": 48, "source": "tag_v3_obj24_g96_fill8"},
    "holocore96_tag32_tagv3_obj24_g96_fill8": {"core": 96, "tag": 32, "source": "tag_v3_obj24_g96_fill8"},
    "holocore112_tag16_tagv3_obj24_g96_fill8": {"core": 112, "tag": 16, "source": "tag_v3_obj24_g96_fill8"},
}


def _holocore_tag_variant_config(variant, keep):
    variant = str(variant or "holocore96_tag32_tagv3_obj24_g96_fill8").lower()
    base = dict(
        _HOLOCORE_TAG_BASE_CONFIG.get(
            variant,
            _HOLOCORE_TAG_BASE_CONFIG["holocore96_tag32_tagv3_obj24_g96_fill8"],
        )
    )
    keep = max(1, int(keep))
    if keep != 128:
        core = int(round(float(base["core"]) * float(keep) / 128.0))
        core = max(0, min(keep, core))
        base["core"] = core
        base["tag"] = keep - core
    else:
        base["core"] = max(0, min(keep, int(base["core"])))
        base["tag"] = max(0, min(keep - int(base["core"]), int(base["tag"])))
        if int(base["core"]) + int(base["tag"]) != keep:
            base["tag"] = keep - int(base["core"])
    return base


def _holocore_tag_cell_stats(indices, cell_id):
    if indices is None or len(indices) == 0:
        return 0, 0.0, 0
    idx = torch.as_tensor(indices, device=cell_id.device, dtype=torch.long).view(-1)
    idx = idx[(idx >= 0) & (idx < int(cell_id.numel()))]
    if idx.numel() == 0:
        return 0, 0.0, 0
    cells = cell_id[idx.long()]
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    counts = torch.bincount(cells.long(), minlength=max(1, num_cells)).float()
    return int(counts.min().item()), float(counts.mean().item()), int(counts.max().item())


def _holocore_tagv3_ranked_candidates(
    image_token,
    image_attention,
    keep,
    grid_h,
    grid_w,
    esp=1e-6,
):
    device = image_token.device
    n = int(image_token.shape[0])
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention, grid_h, grid_w, esp=esp
    )
    cell_id = _tag_v2_cell_ids(n, grid_h, grid_w, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    )
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    ranked = []
    seen = set()
    for idx in object_ids.tolist():
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            ranked.append(idx)
    for idx in torch.argsort(tag_score.float(), descending=True).tolist():
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            ranked.append(idx)
    for idx in torch.argsort(global_score.float(), descending=True).tolist():
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            ranked.append(idx)
    return ranked, {
        "object_score": object_score,
        "global_score": global_score,
        "tag_score": tag_score,
        "cell_id": cell_id,
        "tag128_set": set(ranked[: min(128, len(ranked))]),
    }


def _holocore_tag_select(
    image_token,
    image_attention,
    num_patches,
    keep,
    variant="holocore96_tag32_tagv3_obj24_g96_fill8",
    esp=1e-6,
):
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    variant = str(variant or "holocore96_tag32_tagv3_obj24_g96_fill8").lower()
    cfg = _holocore_tag_variant_config(variant, keep)
    k_core = max(0, min(int(cfg["core"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_core))
    fallback_reason = "none"
    fallback_count = 0

    core_raw = _holov_select_indices(image_token, image_attention, num_patches, k_core, esp=esp)
    core = torch.unique(core_raw.to(device=device, dtype=torch.long).view(-1), sorted=True)
    if int(core.numel()) != k_core:
        fallback_reason = "core_repair"
        core = _tag_v3_finalize_indices(core, k_core, image_attention.float())

    rows, cols = _sota_grid_shape(n)
    ranked, meta = _holocore_tagv3_ranked_candidates(image_token, image_attention, keep, rows, cols, esp=esp)
    core_set = {int(idx) for idx in core.tolist()}
    used = set(core_set)
    tag_ids = []
    tag_candidates_after_exclude = 0
    for idx in ranked:
        idx = int(idx)
        if idx in core_set:
            continue
        tag_candidates_after_exclude += 1
        if idx in used:
            continue
        tag_ids.append(idx)
        used.add(idx)
        if len(tag_ids) >= k_tag:
            break

    if len(tag_ids) < k_tag:
        if fallback_reason == "none":
            fallback_reason = "tag_candidates_insufficient"
        for idx in torch.argsort(meta["tag_score"].float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            fallback_count += 1
            if len(tag_ids) >= k_tag:
                break
    if len(tag_ids) < k_tag:
        if fallback_reason == "none":
            fallback_reason = "deterministic_index_fill"
        for idx in range(n):
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            fallback_count += 1
            if len(tag_ids) >= k_tag:
                break

    final_values = sorted(core_set | {int(idx) for idx in tag_ids})
    if len(final_values) > keep:
        tag_keep = max(0, keep - len(core_set))
        tag_ids = tag_ids[:tag_keep]
        final_values = sorted(core_set | {int(idx) for idx in tag_ids})
    if len(final_values) < keep:
        if fallback_reason == "none":
            fallback_reason = "final_fill"
        for idx in torch.argsort(meta["global_score"].float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            fallback_count += 1
            final_values = sorted(core_set | {int(x) for x in tag_ids})
            if len(final_values) >= keep:
                break
    final = torch.tensor(final_values[:keep], device=device, dtype=torch.long)
    final_set = {int(idx) for idx in final.tolist()}
    tag_set = {int(idx) for idx in tag_ids}
    duplicate_count = int(k_core + len(tag_ids) - len(core_set | tag_set))
    core_drop_count = len(core_set - final_set)
    core_min, core_mean, core_max = _holocore_tag_cell_stats(core.tolist(), meta["cell_id"])
    tag_min, tag_mean, tag_max = _holocore_tag_cell_stats(tag_ids, meta["cell_id"])
    final_min, final_mean, final_max = _holocore_tag_cell_stats(final.tolist(), meta["cell_id"])
    holov128 = set(
        int(x)
        for x in _holov_select_indices(image_token, image_attention, num_patches, min(128, n), esp=esp)
        .detach()
        .cpu()
        .tolist()
    )
    diag = {
        "selector_mode": "holocore_tag_supplement",
        "method_name": variant,
        "K_total": int(keep),
        "K_core": int(k_core),
        "K_tag": int(k_tag),
        "core_actual": int(len(core_set & final_set)),
        "tag_actual": int(len(tag_set & final_set)),
        "final_tokens": int(final.numel()),
        "duplicate_count": int(max(0, duplicate_count)),
        "core_protected": bool(core_set.issubset(final_set)),
        "core_drop_count": int(core_drop_count),
        "fallback_reason": fallback_reason,
        "fallback_count": int(fallback_count),
        "tag_supp_source": str(cfg.get("source", "tag_v3_obj24_g96_fill8")),
        "tag_candidates_total": int(len(ranked)),
        "tag_candidates_after_exclude": int(tag_candidates_after_exclude),
        "tag_candidates_used": int(len(tag_ids)),
        "core_cell_min": core_min,
        "core_cell_mean": core_mean,
        "core_cell_max": core_max,
        "tag_supp_cell_min": tag_min,
        "tag_supp_cell_mean": tag_mean,
        "tag_supp_cell_max": tag_max,
        "final_cell_min": final_min,
        "final_cell_mean": final_mean,
        "final_cell_max": final_max,
        "overlap_core_with_holov128": float(len(core_set & holov128) / max(1, len(core_set))),
        "overlap_supp_with_tag128": float(len(tag_set & meta["tag128_set"]) / max(1, len(tag_set))),
        "core_indices": sorted(core_set),
        "tag_indices": [int(idx) for idx in tag_ids[:k_tag]],
    }
    return final.long(), diag


def _holocore_tag_log(diag):
    print(
        "[HOLOCORE-TAG] "
        "selector_mode=holocore_tag_supplement "
        f"method_name={diag.get('method_name', 'holocore96_tag32_tagv3_obj24_g96_fill8')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_core={int(diag.get('K_core', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"core_actual={int(diag.get('core_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"duplicate_count={int(diag.get('duplicate_count', 0))} "
        f"core_protected={str(bool(diag.get('core_protected', False))).lower()} "
        f"core_drop_count={int(diag.get('core_drop_count', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"tag_supp_source={diag.get('tag_supp_source', 'tag_v3_obj24_g96_fill8')} "
        f"tag_candidates_after_exclude={int(diag.get('tag_candidates_after_exclude', 0))} "
        f"core_cell_min={int(diag.get('core_cell_min', 0))} "
        f"core_cell_max={int(diag.get('core_cell_max', 0))} "
        f"tag_supp_cell_min={int(diag.get('tag_supp_cell_min', 0))} "
        f"tag_supp_cell_max={int(diag.get('tag_supp_cell_max', 0))} "
        f"final_cell_min={int(diag.get('final_cell_min', 0))} "
        f"final_cell_max={int(diag.get('final_cell_max', 0))} "
        f"overlap_core_with_holov128={float(diag.get('overlap_core_with_holov128', 0.0)):.4f} "
        f"overlap_supp_with_tag128={float(diag.get('overlap_supp_with_tag128', 0.0)):.4f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def _holocore_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    holocore_variant="holocore96_tag32_tagv3_obj24_g96_fill8",
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(holocore_variant or "holocore96_tag32_tagv3_obj24_g96_fill8").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "holocore_tag_supplement",
            "method_name": variant,
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "core_protected": True,
            "core_drop_count": 0,
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "tag_supp_source": "tag_v3_obj24_g96_fill8",
            "tag_candidates_total": 0,
            "tag_candidates_after_exclude": 0,
            "tag_candidates_used": 0,
            "core_cell_min": 0,
            "core_cell_mean": 0.0,
            "core_cell_max": 0,
            "tag_supp_cell_min": 0,
            "tag_supp_cell_mean": 0.0,
            "tag_supp_cell_max": 0,
            "final_cell_min": 0,
            "final_cell_mean": 0.0,
            "final_cell_max": 0,
            "overlap_core_with_holov128": 1.0,
            "overlap_supp_with_tag128": 0.0,
            "core_indices": selected.tolist(),
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("holocore_tag_supplement", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        _holocore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            selected, diag = _holocore_tag_select(
                image_token.float(),
                image_attention.float(),
                num_patches,
                keep,
                variant=variant,
                esp=esp,
            )
            diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
        _sota_log("holocore_tag_supplement", keep, selected, image_attention.float(), diag.get("core_actual", 0), started, diag.get("fallback_reason", "none"))
        _holocore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        diag = {
            "selector_mode": "holocore_tag_supplement",
            "method_name": variant,
            "K_total": int(keep),
            "K_core": 0,
            "K_tag": 0,
            "core_actual": 0,
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "core_protected": False,
            "core_drop_count": 0,
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": int(selected.numel()),
            "tag_supp_source": "tag_v3_obj24_g96_fill8",
            "tag_candidates_total": 0,
            "tag_candidates_after_exclude": 0,
            "tag_candidates_used": 0,
            "core_cell_min": 0,
            "core_cell_mean": 0.0,
            "core_cell_max": 0,
            "tag_supp_cell_min": 0,
            "tag_supp_cell_mean": 0.0,
            "tag_supp_cell_max": 0,
            "final_cell_min": 0,
            "final_cell_mean": 0.0,
            "final_cell_max": 0,
            "overlap_core_with_holov128": 0.0,
            "overlap_supp_with_tag128": 0.0,
            "core_indices": [],
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("holocore_tag_supplement", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _holocore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected


_GLOBALCORE_TAG_BASE_CONFIG = {
    "globalcore_tag_supplement": {"mode": "dartlite", "global": 112, "tag": 16, "source": "tag_v3_obj24_g96_fill8"},
    "globalcore_dartlite112_tag16": {"mode": "dartlite", "global": 112, "tag": 16, "source": "tag_v3_obj24_g96_fill8"},
    "globalcore_vzipmedoid112_tag16": {"mode": "vzipmedoid", "global": 112, "tag": 16, "source": "tag_v3_obj24_g96_fill8"},
    "globalcore_lifestable112_tag16": {"mode": "lifestable", "global": 112, "tag": 16, "source": "tag_v3_obj24_g96_fill8"},
}


def _globalcore_tag_variant_config(variant, keep):
    variant = str(variant or "globalcore_dartlite112_tag16").lower()
    base = dict(
        _GLOBALCORE_TAG_BASE_CONFIG.get(
            variant,
            _GLOBALCORE_TAG_BASE_CONFIG["globalcore_dartlite112_tag16"],
        )
    )
    keep = max(0, int(keep))
    if keep != 128:
        global_k = int(round(float(base["global"]) * float(keep) / 128.0))
        global_k = max(0, min(keep, global_k))
        base["global"] = global_k
        base["tag"] = keep - global_k
    else:
        base["global"] = max(0, min(keep, int(base["global"])))
        base["tag"] = max(0, min(keep - int(base["global"]), int(base["tag"])))
        if int(base["global"]) + int(base["tag"]) != keep:
            base["tag"] = keep - int(base["global"])
    return base


def _globalcore_score_pack(image_token, image_attention, rows, cols, esp=1e-6):
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention, rows, cols, esp=esp
    )
    cell_id = _tag_v2_cell_ids(int(image_token.shape[0]), rows, cols, coarse_grid=4, device=image_token.device)
    base_score = _minmax(0.55 * global_score.float() + 0.25 * object_score.float() + 0.20 * local.float(), esp=esp)
    return {
        "object_score": object_score,
        "global_score": global_score,
        "attn": attn,
        "norm": norm,
        "local": local,
        "neighbor_idx": neighbor_idx,
        "neighbor_mask": neighbor_mask,
        "cell_id": cell_id,
        "base_score": base_score,
    }


def _globalcore_candidate_pool(base_score, cell_id, per_cell=12, global_extra=32, cap=224):
    device = base_score.device
    n = int(base_score.numel())
    if n <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    values = []
    seen = set()
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) <= 0:
            continue
        local = ids[torch.argsort(base_score[ids].float(), descending=True)[: min(int(per_cell), int(ids.numel()))]]
        for idx in local.detach().cpu().tolist():
            idx = int(idx)
            if idx not in seen:
                seen.add(idx)
                values.append(idx)
    for idx in torch.argsort(base_score.float(), descending=True)[: min(int(global_extra), n)].detach().cpu().tolist():
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            values.append(idx)
    if len(values) > int(cap):
        ids = torch.tensor(values, device=device, dtype=torch.long)
        ids = ids[torch.argsort(base_score[ids].float(), descending=True)[: int(cap)]]
        values = [int(x) for x in ids.detach().cpu().tolist()]
    return torch.tensor(values, device=device, dtype=torch.long)


def _globalcore_cell_capped_order(order, score, cell_id, target, max_per_cell, selected_mask=None):
    device = score.device
    target = max(0, int(target))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if selected_mask is None:
        selected_mask = torch.zeros(int(score.numel()), device=device, dtype=torch.bool)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    if bool(selected_mask.any().item()):
        selected_cells = cell_id[torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1)]
        cell_counts += torch.bincount(selected_cells.long(), minlength=num_cells).long()
    chosen = []
    for cap in [int(max_per_cell), int(max_per_cell) + 2, 999999]:
        chosen = []
        counts = cell_counts.clone()
        used = selected_mask.clone()
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            if idx < 0 or idx >= int(score.numel()) or bool(used[idx].item()):
                continue
            cell = int(cell_id[idx].item())
            if int(counts[cell].item()) >= int(cap):
                continue
            chosen.append(idx)
            used[idx] = True
            counts[cell] += 1
            if len(chosen) >= target:
                return torch.tensor(chosen, device=device, dtype=torch.long)
    return torch.tensor(chosen[:target], device=device, dtype=torch.long)


def _globalcore_direct_neighbor_block(neighbor_idx, neighbor_mask, idx):
    blocked = torch.zeros(int(neighbor_idx.shape[0]), device=neighbor_idx.device, dtype=torch.bool)
    if idx is None:
        return blocked
    idx = int(idx)
    if idx < 0 or idx >= int(neighbor_idx.shape[0]):
        return blocked
    local = neighbor_idx[idx][neighbor_mask[idx].bool()].long()
    if int(local.numel()) > 0:
        blocked[local] = True
    blocked[idx] = True
    return blocked


def _globalcore_init_pool_similarity(image_token, candidate_pool, selected, esp=1e-6):
    device = image_token.device
    if candidate_pool is None or int(candidate_pool.numel()) <= 0:
        return torch.zeros(0, device=device)
    if selected is None or int(selected.numel()) <= 0:
        return torch.zeros(int(candidate_pool.numel()), device=device)
    z_pool = image_token[candidate_pool.long()].float()
    z_pool = z_pool / z_pool.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    out = torch.full((int(candidate_pool.numel()),), -1.0, device=device, dtype=torch.float32)
    for idx in selected.to(device=device, dtype=torch.long).view(-1).detach().cpu().tolist():
        idx = int(idx)
        if idx < 0 or idx >= int(image_token.shape[0]):
            continue
        z = image_token[idx].float()
        z = z / z.norm().clamp_min(float(esp))
        sim = (z_pool * z.view(1, -1)).sum(dim=-1)
        out = torch.maximum(out, sim.float())
    return out.clamp_min(0.0)


def _globalcore_candidate_greedy_fill(
    image_token,
    candidate_pool,
    selected_mask,
    base_score,
    local_score,
    cell_id,
    target_total,
    cell_cap,
    esp=1e-6,
):
    device = image_token.device
    target_total = max(0, int(target_total))
    selected = torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1).long()
    if int(selected.numel()) >= target_total:
        return selected[:target_total].long(), 0.0
    if candidate_pool is None or int(candidate_pool.numel()) <= 0:
        candidate_pool = torch.arange(int(base_score.numel()), device=device, dtype=torch.long)
    pool = candidate_pool.to(device=device, dtype=torch.long).view(-1)
    max_sim = _globalcore_init_pool_similarity(image_token, pool, selected, esp=esp)
    used = selected_mask.clone()
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    if bool(used.any().item()):
        used_cells = cell_id[torch.nonzero(used.bool(), as_tuple=False).view(-1)]
        counts += torch.bincount(used_cells.long(), minlength=num_cells).long()
    selected_list = [int(x) for x in selected.detach().cpu().tolist()]
    z_pool = image_token[pool.long()].float()
    z_pool = z_pool / z_pool.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    for cap in [int(cell_cap), int(cell_cap) + 2, 999999]:
        while len(selected_list) < target_total:
            diversity = (1.0 - max_sim).clamp_min(0.0)
            score = 0.62 * base_score[pool].float() + 0.23 * local_score[pool].float() + 0.15 * diversity.float()
            invalid = used[pool].bool()
            if cap < 999999:
                cell_full = counts[cell_id[pool].long()] >= int(cap)
                invalid = invalid | cell_full
            score = torch.where(invalid, torch.full_like(score, float("-inf")), score)
            if int(torch.isfinite(score).sum().item()) <= 0:
                break
            local_pos = int(torch.argmax(score).item())
            idx = int(pool[local_pos].item())
            selected_list.append(idx)
            used[idx] = True
            counts[int(cell_id[idx].item())] += 1
            z = image_token[idx].float()
            z = z / z.norm().clamp_min(float(esp))
            max_sim = torch.maximum(max_sim, (z_pool * z.view(1, -1)).sum(dim=-1).float().clamp_min(0.0))
        if len(selected_list) >= target_total:
            break
    if len(selected_list) < target_total:
        fill_order = torch.argsort(base_score.float(), descending=True)
        for idx_val in fill_order.detach().cpu().tolist():
            idx = int(idx_val)
            if bool(used[idx].item()):
                continue
            selected_list.append(idx)
            used[idx] = True
            if len(selected_list) >= target_total:
                break
    chosen = torch.tensor(selected_list[:target_total], device=device, dtype=torch.long)
    mean_sim = float(max_sim[torch.isfinite(max_sim)].mean().item()) if int(max_sim.numel()) > 0 else 0.0
    return torch.unique(chosen, sorted=True), mean_sim


def _globalcore_dartlite_select(image_token, scores, k_global, rows, cols, esp=1e-6):
    device = image_token.device
    n = int(image_token.shape[0])
    k_global = max(0, min(int(k_global), n))
    if k_global <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {"mode": "dartlite", "candidate_pool_size": 0, "pivot_actual": 0}
    base_score = scores["base_score"].float()
    local = scores["local"].float()
    global_score = scores["global_score"].float()
    cell_id = scores["cell_id"]
    neighbor_idx = scores["neighbor_idx"]
    neighbor_mask = scores["neighbor_mask"]
    pool = _globalcore_candidate_pool(base_score, cell_id, per_cell=12, global_extra=32, cap=224)
    pivot_target = min(32, k_global)
    pivot_score = _minmax(0.56 * base_score + 0.24 * local + 0.20 * global_score, esp=esp)
    order = pool[torch.argsort(pivot_score[pool].float(), descending=True)]
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    blocked = torch.zeros(n, device=device, dtype=torch.bool)
    pivots = []
    counts = torch.zeros(int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1, device=device, dtype=torch.long)
    for use_block in [True, False]:
        for idx_val in order.detach().cpu().tolist():
            idx = int(idx_val)
            if bool(selected_mask[idx].item()):
                continue
            if use_block and bool(blocked[idx].item()) and len(pivots) < 24:
                continue
            cell = int(cell_id[idx].item())
            if int(counts[cell].item()) >= 3:
                continue
            selected_mask[idx] = True
            counts[cell] += 1
            pivots.append(idx)
            blocked |= _globalcore_direct_neighbor_block(neighbor_idx, neighbor_mask, idx)
            if len(pivots) >= pivot_target:
                break
        if len(pivots) >= pivot_target:
            break
    chosen, mean_max_sim = _globalcore_candidate_greedy_fill(
        image_token,
        pool,
        selected_mask,
        base_score,
        local,
        cell_id,
        k_global,
        cell_cap=10,
        esp=esp,
    )
    diag = {
        "mode": "dartlite",
        "candidate_pool_size": int(pool.numel()),
        "pivot_actual": int(len(pivots)),
        "anchor_actual": 0,
        "context_actual": 0,
        "mean_max_sim_to_selected": float(mean_max_sim),
    }
    return chosen.long(), diag


def _globalcore_vzipmedoid_select(image_token, scores, k_global, rows, cols, esp=1e-6):
    device = image_token.device
    n = int(image_token.shape[0])
    k_global = max(0, min(int(k_global), n))
    if k_global <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {"mode": "vzipmedoid", "candidate_pool_size": 0, "anchor_actual": 0, "context_actual": 0}
    base_score = scores["base_score"].float()
    local = scores["local"].float()
    global_score = scores["global_score"].float()
    cell_id = scores["cell_id"]
    pool = _globalcore_candidate_pool(base_score, cell_id, per_cell=12, global_extra=32, cap=224)
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    anchor_target = min(k_global, max(1, int(round(float(k_global) * 48.0 / 112.0))))
    anchor_score = _minmax(0.70 * base_score + 0.20 * global_score + 0.10 * local, esp=esp)
    anchor_order = pool[torch.argsort(anchor_score[pool].float(), descending=True)]
    anchors = _globalcore_cell_capped_order(anchor_order, anchor_score, cell_id, anchor_target, max_per_cell=4, selected_mask=selected_mask)
    if int(anchors.numel()) > 0:
        selected_mask[anchors.long()] = True
    context_target = max(0, k_global - int(anchors.numel()))
    selected_list = [int(x) for x in anchors.detach().cpu().tolist()]
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    z_pool = image_token[pool.long()].float()
    z_pool = z_pool / z_pool.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    max_sim = _globalcore_init_pool_similarity(image_token, pool, anchors, esp=esp)
    counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    if bool(selected_mask.any().item()):
        used_cells = cell_id[torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1)]
        counts += torch.bincount(used_cells.long(), minlength=num_cells).long()
    context_per_cell = max(1, int(math.ceil(float(context_target) / max(1.0, float(num_cells)))))
    context_actual = 0
    for cap in [context_per_cell, context_per_cell + 1, 999999]:
        while context_actual < context_target:
            diversity = (1.0 - max_sim).clamp_min(0.0)
            context_score = 0.50 * base_score[pool].float() + 0.25 * local[pool].float() + 0.25 * diversity.float()
            invalid = selected_mask[pool].bool()
            if cap < 999999:
                invalid = invalid | (counts[cell_id[pool].long()] >= int(cap + 4))
            context_score = torch.where(invalid, torch.full_like(context_score, float("-inf")), context_score)
            if int(torch.isfinite(context_score).sum().item()) <= 0:
                break
            pos = int(torch.argmax(context_score).item())
            idx = int(pool[pos].item())
            selected_mask[idx] = True
            counts[int(cell_id[idx].item())] += 1
            selected_list.append(idx)
            context_actual += 1
            z = image_token[idx].float()
            z = z / z.norm().clamp_min(float(esp))
            max_sim = torch.maximum(max_sim, (z_pool * z.view(1, -1)).sum(dim=-1).float().clamp_min(0.0))
        if context_actual >= context_target:
            break
    if len(selected_list) < k_global:
        fill_order = torch.argsort(base_score.float(), descending=True)
        for idx_val in fill_order.detach().cpu().tolist():
            idx = int(idx_val)
            if bool(selected_mask[idx].item()):
                continue
            selected_mask[idx] = True
            selected_list.append(idx)
            if len(selected_list) >= k_global:
                break
    chosen = torch.tensor(selected_list[:k_global], device=device, dtype=torch.long)
    diag = {
        "mode": "vzipmedoid",
        "candidate_pool_size": int(pool.numel()),
        "pivot_actual": 0,
        "anchor_actual": int(anchors.numel()),
        "context_actual": int(max(0, min(context_actual, context_target))),
        "mean_max_sim_to_selected": float(max_sim[torch.isfinite(max_sim)].mean().item()) if int(max_sim.numel()) > 0 else 0.0,
    }
    return torch.unique(chosen, sorted=True), diag


def _globalcore_lifestable_feature_pair(lifecycle_features, expected_n, device=None):
    if lifecycle_features is None or not torch.is_tensor(lifecycle_features):
        return None, None, {
            "hidden_state_source": "unavailable",
            "fallback_reason": "hidden_state_unavailable",
            "early_layer_idx": -1,
            "late_layer_idx": -1,
            "early_shape": [],
            "late_shape": [],
        }
    feat = lifecycle_features
    if device is not None:
        feat = feat.to(device=device)
    if feat.ndim != 3 or int(feat.shape[0]) < 2:
        return None, None, {
            "hidden_state_source": "shape_mismatch",
            "fallback_reason": "hidden_state_shape_mismatch",
            "early_layer_idx": -1,
            "late_layer_idx": -1,
            "early_shape": list(feat.shape) if hasattr(feat, "shape") else [],
            "late_shape": list(feat.shape) if hasattr(feat, "shape") else [],
        }
    early = feat[0]
    late = feat[-1]
    if (
        early.ndim != 2
        or late.ndim != 2
        or int(early.shape[0]) != int(expected_n)
        or int(late.shape[0]) != int(expected_n)
        or int(early.shape[1]) != int(late.shape[1])
    ):
        return None, None, {
            "hidden_state_source": "shape_mismatch",
            "fallback_reason": "hidden_state_shape_mismatch",
            "early_layer_idx": 0,
            "late_layer_idx": int(feat.shape[0]) - 1,
            "early_shape": list(early.shape) if hasattr(early, "shape") else [],
            "late_shape": list(late.shape) if hasattr(late, "shape") else [],
        }
    return early.float(), late.float(), {
        "hidden_state_source": "marc_multi_features",
        "fallback_reason": "none",
        "early_layer_idx": 0,
        "late_layer_idx": int(feat.shape[0]) - 1,
        "early_shape": [int(x) for x in early.shape],
        "late_shape": [int(x) for x in late.shape],
    }


def _globalcore_lifestable_feature_scores(h_early, h_late, tag_score, rows, cols, esp=1e-6):
    e = h_early.float()
    l = h_late.float()
    e = e / e.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    l = l / l.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    delta_vec = l - e
    delta = delta_vec.norm(dim=-1)
    p_delta = _tag_rank_norm(delta)
    midband = (1.0 - (p_delta - 0.55).abs() / 0.35).clamp_min(0.0)
    d_dir = delta_vec / delta_vec.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    dir_sim, neighbor_idx, neighbor_mask = _ds_bce_8neighbor_similarity(d_dir, rows, cols, esp=esp)
    valid = neighbor_mask.float()
    dir_consistency = (dir_sim.float().clamp_min(0.0) * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    late_sim, _, _ = _ds_bce_8neighbor_similarity(l, rows, cols, esp=esp)
    late_contrast = ((1.0 - late_sim.float()).clamp_min(0.0) * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    self_consistency = (e * l).sum(dim=-1).clamp(-1.0, 1.0)
    tag_penalty = _tag_rank_norm(tag_score.float())
    midband_n = _tag_rank_norm(midband)
    dir_n = _tag_rank_norm(dir_consistency)
    contrast_n = _tag_rank_norm(late_contrast)
    self_n = _tag_rank_norm(self_consistency)
    support = _minmax(0.35 * midband_n + 0.25 * dir_n + 0.20 * contrast_n + 0.10 * self_n - 0.10 * tag_penalty, esp=esp)
    return {
        "late_features": l,
        "support": support,
        "delta": delta,
        "midband": midband_n,
        "dir_consistency": dir_n,
        "late_contrast": contrast_n,
        "self_score": self_n,
        "tag_penalty": tag_penalty,
        "neighbor_idx": neighbor_idx,
        "neighbor_mask": neighbor_mask,
    }


def _globalcore_lifestable_select(image_token, scores, lifecycle_features, tag_score, k_global, rows, cols, esp=1e-6):
    device = image_token.device
    n = int(image_token.shape[0])
    k_global = max(0, min(int(k_global), n))
    if k_global <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {"mode": "lifestable", "candidate_pool_size": 0}
    h_early, h_late, hidden_diag = _globalcore_lifestable_feature_pair(lifecycle_features, n, device=device)
    if h_early is None or h_late is None:
        return torch.empty(0, device=device, dtype=torch.long), {
            "mode": "lifestable",
            "candidate_pool_size": 0,
            **hidden_diag,
        }
    features = _globalcore_lifestable_feature_scores(h_early, h_late, tag_score, rows, cols, esp=esp)
    support = features["support"].float()
    cell_id = scores["cell_id"].long()
    pool = _globalcore_candidate_pool(support, cell_id, per_cell=12, global_extra=32, cap=224)
    object_extra = torch.argsort(scores["object_score"].float(), descending=True)[: min(24, n)]
    if int(object_extra.numel()) > 0:
        pool = torch.unique(torch.cat([pool.long(), object_extra.long()]), sorted=True)
    if int(pool.numel()) < k_global:
        fill_order = torch.argsort(support.float(), descending=True)
        pool = torch.unique(torch.cat([pool.long(), fill_order[: k_global].long()]), sorted=True)
    l = features["late_features"]
    z_pool = l[pool.long()].float()
    z_pool = z_pool / z_pool.norm(dim=-1, keepdim=True).clamp_min(float(esp))
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    near_selected = torch.zeros(n, device=device, dtype=torch.bool)
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    max_sim = torch.zeros(int(pool.numel()), device=device, dtype=torch.float32)
    selected = []
    target_per_cell = int(math.ceil(float(k_global) / max(1.0, float(num_cells))))
    hard_cell_cap = 12
    for cap in [hard_cell_cap, hard_cell_cap + 2, 999999]:
        while len(selected) < k_global:
            coverage = (float(target_per_cell) - counts[cell_id[pool].long()].float()).clamp_min(0.0) / max(1.0, float(target_per_cell))
            score = support[pool].float() + 0.25 * coverage - 0.25 * max_sim.float() - 0.05 * near_selected[pool].float()
            invalid = selected_mask[pool].bool()
            if cap < 999999:
                invalid = invalid | (counts[cell_id[pool].long()] >= int(cap))
            score = torch.where(invalid, torch.full_like(score, float("-inf")), score)
            if int(torch.isfinite(score).sum().item()) <= 0:
                break
            pos = int(torch.argmax(score).item())
            idx = int(pool[pos].item())
            selected.append(idx)
            selected_mask[idx] = True
            counts[int(cell_id[idx].item())] += 1
            local_neighbors = features["neighbor_idx"][idx][features["neighbor_mask"][idx].bool()].long()
            if int(local_neighbors.numel()) > 0:
                near_selected[local_neighbors] = True
            z = l[idx].float()
            z = z / z.norm().clamp_min(float(esp))
            max_sim = torch.maximum(max_sim, (z_pool * z.view(1, -1)).sum(dim=-1).float().clamp_min(0.0))
        if len(selected) >= k_global:
            break
    if len(selected) < k_global:
        fill_order = torch.argsort(support.float(), descending=True)
        for idx_val in fill_order.detach().cpu().tolist():
            idx = int(idx_val)
            if bool(selected_mask[idx].item()):
                continue
            selected.append(idx)
            selected_mask[idx] = True
            if len(selected) >= k_global:
                break
    chosen = torch.tensor(selected[:k_global], device=device, dtype=torch.long)
    mean_max_sim = float(max_sim[torch.isfinite(max_sim)].mean().item()) if int(max_sim.numel()) > 0 else 0.0
    diag = {
        "mode": "lifestable",
        "candidate_pool_size": int(pool.numel()),
        "pivot_actual": 0,
        "anchor_actual": 0,
        "context_actual": 0,
        "mean_max_sim_to_selected": float(mean_max_sim),
        "hidden_state_source": hidden_diag.get("hidden_state_source", "marc_multi_features"),
        "early_layer_idx": int(hidden_diag.get("early_layer_idx", 0)),
        "late_layer_idx": int(hidden_diag.get("late_layer_idx", 0)),
        "early_shape": hidden_diag.get("early_shape", []),
        "late_shape": hidden_diag.get("late_shape", []),
        "mean_delta_selected": _tag_v2_tensor_mean(features["delta"], chosen),
        "mean_midband_selected": _tag_v2_tensor_mean(features["midband"], chosen),
        "mean_dir_consistency_selected": _tag_v2_tensor_mean(features["dir_consistency"], chosen),
        "mean_late_contrast_selected": _tag_v2_tensor_mean(features["late_contrast"], chosen),
        "mean_tag_penalty_selected": _tag_v2_tensor_mean(features["tag_penalty"], chosen),
        "neighbor_idx": features["neighbor_idx"],
        "neighbor_mask": features["neighbor_mask"],
    }
    return torch.unique(chosen, sorted=True), diag


def _globalcore_near_neighbor_rate(indices, neighbor_idx, neighbor_mask):
    if indices is None or len(indices) <= 1:
        return 0.0
    selected = {int(x) for x in indices}
    if not selected:
        return 0.0
    near = 0
    for idx in selected:
        if idx < 0 or idx >= int(neighbor_idx.shape[0]):
            continue
        local = [int(x) for x in neighbor_idx[idx][neighbor_mask[idx].bool()].detach().cpu().tolist()]
        if any(x in selected for x in local):
            near += 1
    return float(near) / max(1.0, float(len(selected)))


def _globalcore_tag_select(
    image_token,
    image_attention,
    num_patches,
    keep,
    variant="globalcore_dartlite112_tag16",
    lifecycle_features=None,
    esp=1e-6,
):
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    variant = str(variant or "globalcore_dartlite112_tag16").lower()
    cfg = _globalcore_tag_variant_config(variant, keep)
    k_global = max(0, min(int(cfg["global"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_global))
    rows, cols = _sota_grid_shape(n)
    scores = _globalcore_score_pack(image_token, image_attention, rows, cols, esp=esp)
    ranked, meta = _holocore_tagv3_ranked_candidates(image_token, image_attention, keep, rows, cols, esp=esp)
    fallback_reason = "none"
    fallback_count = 0
    mode_name = str(cfg.get("mode", "dartlite"))
    if mode_name == "lifestable":
        global_core, core_diag = _globalcore_lifestable_select(
            image_token,
            scores,
            lifecycle_features,
            meta["tag_score"],
            k_global,
            rows,
            cols,
            esp=esp,
        )
        if str(core_diag.get("fallback_reason", "none")) in {
            "hidden_state_unavailable",
            "hidden_state_shape_mismatch",
        }:
            selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
            diag = {
                "selector_mode": "globalcore_lifestable_tag",
                "method_name": variant,
                "globalcore_mode": "lifestable",
                "K_total": int(keep),
                "K_global": int(k_global),
                "K_tag": int(k_tag),
                "global_actual": 0,
                "tag_actual": 0,
                "final_tokens": int(selected.numel()),
                "duplicate_count": 0,
                "global_protected": False,
                "global_drop_count": 0,
                "fallback_reason": str(core_diag.get("fallback_reason", "hidden_state_unavailable")),
                "fallback_count": int(selected.numel()),
                "tag_supp_source": str(cfg.get("source", "tag_v3_obj24_g96_fill8")),
                "tag_candidates_total": int(len(ranked)),
                "tag_candidates_after_exclude": 0,
                "tag_candidates_used": 0,
                "global_cell_min": 0,
                "global_cell_mean": 0.0,
                "global_cell_max": 0,
                "tag_supp_cell_min": 0,
                "tag_supp_cell_mean": 0.0,
                "tag_supp_cell_max": 0,
                "final_cell_min": 0,
                "final_cell_mean": 0.0,
                "final_cell_max": 0,
                "candidate_pool_size": int(core_diag.get("candidate_pool_size", 0)),
                "pivot_actual": 0,
                "anchor_actual": 0,
                "context_actual": 0,
                "mean_max_sim_to_selected": 0.0,
                "mean_local_contrast_selected": 0.0,
                "near_neighbor_selected_rate": 0.0,
                "overlap_supp_with_tag128": 0.0,
                "hidden_state_source": str(core_diag.get("hidden_state_source", "unavailable")),
                "early_layer_idx": int(core_diag.get("early_layer_idx", -1)),
                "late_layer_idx": int(core_diag.get("late_layer_idx", -1)),
                "early_shape": core_diag.get("early_shape", []),
                "late_shape": core_diag.get("late_shape", []),
                "global_indices": [],
                "tag_indices": [],
            }
            return torch.sort(selected.long()).values, diag
    elif mode_name == "vzipmedoid":
        global_core, core_diag = _globalcore_vzipmedoid_select(image_token, scores, k_global, rows, cols, esp=esp)
    else:
        global_core, core_diag = _globalcore_dartlite_select(image_token, scores, k_global, rows, cols, esp=esp)
    global_core = torch.unique(global_core.to(device=device, dtype=torch.long).view(-1), sorted=True)
    if int(global_core.numel()) != k_global:
        fallback_reason = "global_core_repair"
        global_core = _tag_v3_finalize_indices(global_core, k_global, scores["base_score"])

    global_set = {int(idx) for idx in global_core.detach().cpu().tolist()}
    used = set(global_set)
    tag_ids = []
    tag_candidates_after_exclude = 0
    for idx in ranked:
        idx = int(idx)
        if idx in global_set:
            continue
        tag_candidates_after_exclude += 1
        if idx in used:
            continue
        tag_ids.append(idx)
        used.add(idx)
        if len(tag_ids) >= k_tag:
            break
    if len(tag_ids) < k_tag:
        if fallback_reason == "none":
            fallback_reason = "tag_candidates_insufficient"
        for idx in torch.argsort(meta["tag_score"].float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            fallback_count += 1
            if len(tag_ids) >= k_tag:
                break
    final_values = sorted(global_set | {int(idx) for idx in tag_ids})
    if len(final_values) < keep:
        for idx in torch.argsort(scores["base_score"].float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            fallback_count += 1
            final_values = sorted(global_set | {int(x) for x in tag_ids})
            if len(final_values) >= keep:
                break
    final = torch.tensor(final_values[:keep], device=device, dtype=torch.long)
    final_set = {int(idx) for idx in final.detach().cpu().tolist()}
    tag_set = {int(idx) for idx in tag_ids[:k_tag]}
    duplicate_count = int(k_global + len(tag_ids[:k_tag]) - len(global_set | tag_set))
    global_drop_count = len(global_set - final_set)
    global_min, global_mean, global_max = _holocore_tag_cell_stats(global_core.detach().cpu().tolist(), scores["cell_id"])
    tag_min, tag_mean, tag_max = _holocore_tag_cell_stats(tag_ids[:k_tag], scores["cell_id"])
    final_min, final_mean, final_max = _holocore_tag_cell_stats(final.detach().cpu().tolist(), scores["cell_id"])
    if int(final.numel()) != keep:
        fallback_reason = "final_repair"
        final = _tag_v3_finalize_indices(final, keep, scores["base_score"])
        final_set = {int(idx) for idx in final.detach().cpu().tolist()}
        global_drop_count = len(global_set - final_set)
    diag = {
        "selector_mode": "globalcore_lifestable_tag" if mode_name == "lifestable" else "globalcore_tag_supplement",
        "method_name": variant,
        "globalcore_mode": mode_name,
        "K_total": int(keep),
        "K_global": int(k_global),
        "K_tag": int(k_tag),
        "global_actual": int(len(global_set & final_set)),
        "tag_actual": int(len(tag_set & final_set)),
        "final_tokens": int(final.numel()),
        "duplicate_count": int(max(0, duplicate_count)),
        "global_protected": bool(global_set.issubset(final_set)),
        "global_drop_count": int(global_drop_count),
        "fallback_reason": fallback_reason,
        "fallback_count": int(fallback_count),
        "tag_supp_source": str(cfg.get("source", "tag_v3_obj24_g96_fill8")),
        "tag_candidates_total": int(len(ranked)),
        "tag_candidates_after_exclude": int(tag_candidates_after_exclude),
        "tag_candidates_used": int(len(tag_ids[:k_tag])),
        "global_cell_min": global_min,
        "global_cell_mean": global_mean,
        "global_cell_max": global_max,
        "tag_supp_cell_min": tag_min,
        "tag_supp_cell_mean": tag_mean,
        "tag_supp_cell_max": tag_max,
        "final_cell_min": final_min,
        "final_cell_mean": final_mean,
        "final_cell_max": final_max,
        "candidate_pool_size": int(core_diag.get("candidate_pool_size", 0)),
        "pivot_actual": int(core_diag.get("pivot_actual", 0)),
        "anchor_actual": int(core_diag.get("anchor_actual", 0)),
        "context_actual": int(core_diag.get("context_actual", 0)),
        "mean_max_sim_to_selected": float(core_diag.get("mean_max_sim_to_selected", 0.0)),
        "mean_local_contrast_selected": _tag_v2_tensor_mean(scores["local"], final),
        "near_neighbor_selected_rate": _globalcore_near_neighbor_rate(final.detach().cpu().tolist(), scores["neighbor_idx"], scores["neighbor_mask"]),
        "overlap_supp_with_tag128": float(len(tag_set & meta["tag128_set"]) / max(1, len(tag_set))),
        "hidden_state_source": str(core_diag.get("hidden_state_source", "not_required")),
        "early_layer_idx": int(core_diag.get("early_layer_idx", -1)),
        "late_layer_idx": int(core_diag.get("late_layer_idx", -1)),
        "early_shape": core_diag.get("early_shape", []),
        "late_shape": core_diag.get("late_shape", []),
        "mean_delta_selected": float(core_diag.get("mean_delta_selected", 0.0)),
        "mean_midband_selected": float(core_diag.get("mean_midband_selected", 0.0)),
        "mean_dir_consistency_selected": float(core_diag.get("mean_dir_consistency_selected", 0.0)),
        "mean_late_contrast_selected": float(core_diag.get("mean_late_contrast_selected", 0.0)),
        "mean_tag_penalty_selected": float(core_diag.get("mean_tag_penalty_selected", 0.0)),
        "global_indices": sorted(global_set),
        "tag_indices": [int(idx) for idx in tag_ids[:k_tag]],
    }
    return torch.sort(final.long()).values, diag


def _globalcore_tag_log(diag):
    print(
        "[GLOBALCORE-TAG] "
        f"selector_mode={diag.get('selector_mode', 'globalcore_tag_supplement')} "
        f"method_name={diag.get('method_name', 'globalcore_dartlite112_tag16')} "
        f"globalcore_mode={diag.get('globalcore_mode', 'dartlite')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_global={int(diag.get('K_global', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"global_actual={int(diag.get('global_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"duplicate_count={int(diag.get('duplicate_count', 0))} "
        f"global_protected={str(bool(diag.get('global_protected', False))).lower()} "
        f"global_drop_count={int(diag.get('global_drop_count', 0))} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"candidate_pool_size={int(diag.get('candidate_pool_size', 0))} "
        f"pivot_actual={int(diag.get('pivot_actual', 0))} "
        f"anchor_actual={int(diag.get('anchor_actual', 0))} "
        f"context_actual={int(diag.get('context_actual', 0))} "
        f"global_cell_min={int(diag.get('global_cell_min', 0))} "
        f"global_cell_max={int(diag.get('global_cell_max', 0))} "
        f"tag_supp_cell_min={int(diag.get('tag_supp_cell_min', 0))} "
        f"tag_supp_cell_max={int(diag.get('tag_supp_cell_max', 0))} "
        f"final_cell_min={int(diag.get('final_cell_min', 0))} "
        f"final_cell_max={int(diag.get('final_cell_max', 0))} "
        f"mean_max_sim_to_selected={float(diag.get('mean_max_sim_to_selected', 0.0)):.4f} "
        f"near_neighbor_selected_rate={float(diag.get('near_neighbor_selected_rate', 0.0)):.4f} "
        f"overlap_supp_with_tag128={float(diag.get('overlap_supp_with_tag128', 0.0)):.4f} "
        f"hidden_state_source={diag.get('hidden_state_source', 'not_required')} "
        f"early_layer_idx={int(diag.get('early_layer_idx', -1))} "
        f"late_layer_idx={int(diag.get('late_layer_idx', -1))} "
        f"mean_delta_selected={float(diag.get('mean_delta_selected', 0.0)):.4f} "
        f"mean_midband_selected={float(diag.get('mean_midband_selected', 0.0)):.4f} "
        f"mean_dir_consistency_selected={float(diag.get('mean_dir_consistency_selected', 0.0)):.4f} "
        f"mean_late_contrast_selected={float(diag.get('mean_late_contrast_selected', 0.0)):.4f} "
        f"mean_tag_penalty_selected={float(diag.get('mean_tag_penalty_selected', 0.0)):.4f} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def _globalcore_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    globalcore_variant="globalcore_dartlite112_tag16",
    lifecycle_features=None,
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(globalcore_variant or "globalcore_dartlite112_tag16").lower()
    if n <= keep:
        cfg = _globalcore_tag_variant_config(variant, n)
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "globalcore_lifestable_tag" if cfg.get("mode") == "lifestable" else "globalcore_tag_supplement",
            "method_name": variant,
            "globalcore_mode": cfg.get("mode", "dartlite"),
            "K_total": int(selected.numel()),
            "K_global": int(selected.numel()),
            "K_tag": 0,
            "global_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "global_protected": True,
            "global_drop_count": 0,
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "tag_supp_source": "tag_v3_obj24_g96_fill8",
            "candidate_pool_size": 0,
            "pivot_actual": 0,
            "anchor_actual": 0,
            "context_actual": 0,
            "hidden_state_source": "not_required",
            "early_layer_idx": -1,
            "late_layer_idx": -1,
            "early_shape": [],
            "late_shape": [],
            "global_indices": selected.tolist(),
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("globalcore_tag_supplement", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        _globalcore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        with torch.no_grad():
            selected, diag = _globalcore_tag_select(
                image_token.float(),
                image_attention.float(),
                num_patches,
                keep,
                variant=variant,
                lifecycle_features=lifecycle_features,
                esp=esp,
            )
            diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
        _sota_log("globalcore_tag_supplement", keep, selected, image_attention.float(), diag.get("global_actual", 0), started, diag.get("fallback_reason", "none"))
        _globalcore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        cfg = _globalcore_tag_variant_config(variant, keep)
        diag = {
            "selector_mode": "globalcore_lifestable_tag" if cfg.get("mode") == "lifestable" else "globalcore_tag_supplement",
            "method_name": variant,
            "globalcore_mode": cfg.get("mode", "dartlite"),
            "K_total": int(keep),
            "K_global": 0,
            "K_tag": 0,
            "global_actual": 0,
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "global_protected": False,
            "global_drop_count": 0,
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": int(selected.numel()),
            "tag_supp_source": "tag_v3_obj24_g96_fill8",
            "candidate_pool_size": 0,
            "pivot_actual": 0,
            "anchor_actual": 0,
            "context_actual": 0,
            "hidden_state_source": "selector_exception",
            "early_layer_idx": -1,
            "late_layer_idx": -1,
            "early_shape": [],
            "late_shape": [],
            "global_indices": [],
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("globalcore_tag_supplement", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _globalcore_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected


_SUPPORTCORE_TAG_BASE_CONFIG = {
    "supportcore_bisc112_tag16_v1": {
        "support": 112,
        "tag": 16,
        "mode": "bisc",
        "candidate_pool": 224,
        "primitive": (0.20, 0.25, 0.25, 0.15, 0.15, 0.20, 0.05),
        "lambda": (0.35, 0.25, 0.15, 0.10, 0.10, 0.05, 0.20, 0.15, 0.10, 0.10),
        "mid_center": 0.55,
        "mid_sigma": 0.18,
        "max_cell_fraction": 0.125,
        "ring_target": (0.50, 0.58),
        "overlap_target": (0.30, 0.40),
        "micro_max": 3,
    },
    "supportcore_bisc112_tag16_v2": {
        "support": 112,
        "tag": 16,
        "mode": "bisc",
        "candidate_pool": 224,
        "primitive": (0.15, 0.20, 0.30, 0.20, 0.15, 0.30, 0.05),
        "lambda": (0.40, 0.20, 0.15, 0.12, 0.08, 0.05, 0.28, 0.12, 0.10, 0.12),
        "mid_center": 0.55,
        "mid_sigma": 0.18,
        "max_cell_fraction": 0.125,
        "ring_target": (0.50, 0.58),
        "overlap_target": (0.28, 0.38),
        "micro_max": 3,
    },
    "supportcore_bisc112_tag16_v3": {
        "support": 112,
        "tag": 16,
        "mode": "bisc",
        "candidate_pool": 224,
        "primitive": (0.15, 0.30, 0.20, 0.10, 0.25, 0.18, 0.05),
        "lambda": (0.32, 0.28, 0.15, 0.08, 0.12, 0.05, 0.18, 0.18, 0.12, 0.08),
        "mid_center": 0.60,
        "mid_sigma": 0.20,
        "max_cell_fraction": 0.15,
        "ring_target": (0.48, 0.60),
        "overlap_target": (0.32, 0.42),
        "micro_max": 3,
    },
    "supportcore_tiered112_tag16_v1": {
        "support": 112,
        "tag": 16,
        "mode": "tiered",
        "candidate_pool": 224,
        "primitive": (0.18, 0.24, 0.24, 0.16, 0.18, 0.22, 0.05),
        "lambda": (0.36, 0.24, 0.16, 0.10, 0.10, 0.04, 0.22, 0.14, 0.10, 0.10),
        "mid_center": 0.55,
        "mid_sigma": 0.18,
        "max_cell_fraction": 0.125,
        "ring_target": (0.50, 0.58),
        "overlap_target": (0.30, 0.40),
        "micro_max": 3,
    },
    "supportcore_rel112_tag16_v1": {
        "support": 112,
        "tag": 16,
        "mode": "rel",
        "candidate_pool": 224,
        "primitive": (0.16, 0.24, 0.22, 0.14, 0.18, 0.20, 0.05),
        "lambda": (0.30, 0.22, 0.15, 0.08, 0.20, 0.05, 0.20, 0.14, 0.10, 0.08),
        "mid_center": 0.55,
        "mid_sigma": 0.18,
        "max_cell_fraction": 0.125,
        "ring_target": (0.48, 0.60),
        "overlap_target": (0.30, 0.42),
        "micro_max": 3,
    },
    "supportcore_hbtail112_tag16_v1": {
        "support": 112,
        "tag": 16,
        "mode": "hbtail",
        "candidate_pool": 224,
        "primitive": (0.15, 0.22, 0.28, 0.20, 0.20, 0.24, 0.05),
        "lambda": (0.42, 0.20, 0.14, 0.12, 0.08, 0.04, 0.24, 0.12, 0.10, 0.12),
        "mid_center": 0.55,
        "mid_sigma": 0.18,
        "max_cell_fraction": 0.125,
        "ring_target": (0.50, 0.60),
        "overlap_target": (0.28, 0.38),
        "micro_max": 2,
    },
}


def _supportcore_variant_config(variant, keep):
    variant = str(variant or "supportcore_bisc112_tag16_v1").lower()
    if variant == "supportcore_tag":
        variant = "supportcore_bisc112_tag16_v1"
    base = dict(_SUPPORTCORE_TAG_BASE_CONFIG.get(variant, _SUPPORTCORE_TAG_BASE_CONFIG["supportcore_bisc112_tag16_v1"]))
    keep = max(0, int(keep))
    base["method"] = variant
    base["support"] = max(0, min(keep, int(base.get("support", 112))))
    base["tag"] = max(0, min(keep - int(base["support"]), int(base.get("tag", 16))))
    if int(base["support"]) + int(base["tag"]) != keep:
        base["tag"] = max(0, keep - int(base["support"]))
    return base


def _supportcore_row_col(n, rows, cols, device):
    ids = torch.arange(int(n), device=device, dtype=torch.long)
    return ids // max(1, int(cols)), ids % max(1, int(cols))


def _supportcore_top_mask(score, count):
    score = score.float()
    n = int(score.numel())
    count = max(0, min(int(count), n))
    mask = torch.zeros(n, device=score.device, dtype=torch.bool)
    if count > 0:
        mask[torch.argsort(score, descending=True)[:count].long()] = True
    return mask


def _supportcore_ring_mask(seed_mask, neighbor_idx, neighbor_mask, radius=2):
    n = int(seed_mask.numel())
    device = seed_mask.device
    ring = torch.zeros(n, device=device, dtype=torch.bool)
    frontier = seed_mask.bool().clone()
    seen = seed_mask.bool().clone()
    for _ in range(max(1, int(radius))):
        next_frontier = torch.zeros(n, device=device, dtype=torch.bool)
        for idx in torch.nonzero(frontier, as_tuple=False).view(-1).tolist():
            neigh = neighbor_idx[int(idx)][neighbor_mask[int(idx)]].long()
            if neigh.numel() > 0:
                next_frontier[neigh] = True
        next_frontier &= ~seen
        ring |= next_frontier
        seen |= next_frontier
        frontier = next_frontier
    return ring & ~seed_mask.bool()


def _supportcore_relation_bridge_score(n, rows, cols, anchors, max_pairs=120, esp=1e-6):
    device = anchors.device if torch.is_tensor(anchors) else torch.device("cpu")
    n = int(n)
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    if n <= 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    row, col = _supportcore_row_col(n, rows, cols, device)
    point_r = row.float()
    point_c = col.float()
    anchor = torch.as_tensor(anchors, device=device, dtype=torch.long).view(-1)
    anchor = torch.unique(anchor[(anchor >= 0) & (anchor < n)], sorted=False)
    if int(anchor.numel()) < 2:
        return torch.zeros(n, device=device, dtype=torch.float32)
    if int(anchor.numel()) > 16:
        anchor = anchor[:16]
    ar = (anchor // cols).float()
    ac = (anchor % cols).float()
    score = torch.zeros(n, device=device, dtype=torch.float32)
    pair_count = 0
    for a_pos in range(int(anchor.numel())):
        for b_pos in range(a_pos + 1, int(anchor.numel())):
            dr = ar[b_pos] - ar[a_pos]
            dc = ac[b_pos] - ac[a_pos]
            length_sq = dr * dr + dc * dc
            if float(length_sq.item()) < float(esp):
                continue
            proj = ((point_r - ar[a_pos]) * dr + (point_c - ac[a_pos]) * dc) / length_sq.clamp_min(float(esp))
            on_segment = (proj >= 0.05) & (proj <= 0.95)
            nearest_r = ar[a_pos] + proj.clamp(0.0, 1.0) * dr
            nearest_c = ac[a_pos] + proj.clamp(0.0, 1.0) * dc
            dist = torch.sqrt((point_r - nearest_r).pow(2) + (point_c - nearest_c).pow(2))
            width = max(0.75, 0.08 * max(rows, cols))
            local = torch.exp(-(dist / width).pow(2)) * on_segment.float()
            score = torch.maximum(score, local)
            pair_count += 1
            if pair_count >= int(max_pairs):
                break
        if pair_count >= int(max_pairs):
            break
    return _minmax(score, esp=esp)


def _supportcore_cell_undercovered(cell_id, selected_mask=None):
    n = int(cell_id.numel())
    device = cell_id.device
    num_cells = int(cell_id.max().item()) + 1 if n > 0 else 1
    if selected_mask is None:
        counts = torch.bincount(cell_id.long(), minlength=max(1, num_cells)).float()
    else:
        selected_ids = torch.nonzero(selected_mask.bool(), as_tuple=False).view(-1)
        counts = torch.bincount(cell_id[selected_ids].long(), minlength=max(1, num_cells)).float()
    return 1.0 / torch.sqrt(1.0 + counts[cell_id].float())


def _supportcore_feature_pack(
    image_token,
    image_attention,
    rows,
    cols,
    esp=1e-6,
    mid_center=0.55,
    mid_sigma=0.18,
    primitive_weights=None,
):
    device = image_token.device
    n = int(image_token.shape[0])
    rows = int(rows)
    cols = int(cols)
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention, rows, cols, esp=esp
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    row, col = _supportcore_row_col(n, rows, cols, device)
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    rank = torch.full((n,), n + 1, device=device, dtype=torch.long)
    order = torch.argsort(tag_score.float(), descending=True)
    rank[order] = torch.arange(1, n + 1, device=device, dtype=torch.long)
    tag_percentile = 1.0 - (rank.float() - 1.0) / max(1.0, float(n - 1))
    mid_sigma = max(float(mid_sigma), float(esp))
    mid_tag = torch.exp(-((tag_percentile - float(mid_center)).pow(2)) / (2.0 * mid_sigma * mid_sigma))
    tag64 = _supportcore_top_mask(tag_score, min(64, n))
    tag16 = _supportcore_top_mask(tag_score, min(16, n))
    tag32 = _supportcore_top_mask(tag_score, min(32, n))
    tag_ring1 = _supportcore_ring_mask(tag64, neighbor_idx, neighbor_mask, radius=1)
    tag_ring2 = _supportcore_ring_mask(tag64, neighbor_idx, neighbor_mask, radius=2)
    valid = neighbor_mask.float()
    local_var = ((1.0 - local[:, None]).abs() * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    edge_like = _minmax(0.65 * local.float() + 0.35 * local_var.float(), esp=esp)
    border = ((row == 0) | (row == rows - 1) | (col == 0) | (col == cols - 1)).float()
    position_penalty = _minmax(border * attn.float() * (1.0 - local.float()), esp=esp)
    direct_tag = tag64.float()
    anchors = torch.unique(
        torch.cat(
            [
                torch.argsort(attn.float(), descending=True)[: min(16, n)],
                torch.argsort(tag_score.float(), descending=True)[: min(16, n)],
                torch.argsort((0.5 * local + 0.5 * mid_tag).float(), descending=True)[: min(16, n)],
            ]
        ),
        sorted=False,
    )
    relation_bridge = _supportcore_relation_bridge_score(n, rows, cols, anchors, esp=esp)
    if primitive_weights is None:
        primitive_weights = (0.20, 0.25, 0.25, 0.15, 0.15, 0.20, 0.05)
    a1, a2, a3, a4, a5, a6, a7 = [float(x) for x in primitive_weights]
    primitive = _minmax(
        a1 * attn.float()
        + a2 * local.float()
        + a3 * mid_tag.float()
        + a4 * tag_ring2.float()
        + a5 * edge_like.float()
        - a6 * direct_tag.float()
        - a7 * position_penalty.float(),
        esp=esp,
    )
    return {
        "attn": attn.float(),
        "norm": norm.float(),
        "local": local.float(),
        "edge_like": edge_like.float(),
        "object": object_score.float(),
        "global": global_score.float(),
        "tag_score": tag_score.float(),
        "tag_percentile": tag_percentile.float(),
        "mid_tag": mid_tag.float(),
        "tag64": tag64,
        "tag32": tag32,
        "tag16": tag16,
        "tag_ring1": tag_ring1.float(),
        "tag_ring2": tag_ring2.float(),
        "primitive": primitive.float(),
        "relation_bridge": relation_bridge.float(),
        "cell_id": cell_id.long(),
        "row": row.long(),
        "col": col.long(),
        "neighbor_idx": neighbor_idx.long(),
        "neighbor_mask": neighbor_mask.bool(),
        "position_penalty": position_penalty.float(),
    }


def _supportcore_simple_budget_select(score, cell_id, neighbor_idx, neighbor_mask, target, rows, cols):
    del rows, cols
    device = score.device
    n = int(score.numel())
    target = max(0, min(int(target), n))
    if target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    num_cells = int(cell_id.max().item()) + 1 if n > 0 else 1
    min_per_cell = 1 if target >= num_cells else 0
    max_per_cell = max(min_per_cell, int(math.ceil(float(target) / max(1.0, float(num_cells)))) + 2)
    selected = []
    seen = set()
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    blocked = torch.zeros(n, device=device, dtype=torch.bool)
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0 or min_per_cell <= 0:
            continue
        idx = int(ids[torch.argmax(score[ids].float()).item()].item())
        selected.append(idx)
        seen.add(idx)
        cell_counts[cell] += 1
        neigh = neighbor_idx[idx][neighbor_mask[idx]].long()
        if neigh.numel() > 0:
            blocked[neigh] = True
        if len(selected) >= target:
            return torch.tensor(selected, device=device, dtype=torch.long)
    for idx in torch.argsort(score.float(), descending=True).tolist():
        if len(selected) >= target:
            break
        idx = int(idx)
        if idx in seen:
            continue
        cell = int(cell_id[idx].item())
        if int(cell_counts[cell].item()) >= max_per_cell:
            continue
        if bool(blocked[idx].item()) and len(selected) < target // 2:
            continue
        selected.append(idx)
        seen.add(idx)
        cell_counts[cell] += 1
        neigh = neighbor_idx[idx][neighbor_mask[idx]].long()
        if neigh.numel() > 0:
            blocked[neigh] = True
    if len(selected) < target:
        for idx in torch.argsort(score.float(), descending=True).tolist():
            if len(selected) >= target:
                break
            idx = int(idx)
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
    return torch.tensor(selected[:target], device=device, dtype=torch.long)


def _supportcore_budget_persistence(
    primitive,
    cell_id,
    neighbor_idx,
    neighbor_mask,
    budgets=None,
    rows=24,
    cols=24,
    esp=1e-6,
):
    device = primitive.device
    n = int(primitive.numel())
    if budgets is None:
        budgets = [64, 80, 96, 112, 128, 160, 192]
    weight_map = {64: 2.00, 80: 1.70, 96: 1.45, 112: 1.20, 128: 1.00, 160: 0.70, 192: 0.50}
    persistence = torch.zeros(n, device=device, dtype=torch.float32)
    for budget in budgets:
        budget = max(0, min(int(budget), n))
        if budget <= 0:
            continue
        selected = _supportcore_simple_budget_select(primitive.float(), cell_id.long(), neighbor_idx.long(), neighbor_mask.bool(), budget, rows, cols)
        if selected.numel() > 0:
            persistence[selected.long()] += float(weight_map.get(int(budget), 1.0))
    return _minmax(persistence, esp=esp)


def _supportcore_candidate_pool(pack, cfg, support_target):
    n = int(pack["primitive"].numel())
    cap = min(n, max(int(cfg.get("candidate_pool", 224)), int(support_target)))
    device = pack["primitive"].device
    score = _minmax(0.55 * pack["primitive"].float() + 0.45 * pack["persistence"].float(), esp=1e-6)
    candidates = []
    for key, take in [
        ("primitive", 32),
        ("persistence", 32),
        ("local", 32),
        ("mid_tag", 32),
        ("relation_bridge", 32),
        ("score", 64),
    ]:
        source = score if key == "score" else pack[key].float()
        for idx in torch.argsort(source, descending=True)[: min(take, n)].tolist():
            idx = int(idx)
            if idx not in candidates:
                candidates.append(idx)
    cell_id = pack["cell_id"]
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        local_score = score[ids]
        for pos in torch.argsort(local_score, descending=True)[: min(4, int(ids.numel()))].tolist():
            idx = int(ids[int(pos)].item())
            if idx not in candidates:
                candidates.append(idx)
    for idx in torch.argsort(score, descending=True).tolist():
        idx = int(idx)
        if idx not in candidates:
            candidates.append(idx)
        if len(candidates) >= cap:
            break
    return torch.tensor(candidates[:cap], device=device, dtype=torch.long)


def _supportcore_neighbor_selected_count(selected_mask, neighbor_idx, neighbor_mask):
    counts = torch.zeros(int(selected_mask.numel()), device=selected_mask.device, dtype=torch.float32)
    selected = selected_mask.bool()
    for idx in torch.nonzero(selected, as_tuple=False).view(-1).tolist():
        neigh = neighbor_idx[int(idx)][neighbor_mask[int(idx)]].long()
        if neigh.numel() > 0:
            counts[neigh] += 1.0
    return counts


def _supportcore_cell_deviation(indices, cell_id):
    idx = torch.as_tensor(indices, device=cell_id.device, dtype=torch.long).view(-1)
    if idx.numel() == 0:
        return 0.0
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    counts = torch.bincount(cell_id[idx].long(), minlength=max(1, num_cells)).float()
    return float((counts - counts.mean()).abs().mean().item())


def _supportcore_micro_cluster_rate(indices, neighbor_idx, neighbor_mask):
    idx = torch.as_tensor(indices, device=neighbor_idx.device, dtype=torch.long).view(-1)
    if idx.numel() == 0:
        return 0.0
    selected_mask = torch.zeros(int(neighbor_idx.shape[0]), device=neighbor_idx.device, dtype=torch.bool)
    selected_mask[idx.long()] = True
    clustered = 0
    for token_id in idx.tolist():
        neigh = neighbor_idx[int(token_id)][neighbor_mask[int(token_id)]].long()
        if neigh.numel() > 0 and bool(selected_mask[neigh].any().item()):
            clustered += 1
    return float(clustered / max(1, int(idx.numel())))


def _supportcore_greedy_select(pack, cfg, support_target, candidate_pool):
    device = pack["primitive"].device
    n = int(pack["primitive"].numel())
    support_target = max(0, min(int(support_target), n))
    if support_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    selected = []
    cell_id = pack["cell_id"]
    num_cells = int(cell_id.max().item()) + 1 if n > 0 else 1
    target_per_cell = max(1, int(math.floor(float(support_target) / max(1.0, float(num_cells)))))
    max_per_cell = max(target_per_cell + 2, int(math.ceil(float(support_target) * float(cfg.get("max_cell_fraction", 0.125)))))
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    pool_mask = torch.zeros(n, device=device, dtype=torch.bool)
    pool_mask[candidate_pool.long()] = True
    l1, l2, l3, l4, l5, l6, m1, m2, m3, m4 = [float(x) for x in cfg.get("lambda")]
    ring_low, ring_high = [float(x) for x in cfg.get("ring_target", (0.50, 0.58))]
    overlap_low, overlap_high = [float(x) for x in cfg.get("overlap_target", (0.30, 0.40))]
    micro_max = int(cfg.get("micro_max", 3))
    mode = str(cfg.get("mode", "bisc"))
    base = l1 * pack["persistence"].float() + l2 * pack["primitive"].float()
    if mode == "rel":
        base = base + 0.15 * pack["relation_bridge"].float()
    elif mode == "hbtail":
        tail = _minmax(0.25 * pack["mid_tag"] + 0.20 * pack["tag_ring2"] + 0.20 * pack["local"] + 0.15 * _supportcore_cell_undercovered(cell_id) + 0.15 * pack["relation_bridge"] - 0.20 * pack["tag64"].float(), esp=1e-6)
        base = base + 0.20 * tail
    elif mode == "tiered":
        base = base + 0.08 * pack["tag_ring2"].float() + 0.08 * pack["relation_bridge"].float()
    for _ in range(support_target):
        if len(selected) >= support_target:
            break
        cell_bonus = torch.zeros(n, device=device, dtype=torch.float32)
        under = cell_counts[cell_id].float() < float(target_per_cell)
        soft = cell_counts[cell_id].float() < float(max_per_cell)
        cell_bonus = torch.where(under, torch.ones_like(cell_bonus), torch.where(soft, torch.full_like(cell_bonus, 0.25), torch.full_like(cell_bonus, -0.75)))
        selected_count = max(1, len(selected))
        current_ring = float(sum(1 for idx in selected if bool(pack["tag_ring2"][int(idx)].item())) / selected_count)
        current_overlap = float(sum(1 for idx in selected if bool(pack["tag64"][int(idx)].item())) / selected_count)
        ring_bonus = torch.zeros(n, device=device, dtype=torch.float32)
        if current_ring < ring_low:
            ring_bonus += pack["tag_ring2"].float()
        elif current_ring > ring_high:
            ring_bonus -= pack["tag_ring2"].float()
        overlap_penalty = torch.zeros(n, device=device, dtype=torch.float32)
        if current_overlap > overlap_high:
            overlap_penalty += pack["tag64"].float()
        elif current_overlap < overlap_low:
            overlap_penalty -= 0.25 * pack["tag64"].float()
        neigh_count = _supportcore_neighbor_selected_count(selected_mask, pack["neighbor_idx"], pack["neighbor_mask"])
        micro_bonus = torch.where((neigh_count > 0) & (neigh_count <= float(micro_max)), torch.ones_like(neigh_count) * 0.5, torch.zeros_like(neigh_count))
        over_cluster = torch.clamp(neigh_count - float(micro_max), min=0.0)
        score = (
            base
            + l3 * cell_bonus
            + l4 * ring_bonus
            + l5 * pack["relation_bridge"].float()
            + l6 * micro_bonus
            - m1 * overlap_penalty
            - m2 * torch.clamp(neigh_count / 8.0, min=0.0, max=1.0)
            - m3 * torch.clamp(over_cluster / 8.0, min=0.0, max=1.0)
            - m4 * torch.where((current_ring > ring_high) & pack["tag_ring2"].bool(), torch.ones(n, device=device), torch.zeros(n, device=device))
        )
        allowed = pool_mask & ~selected_mask & (cell_counts[cell_id] < max_per_cell)
        if int(allowed.sum().item()) <= 0:
            allowed = ~selected_mask
        masked = torch.where(allowed, score.float(), torch.full_like(score.float(), float("-inf")))
        idx = int(torch.argmax(masked).item())
        if not math.isfinite(float(masked[idx].item())):
            break
        selected.append(idx)
        selected_mask[idx] = True
        cell_counts[int(cell_id[idx].item())] += 1
    if len(selected) < support_target:
        fill_score = _minmax(base + 0.10 * pack["attn"].float(), esp=1e-6)
        for idx in torch.argsort(fill_score.float(), descending=True).tolist():
            if len(selected) >= support_target:
                break
            idx = int(idx)
            if not bool(selected_mask[idx].item()):
                selected.append(idx)
                selected_mask[idx] = True
    return torch.sort(torch.tensor(selected[:support_target], device=device, dtype=torch.long)).values


def _supportcore_select(
    image_token,
    image_attention,
    num_patches,
    keep,
    supportcore_variant="supportcore_bisc112_tag16_v1",
    esp=1e-6,
):
    del num_patches
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    cfg = _supportcore_variant_config(supportcore_variant, keep)
    rows, cols = _sota_grid_shape(n)
    pack = _supportcore_feature_pack(
        image_token.float(),
        image_attention.float(),
        rows,
        cols,
        esp=esp,
        mid_center=float(cfg.get("mid_center", 0.55)),
        mid_sigma=float(cfg.get("mid_sigma", 0.18)),
        primitive_weights=cfg.get("primitive"),
    )
    budgets = [64, 80, 96, 112, 128, 160, 192]
    pack["persistence"] = _supportcore_budget_persistence(
        pack["primitive"], pack["cell_id"], pack["neighbor_idx"], pack["neighbor_mask"], budgets=budgets, rows=rows, cols=cols, esp=esp
    )
    k_support = max(0, min(int(cfg["support"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_support))
    pool = _supportcore_candidate_pool(pack, cfg, k_support)
    support = _supportcore_greedy_select(pack, cfg, k_support, pool)
    support = _tag_v3_finalize_indices(support, k_support, pack["primitive"].float())
    ranked, meta = _holocore_tagv3_ranked_candidates(image_token, image_attention, keep, rows, cols, esp=esp)
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    used = set(support_set)
    tag_ids = []
    for idx in ranked:
        idx = int(idx)
        if idx in used:
            continue
        tag_ids.append(idx)
        used.add(idx)
        if len(tag_ids) >= k_tag:
            break
    if len(tag_ids) < k_tag:
        for idx in torch.argsort(meta["tag_score"].float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            if len(tag_ids) >= k_tag:
                break
    final_values = sorted(support_set | {int(x) for x in tag_ids[:k_tag]})
    if len(final_values) < keep:
        for idx in torch.argsort(pack["attn"].float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            final_values = sorted(support_set | {int(x) for x in tag_ids})
            if len(final_values) >= keep:
                break
    final = torch.tensor(final_values[:keep], device=device, dtype=torch.long)
    final_set = {int(x) for x in final.detach().cpu().tolist()}
    tag_set = {int(x) for x in tag_ids[:k_tag]}
    duplicate_count = int(k_support + len(tag_set) - len(support_set | tag_set))
    tag64 = {int(x) for x in torch.nonzero(pack["tag64"], as_tuple=False).view(-1).detach().cpu().tolist()}
    ring2 = {int(x) for x in torch.nonzero(pack["tag_ring2"].bool(), as_tuple=False).view(-1).detach().cpu().tolist()}
    support_list = sorted(support_set)
    support_tensor = torch.tensor(support_list, device=device, dtype=torch.long)
    diag = {
        "selector_mode": "supportcore_tag",
        "method_name": str(cfg["method"]),
        "K_total": int(keep),
        "K_support": int(k_support),
        "K_tag": int(k_tag),
        "support_actual": int(len(support_set & final_set)),
        "tag_actual": int(len(tag_set & final_set)),
        "final_tokens": int(final.numel()),
        "duplicate_count": int(max(0, duplicate_count)),
        "support_drop_count": int(len(support_set - final_set)),
        "fallback_reason": "none",
        "fallback_count": 0,
        "candidate_pool": int(pool.numel()),
        "virtual_budgets": budgets,
        "tag64_overlap": float(len(support_set & tag64) / max(1, len(support_set))),
        "tag64_ring2": float(len(support_set & ring2) / max(1, len(support_set))),
        "micro_cluster_rate": _supportcore_micro_cluster_rate(support_list, pack["neighbor_idx"], pack["neighbor_mask"]),
        "mean_budget_persistence": float(pack["persistence"][support_tensor].mean().item()) if support_tensor.numel() > 0 else 0.0,
        "mean_relation_bridge_score": float(pack["relation_bridge"][support_tensor].mean().item()) if support_tensor.numel() > 0 else 0.0,
        "mean_cell_quota_deviation": _supportcore_cell_deviation(support_list, pack["cell_id"]),
        "support_indices": support_list,
        "tag_indices": sorted(tag_set),
    }
    return final.long(), diag


def _supportcore_log(diag):
    print(
        "[SUPPORTCORE-TAG] "
        "selector_mode=supportcore_tag "
        f"method_name={diag.get('method_name', 'supportcore_bisc112_tag16_v1')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_support={int(diag.get('K_support', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"support_actual={int(diag.get('support_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"duplicate_count={int(diag.get('duplicate_count', 0))} "
        f"support_drop_count={int(diag.get('support_drop_count', 0))} "
        f"candidate_pool={int(diag.get('candidate_pool', 0))} "
        f"tag64_overlap={float(diag.get('tag64_overlap', 0.0)):.4f} "
        f"tag64_ring2={float(diag.get('tag64_ring2', 0.0)):.4f} "
        f"micro_cluster_rate={float(diag.get('micro_cluster_rate', 0.0)):.4f} "
        f"mean_budget_persistence={float(diag.get('mean_budget_persistence', 0.0)):.4f} "
        f"mean_relation_bridge_score={float(diag.get('mean_relation_bridge_score', 0.0)):.4f} "
        f"mean_cell_quota_deviation={float(diag.get('mean_cell_quota_deviation', 0.0)):.4f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def _supportcore_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    supportcore_variant="supportcore_bisc112_tag16_v1",
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(supportcore_variant or "supportcore_bisc112_tag16_v1").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "supportcore_tag",
            "method_name": variant,
            "K_total": int(selected.numel()),
            "K_support": int(selected.numel()),
            "K_tag": 0,
            "support_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": 0,
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "candidate_pool": 0,
            "virtual_budgets": [],
            "tag64_overlap": 0.0,
            "tag64_ring2": 0.0,
            "micro_cluster_rate": 0.0,
            "mean_budget_persistence": 0.0,
            "mean_relation_bridge_score": 0.0,
            "mean_cell_quota_deviation": 0.0,
            "support_indices": selected.detach().cpu().tolist(),
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("supportcore_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        _supportcore_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        selected, diag = _supportcore_select(
            image_token.float(),
            image_attention.float(),
            num_patches,
            keep,
            supportcore_variant=variant,
            esp=esp,
        )
        diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
        _sota_log("supportcore_tag", keep, selected, image_attention.float(), diag.get("support_actual", 0), started, diag.get("fallback_reason", "none"))
        _supportcore_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _tag_v3_finalize_indices(None, keep, image_attention.float())
        cfg = _supportcore_variant_config(variant, keep)
        diag = {
            "selector_mode": "supportcore_tag",
            "method_name": variant,
            "K_total": int(keep),
            "K_support": int(cfg.get("support", 0)),
            "K_tag": int(cfg.get("tag", 0)),
            "support_actual": 0,
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": int(cfg.get("support", 0)),
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": int(selected.numel()),
            "candidate_pool": 0,
            "virtual_budgets": [],
            "tag64_overlap": 0.0,
            "tag64_ring2": 0.0,
            "micro_cluster_rate": 0.0,
            "mean_budget_persistence": 0.0,
            "mean_relation_bridge_score": 0.0,
            "mean_cell_quota_deviation": 0.0,
            "support_indices": [],
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("supportcore_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _supportcore_log(diag)
        return (selected, diag) if return_diagnostics else selected


def _supportcore_goal_v2_variant_config(variant, keep):
    text = str(variant or "").lower()
    family = "celladaptive"
    for name in ("celladaptive", "budgetstable", "reservoir", "relpos", "anchorcluster", "hybrid"):
        if name in text:
            family = name
            break
    keep = max(0, int(keep))
    support = min(112, keep)
    tag_count = min(16, max(0, keep - support))
    if support + tag_count != keep:
        tag_count = max(0, keep - support)
    cfg = {
        "method": str(variant or "supportcore_goal_v2").lower(),
        "family": family,
        "support": support,
        "tag": tag_count,
        "cell_min": 2,
        "cell_max": 12,
        "local_cap": 4,
        "candidate_pool": 256,
        "weights": {
            "primitive": 0.35,
            "attention": 0.20,
            "local": 0.15,
            "cell": 0.10,
            "persistence": 0.10,
            "relation": 0.05,
            "reservoir": 0.05,
        },
    }
    if family == "budgetstable":
        cfg["weights"].update({"primitive": 0.22, "attention": 0.16, "local": 0.12, "cell": 0.12, "persistence": 0.30, "relation": 0.03, "reservoir": 0.05})
    elif family == "reservoir":
        cfg["weights"].update({"primitive": 0.24, "attention": 0.16, "local": 0.12, "cell": 0.10, "persistence": 0.18, "relation": 0.04, "reservoir": 0.16})
    elif family == "relpos":
        cfg["weights"].update({"primitive": 0.26, "attention": 0.16, "local": 0.14, "cell": 0.10, "persistence": 0.08, "relation": 0.22, "reservoir": 0.04})
    elif family == "anchorcluster":
        cfg["weights"].update({"primitive": 0.32, "attention": 0.22, "local": 0.18, "cell": 0.14, "persistence": 0.08, "relation": 0.03, "reservoir": 0.03})
        cfg["local_cap"] = 3
    elif family == "hybrid":
        cfg["weights"].update({"primitive": 0.24, "attention": 0.16, "local": 0.14, "cell": 0.14, "persistence": 0.20, "relation": 0.08, "reservoir": 0.04})
        cfg["cell_min"] = 3
    return cfg


def _supportcore_goal_v2_cell_mean(values, cell_id, esp=1e-6):
    n = int(values.numel())
    device = values.device
    num_cells = int(cell_id.max().item()) + 1 if n > 0 else 1
    sums = torch.zeros(num_cells, device=device, dtype=torch.float32)
    counts = torch.zeros(num_cells, device=device, dtype=torch.float32)
    sums.scatter_add_(0, cell_id.long(), values.float())
    counts.scatter_add_(0, cell_id.long(), torch.ones(n, device=device, dtype=torch.float32))
    return sums / counts.clamp_min(float(esp))


def _supportcore_goal_v2_rank_norm(values):
    n = int(values.numel())
    if n <= 0:
        return values.float()
    order = torch.argsort(values.float(), descending=True)
    rank = torch.empty(n, device=values.device, dtype=torch.float32)
    rank[order] = torch.arange(n, device=values.device, dtype=torch.float32)
    return 1.0 - rank / max(1.0, float(n - 1))


def _supportcore_goal_v2_feature_pack(image_token, image_attention, rows, cols, esp=1e-6):
    device = image_token.device
    n = int(image_token.shape[0])
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention.float(), rows, cols, esp=esp
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    fine_cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=8, device=device)
    row, col = _supportcore_row_col(n, rows, cols, device)
    row_f = row.float() / max(1.0, float(rows - 1))
    col_f = col.float() / max(1.0, float(cols - 1))
    center_dist = torch.sqrt((row_f - 0.5).pow(2) + (col_f - 0.5).pow(2))
    center_score = _minmax(1.0 - center_dist, esp=esp)
    border = ((row == 0) | (row == rows - 1) | (col == 0) | (col == cols - 1)).float()
    primitive = _minmax(0.48 * attn.float() + 0.20 * norm.float() + 0.20 * local.float() + 0.12 * global_score.float(), esp=esp)
    cell_attn = _supportcore_goal_v2_cell_mean(attn.float(), cell_id, esp=esp)
    cell_local = _supportcore_goal_v2_cell_mean(local.float(), cell_id, esp=esp)
    cell_norm = _supportcore_goal_v2_cell_mean(norm.float(), cell_id, esp=esp)
    cell_score = _minmax(0.45 * cell_attn + 0.30 * cell_local + 0.15 * cell_norm + 0.10 * (1.0 - center_score.new_tensor(0.0)), esp=esp)
    cell_token_score = cell_score[cell_id.long()]
    primitive_rank = _supportcore_goal_v2_rank_norm(primitive)
    persistence = _minmax(
        3.0 * (primitive_rank >= (1.0 - min(64, n) / max(1.0, float(n)))).float()
        + 2.5 * (primitive_rank >= (1.0 - min(80, n) / max(1.0, float(n)))).float()
        + 2.0 * (primitive_rank >= (1.0 - min(96, n) / max(1.0, float(n)))).float()
        + 1.5 * (primitive_rank >= (1.0 - min(112, n) / max(1.0, float(n)))).float()
        + 1.0 * primitive_rank,
        esp=esp,
    )
    anchor_mask = primitive_rank >= (1.0 - min(64, n) / max(1.0, float(n)))
    row_anchor = torch.bincount(row[anchor_mask].long(), minlength=max(1, rows)).float()
    col_anchor = torch.bincount(col[anchor_mask].long(), minlength=max(1, cols)).float()
    relation = _minmax(row_anchor[row.long()] + col_anchor[col.long()] + 0.50 * center_score + 0.25 * local.float(), esp=esp)
    reservoir_score = _minmax(0.55 * primitive + 0.25 * persistence + 0.20 * local, esp=esp)
    reservoir192 = torch.argsort(reservoir_score.float(), descending=True)[: min(192, n)]
    reservoir = torch.zeros(n, device=device, dtype=torch.float32)
    if int(reservoir192.numel()) > 0:
        reservoir[reservoir192.long()] = 1.0
    reservoir = _minmax(reservoir + 0.20 * local.float(), esp=esp)
    return {
        "attn": attn.float(),
        "norm": norm.float(),
        "local": local.float(),
        "object": object_score.float(),
        "global": global_score.float(),
        "primitive": primitive.float(),
        "cell_id": cell_id.long(),
        "fine_cell_id": fine_cell_id.long(),
        "cell_score": cell_token_score.float(),
        "persistence": persistence.float(),
        "relation": relation.float(),
        "reservoir": reservoir.float(),
        "row": row.long(),
        "col": col.long(),
        "center": center_score.float(),
        "border": border.float(),
        "neighbor_idx": neighbor_idx.long(),
        "neighbor_mask": neighbor_mask.bool(),
    }


def _supportcore_goal_v2_score(pack, cfg, selected_mask=None):
    weights = cfg.get("weights", {})
    score = (
        float(weights.get("primitive", 0.35)) * pack["primitive"].float()
        + float(weights.get("attention", 0.20)) * pack["attn"].float()
        + float(weights.get("local", 0.15)) * pack["local"].float()
        + float(weights.get("cell", 0.10)) * pack["cell_score"].float()
        + float(weights.get("persistence", 0.10)) * pack["persistence"].float()
        + float(weights.get("relation", 0.05)) * pack["relation"].float()
        + float(weights.get("reservoir", 0.05)) * pack["reservoir"].float()
    )
    if selected_mask is not None:
        neigh = _supportcore_neighbor_selected_count(selected_mask.bool(), pack["neighbor_idx"], pack["neighbor_mask"])
        score = score - 0.10 * torch.clamp(neigh / 8.0, min=0.0, max=1.0)
    return _minmax(score.float(), esp=1e-6)


def _supportcore_goal_v2_candidate_pool(pack, cfg, target):
    n = int(pack["primitive"].numel())
    cap = min(n, max(int(cfg.get("candidate_pool", 256)), int(target)))
    device = pack["primitive"].device
    score = _supportcore_goal_v2_score(pack, cfg)
    candidates = []
    for key, take in [
        ("primitive", 48),
        ("attn", 32),
        ("local", 32),
        ("persistence", 48),
        ("relation", 32),
        ("reservoir", 48),
        ("cell_score", 32),
        ("score", 80),
    ]:
        source = score if key == "score" else pack[key].float()
        for idx in torch.argsort(source, descending=True)[: min(take, n)].tolist():
            idx = int(idx)
            if idx not in candidates:
                candidates.append(idx)
    cell_id = pack["cell_id"]
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    for cell in range(num_cells):
        ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        local_score = score[ids]
        for pos in torch.argsort(local_score, descending=True)[: min(6, int(ids.numel()))].tolist():
            idx = int(ids[int(pos)].item())
            if idx not in candidates:
                candidates.append(idx)
    for idx in torch.argsort(score, descending=True).tolist():
        idx = int(idx)
        if idx not in candidates:
            candidates.append(idx)
        if len(candidates) >= cap:
            break
    return torch.tensor(candidates[:cap], device=device, dtype=torch.long)


def _supportcore_goal_v2_select_support(pack, cfg, support_target):
    device = pack["primitive"].device
    n = int(pack["primitive"].numel())
    support_target = max(0, min(int(support_target), n))
    if support_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {"candidate_pool": 0}
    cell_id = pack["cell_id"].long()
    num_cells = int(cell_id.max().item()) + 1 if n > 0 else 1
    cell_min = min(int(cfg.get("cell_min", 2)), max(0, support_target // max(1, num_cells)))
    cell_max = max(cell_min + 1, int(cfg.get("cell_max", 12)))
    local_cap = max(1, int(cfg.get("local_cap", 4)))
    pool = _supportcore_goal_v2_candidate_pool(pack, cfg, support_target)
    pool_mask = torch.zeros(n, device=device, dtype=torch.bool)
    pool_mask[pool.long()] = True
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    cell_counts = torch.zeros(num_cells, device=device, dtype=torch.long)
    selected = []
    base_score = _supportcore_goal_v2_score(pack, cfg)
    for cell in range(num_cells):
        ids = torch.nonzero((cell_id == int(cell)) & pool_mask, as_tuple=False).view(-1)
        if ids.numel() == 0:
            ids = torch.nonzero(cell_id == int(cell), as_tuple=False).view(-1)
        if ids.numel() == 0:
            continue
        for pos in torch.argsort(base_score[ids].float(), descending=True)[: min(cell_min, int(ids.numel()))].tolist():
            idx = int(ids[int(pos)].item())
            if bool(selected_mask[idx].item()):
                continue
            selected.append(idx)
            selected_mask[idx] = True
            cell_counts[cell] += 1
            if len(selected) >= support_target:
                break
        if len(selected) >= support_target:
            break
    near_counts = torch.zeros(n, device=device, dtype=torch.float32)
    for idx in selected:
        neigh = pack["neighbor_idx"][idx][pack["neighbor_mask"][idx]].long()
        if neigh.numel() > 0:
            near_counts[neigh] += 1.0
    ordered = torch.argsort(base_score.float(), descending=True).detach().cpu().tolist()
    target_per_cell = max(1, support_target // max(1, num_cells))
    for pass_id in range(3):
        if len(selected) >= support_target:
            break
        for idx_val in ordered:
            if len(selected) >= support_target:
                break
            idx = int(idx_val)
            if bool(selected_mask[idx].item()):
                continue
            if pass_id == 0 and not bool(pool_mask[idx].item()):
                continue
            cell = int(cell_id[idx].item())
            if pass_id < 2 and int(cell_counts[cell].item()) >= int(cell_max):
                continue
            if pass_id == 0 and float(near_counts[idx].item()) > 0.0:
                continue
            if pass_id == 1 and float(near_counts[idx].item()) >= float(local_cap):
                continue
            if pass_id == 0 and int(cell_counts[cell].item()) > target_per_cell + 1 and len(selected) < support_target - num_cells:
                continue
            selected.append(idx)
            selected_mask[idx] = True
            cell_counts[cell] += 1
            neigh = pack["neighbor_idx"][idx][pack["neighbor_mask"][idx]].long()
            if neigh.numel() > 0:
                near_counts[neigh] += 1.0
    if len(selected) < support_target:
        fill_score = _supportcore_goal_v2_score(pack, cfg)
        for idx_val in torch.argsort(fill_score.float(), descending=True).tolist():
            if len(selected) >= support_target:
                break
            idx = int(idx_val)
            if not bool(selected_mask[idx].item()):
                selected.append(idx)
                selected_mask[idx] = True
    support = torch.tensor(selected[:support_target], device=device, dtype=torch.long)
    support = torch.unique(support.long(), sorted=True)
    if int(support.numel()) != support_target:
        support = _tag_v3_finalize_indices(support, support_target, base_score.float())
    diag = {
        "candidate_pool": int(pool.numel()),
        "cell_min": int(cell_counts.min().item()) if int(cell_counts.numel()) > 0 else 0,
        "cell_max": int(cell_counts.max().item()) if int(cell_counts.numel()) > 0 else 0,
    }
    return torch.sort(support.long()).values, diag


def _supportcore_goal_v2_tag_supplement_fast(image_token, image_attention, keep, rows, cols, support, tag_target, esp=1e-6):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention, rows, cols, esp=esp
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    )
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    tag_ids = []
    seen = set()
    tag128 = []
    tag128_target = min(128, n)

    for idx in object_ids.detach().cpu().tolist():
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        if len(tag128) < tag128_target:
            tag128.append(idx)
        if idx not in support_set and len(tag_ids) < tag_target:
            tag_ids.append(idx)
        if len(tag128) >= tag128_target and len(tag_ids) >= tag_target:
            break
    if len(tag128) < tag128_target or len(tag_ids) < tag_target:
        for idx in torch.argsort(tag_score.float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in seen:
                continue
            seen.add(idx)
            if len(tag128) < tag128_target:
                tag128.append(idx)
            if idx not in support_set and len(tag_ids) < tag_target:
                tag_ids.append(idx)
            if len(tag128) >= tag128_target and len(tag_ids) >= tag_target:
                break
    return torch.tensor(tag_ids[:tag_target], device=device, dtype=torch.long), {
        "object_score": object_score,
        "global_score": global_score,
        "tag_score": tag_score,
        "cell_id": cell_id,
        "tag128_set": set(tag128),
    }


def _supportcore_goal_v2_tag_supplement(image_token, image_attention, keep, rows, cols, support, tag_target, esp=1e-6):
    return _supportcore_goal_v2_tag_supplement_fast(
        image_token,
        image_attention,
        keep,
        rows,
        cols,
        support,
        tag_target,
        esp=esp,
    )


def _supportcore_goal_v2_tag_supplement_reference(image_token, image_attention, keep, rows, cols, support, tag_target, esp=1e-6):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    ranked, meta = _holocore_tagv3_ranked_candidates(image_token, image_attention, keep, rows, cols, esp=esp)
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    tag_ids = []
    used = set(support_set)
    for idx in ranked:
        idx = int(idx)
        if idx in used:
            continue
        tag_ids.append(idx)
        used.add(idx)
        if len(tag_ids) >= tag_target:
            break
    if len(tag_ids) < tag_target:
        for idx in torch.argsort(meta["tag_score"].float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            tag_ids.append(idx)
            used.add(idx)
            if len(tag_ids) >= tag_target:
                break
    return torch.tensor(tag_ids[:tag_target], device=device, dtype=torch.long), meta


def _relobj_tag_v3_supplement_fast(image_token, image_attention, keep, rows, cols, support, tag_target, esp=1e-6, tag_detail_scale=1.0):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    object_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score_parts(
        image_token.float(), image_attention, rows, cols, esp=esp, tag_detail_scale=tag_detail_scale
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    )
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    seen = set()
    tag_ids = []
    for idx in object_ids.detach().cpu().tolist():
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        if idx not in support_set:
            tag_ids.append(idx)
            if len(tag_ids) >= tag_target:
                return torch.tensor(tag_ids[:tag_target], device=device, dtype=torch.long), {}

    global_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    detail = local.float() * float(tag_detail_scale)
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * detail, esp=esp)
    for idx in torch.argsort(tag_score.float(), descending=True).detach().cpu().tolist():
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        if idx in support_set:
            continue
        tag_ids.append(idx)
        if len(tag_ids) >= tag_target:
            break
    return torch.tensor(tag_ids[:tag_target], device=device, dtype=torch.long), {"tag_score": tag_score}


def _relobj_tag_v3_supplement_masked(image_token, image_attention, keep, rows, cols, support, tag_target, esp=1e-6):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    object_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score_parts(
        image_token.float(), image_attention, rows, cols, esp=esp
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    ).long()
    support_mask = torch.zeros(n, device=device, dtype=torch.bool)
    support_ids = torch.as_tensor(support, device=device, dtype=torch.long).view(-1)
    support_ids = support_ids[(support_ids >= 0) & (support_ids < n)]
    if support_ids.numel() > 0:
        support_mask[support_ids] = True

    if object_ids.numel() > 0:
        object_valid = object_ids[~support_mask[object_ids]]
    else:
        object_valid = torch.empty(0, device=device, dtype=torch.long)
    if int(object_valid.numel()) >= tag_target:
        return object_valid[:tag_target].long(), {}

    seen_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if object_ids.numel() > 0:
        seen_mask[object_ids] = True
    global_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    order = torch.argsort(tag_score.float(), descending=True)
    fallback = order[(~seen_mask[order]) & (~support_mask[order])]
    if object_valid.numel() > 0:
        tag_ids = torch.cat([object_valid.long(), fallback.long()])[:tag_target]
    else:
        tag_ids = fallback.long()[:tag_target]
    return tag_ids.long(), {"tag_score": tag_score}


def _tag_v3_local_saliency_from_z(z, rows, cols, esp=1e-6):
    n = int(z.shape[0])
    device = z.device
    rows = int(rows)
    cols = int(cols)
    if rows <= 0 or cols <= 0 or rows * cols < n:
        rows, cols = _sota_grid_shape(n)
    neighbor_idx, neighbor_mask = _tag_v3_neighbor_table(rows, cols, device)
    neighbor_idx = neighbor_idx[:n].clamp(0, max(0, n - 1))
    neighbor_mask = neighbor_mask[:n]
    zn = z[neighbor_idx]
    cos = (z[:, None, :] * zn).sum(dim=-1)
    diff = (1.0 - cos).clamp_min(0.0).masked_fill(~neighbor_mask, 0.0)
    local = diff.sum(dim=-1) / neighbor_mask.float().sum(dim=-1).clamp_min(1.0)
    return _minmax(local, esp=esp), neighbor_idx, neighbor_mask


def _tag_v3_object_score_parts_shared(image_attention, norm_raw, z, rows, cols, esp=1e-6):
    attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
    norm = _minmax(norm_raw.float(), esp=esp)
    local, neighbor_idx, neighbor_mask = _tag_v3_local_saliency_from_z(z.float(), rows, cols, esp=esp)
    object_score = _minmax(0.60 * attn + 0.25 * norm + 0.15 * local, esp=esp)
    return object_score, attn, norm, local, neighbor_idx, neighbor_mask


def _relobj_tag_v3_supplement_shared_parts(
    image_token,
    image_attention,
    keep,
    rows,
    cols,
    support,
    tag_target,
    esp=1e-6,
    norm_raw=None,
    z=None,
):
    if norm_raw is None or z is None:
        return _relobj_tag_v3_supplement_masked(
            image_token,
            image_attention,
            keep,
            rows,
            cols,
            support,
            tag_target,
            esp=esp,
        )
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    object_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score_parts_shared(
        image_attention,
        norm_raw,
        z,
        rows,
        cols,
        esp=esp,
    )
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    ).long()
    support_mask = torch.zeros(n, device=device, dtype=torch.bool)
    support_ids = torch.as_tensor(support, device=device, dtype=torch.long).view(-1)
    support_ids = support_ids[(support_ids >= 0) & (support_ids < n)]
    if support_ids.numel() > 0:
        support_mask[support_ids] = True

    if object_ids.numel() > 0:
        object_valid = object_ids[~support_mask[object_ids]]
    else:
        object_valid = torch.empty(0, device=device, dtype=torch.long)
    if int(object_valid.numel()) >= tag_target:
        return object_valid[:tag_target].long(), {}

    seen_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if object_ids.numel() > 0:
        seen_mask[object_ids] = True
    global_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    order = torch.argsort(tag_score.float(), descending=True)
    fallback = order[(~seen_mask[order]) & (~support_mask[order])]
    if object_valid.numel() > 0:
        tag_ids = torch.cat([object_valid.long(), fallback.long()])[:tag_target]
    else:
        tag_ids = fallback.long()[:tag_target]
    return tag_ids.long(), {"tag_score": tag_score}


def _relobj_tag_v3_supplement_light_shared_parts(
    image_token,
    image_attention,
    keep,
    rows,
    cols,
    support,
    tag_target,
    esp=1e-6,
    norm_raw=None,
    z=None,
):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    if norm_raw is not None and z is not None:
        object_score, attn, norm, local, _neighbor_idx, _neighbor_mask = _tag_v3_object_score_parts_shared(
            image_attention,
            norm_raw,
            z,
            rows,
            cols,
            esp=esp,
        )
    else:
        object_score, attn, norm, local, _neighbor_idx, _neighbor_mask = _tag_v3_object_score_parts(
            image_token.float(),
            image_attention,
            rows,
            cols,
            esp=esp,
        )
    global_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)

    support_mask = torch.zeros(n, device=device, dtype=torch.bool)
    support_ids = torch.as_tensor(support, device=device, dtype=torch.long).view(-1)
    support_ids = support_ids[(support_ids >= 0) & (support_ids < n)]
    if support_ids.numel() > 0:
        support_mask[support_ids] = True
    order = torch.argsort(tag_score.float(), descending=True, stable=True)
    tag_ids = order[~support_mask[order]][:tag_target].long()
    return tag_ids, {"tag_score": tag_score}


def _relobj_tag_v3_supplement_scoreonly(
    image_token,
    image_attention,
    keep,
    rows,
    cols,
    support,
    tag_target,
    esp=1e-6,
):
    del keep, rows, cols
    device = image_token.device
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {}
    n = int(image_token.shape[0])
    attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
    norm = _minmax(image_token.float().norm(dim=-1), esp=esp)
    tag_score = _minmax(0.75 * attn + 0.25 * norm, esp=esp)
    support_mask = torch.zeros(n, device=device, dtype=torch.bool)
    support_ids = torch.as_tensor(support, device=device, dtype=torch.long).view(-1)
    support_ids = support_ids[(support_ids >= 0) & (support_ids < n)]
    if support_ids.numel() > 0:
        support_mask[support_ids] = True
    order = torch.argsort(tag_score.float(), descending=True, stable=True)
    tag_ids = order[~support_mask[order]][:tag_target].long()
    return tag_ids, {"tag_score": tag_score}


def _relobj_tag_v3_precompute_candidates(image_token, image_attention, keep, rows, cols, tag_target, esp=1e-6):
    device = image_token.device
    tag_target = max(0, int(tag_target))
    n = int(image_token.shape[0])
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention, rows, cols, esp=esp
    )
    del attn, norm
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    source_keep = max(1, min(int(keep), n))
    object_target = min(source_keep, max(1, _tag_v2_scaled(24, source_keep)))
    object_ids = _tag_v3_select_object_nms(
        object_score,
        torch.ones(n, device=device, dtype=torch.bool),
        cell_id,
        neighbor_idx,
        neighbor_mask,
        object_target,
        cell_cap=4,
        local_cap=2,
    )
    tag_score = _minmax(0.70 * global_score.float() + 0.30 * object_score.float() + 0.10 * local.float(), esp=esp)
    return {
        "object_ids": object_ids.long(),
        "tag_score": tag_score.float(),
        "tag_target": int(tag_target),
    }


def _relobj_tag_v3_select_from_precompute(precomputed, support, tag_target):
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        device = support.device if isinstance(support, torch.Tensor) else torch.device("cpu")
        return torch.empty(0, device=device, dtype=torch.long), {}
    object_ids = precomputed["object_ids"].long()
    tag_score = precomputed["tag_score"].float()
    device = tag_score.device
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    seen = set()
    tag_ids = []
    for idx in object_ids.detach().cpu().tolist():
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        if idx in support_set:
            continue
        tag_ids.append(idx)
        if len(tag_ids) >= tag_target:
            break
    if len(tag_ids) < tag_target:
        for idx in torch.argsort(tag_score.float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in seen:
                continue
            seen.add(idx)
            if idx in support_set:
                continue
            tag_ids.append(idx)
            if len(tag_ids) >= tag_target:
                break
    return torch.tensor(tag_ids[:tag_target], device=device, dtype=torch.long), {"tag_score": tag_score}


def _relobj_tag_v3_select_from_precompute_masked(precomputed, support, tag_target):
    tag_target = max(0, int(tag_target))
    if tag_target <= 0:
        device = support.device if isinstance(support, torch.Tensor) else torch.device("cpu")
        return torch.empty(0, device=device, dtype=torch.long), {}
    object_ids = precomputed["object_ids"].long()
    tag_score = precomputed["tag_score"].float()
    device = tag_score.device
    n = int(tag_score.numel())
    support_ids = torch.as_tensor(support, device=device, dtype=torch.long).view(-1)
    support_ids = support_ids[(support_ids >= 0) & (support_ids < n)]
    support_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if int(support_ids.numel()) > 0:
        support_mask[support_ids] = True

    seen_mask = torch.zeros(n, device=device, dtype=torch.bool)
    chosen = []
    if int(object_ids.numel()) > 0:
        object_ids = object_ids[(object_ids >= 0) & (object_ids < n)]
        for idx in object_ids.detach().cpu().tolist():
            idx = int(idx)
            if bool(seen_mask[idx].item()):
                continue
            seen_mask[idx] = True
            if bool(support_mask[idx].item()):
                continue
            chosen.append(idx)
            if len(chosen) >= tag_target:
                break
    if len(chosen) < tag_target:
        order = torch.argsort(tag_score.float(), descending=True)
        if chosen:
            chosen_tensor = torch.as_tensor(chosen, device=device, dtype=torch.long)
            seen_mask[chosen_tensor] = True
        fallback = order[(~seen_mask[order]) & (~support_mask[order])]
        need = tag_target - len(chosen)
        if int(fallback.numel()) > 0:
            chosen.extend(int(x) for x in fallback[:need].detach().cpu().tolist())
    return torch.tensor(chosen[:tag_target], device=device, dtype=torch.long), {"tag_score": tag_score}


def _supportcore_goal_v2_select(
    image_token,
    image_attention,
    num_patches,
    keep,
    supportcore_variant="supportcore_goal_v2_celladaptive112_tag16",
    esp=1e-6,
):
    del num_patches
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    cfg = _supportcore_goal_v2_variant_config(supportcore_variant, keep)
    rows, cols = _sota_grid_shape(n)
    pack = _supportcore_goal_v2_feature_pack(image_token.float(), image_attention.float(), rows, cols, esp=esp)
    k_support = max(0, min(int(cfg["support"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_support))
    support, support_diag = _supportcore_goal_v2_select_support(pack, cfg, k_support)
    tag_ids, tag_meta = _supportcore_goal_v2_tag_supplement(image_token, image_attention, keep, rows, cols, support, k_tag, esp=esp)
    support_set = {int(x) for x in support.detach().cpu().tolist()}
    tag_set = {int(x) for x in tag_ids.detach().cpu().tolist()}
    final_values = sorted(support_set | tag_set)
    used = set(final_values)
    if len(final_values) < keep:
        fill_score = _supportcore_goal_v2_score(pack, cfg)
        for idx in torch.argsort(fill_score.float(), descending=True).tolist():
            idx = int(idx)
            if idx in used:
                continue
            used.add(idx)
            final_values.append(idx)
            if len(final_values) >= keep:
                break
    final = torch.tensor(sorted(final_values[:keep]), device=device, dtype=torch.long)
    final_set = {int(x) for x in final.detach().cpu().tolist()}
    support_tensor = torch.tensor(sorted(support_set), device=device, dtype=torch.long)
    final_counts = torch.bincount(pack["cell_id"][final].long(), minlength=16).float() if int(final.numel()) > 0 else torch.zeros(16, device=device)
    support_counts = torch.bincount(pack["cell_id"][support_tensor].long(), minlength=16).float() if int(support_tensor.numel()) > 0 else torch.zeros(16, device=device)
    diag = {
        "selector_mode": "supportcore_goal_v2",
        "method_name": str(cfg["method"]),
        "support_family": str(cfg["family"]),
        "K_total": int(keep),
        "K_support": int(k_support),
        "K_tag": int(k_tag),
        "support_actual": int(len(support_set & final_set)),
        "tag_actual": int(len(tag_set & final_set)),
        "final_tokens": int(final.numel()),
        "duplicate_count": int(k_support + len(tag_set) - len(support_set | tag_set)),
        "support_drop_count": int(len(support_set - final_set)),
        "fallback_reason": "none",
        "fallback_count": 0,
        "candidate_pool": int(support_diag.get("candidate_pool", 0)),
        "support_active_cells_4x4": int((support_counts > 0).sum().item()),
        "final_active_cells_4x4": int((final_counts > 0).sum().item()),
        "support_cell_min": int(support_counts[support_counts > 0].min().item()) if bool((support_counts > 0).any().item()) else 0,
        "support_cell_max": int(support_counts.max().item()) if int(support_counts.numel()) > 0 else 0,
        "final_cell_min": int(final_counts[final_counts > 0].min().item()) if bool((final_counts > 0).any().item()) else 0,
        "final_cell_max": int(final_counts.max().item()) if int(final_counts.numel()) > 0 else 0,
        "support_micro_cluster": _supportcore_micro_cluster_rate(sorted(support_set), pack["neighbor_idx"], pack["neighbor_mask"]),
        "support_near_neighbor_rate": _globalcore_near_neighbor_rate(sorted(support_set), pack["neighbor_idx"], pack["neighbor_mask"]),
        "mean_attention_support": _tag_v2_tensor_mean(pack["attn"], support_tensor),
        "mean_local_support": _tag_v2_tensor_mean(pack["local"], support_tensor),
        "mean_persistence_support": _tag_v2_tensor_mean(pack["persistence"], support_tensor),
        "mean_relation_support": _tag_v2_tensor_mean(pack["relation"], support_tensor),
        "tag_supp_source": "tag_v3_obj24_g96_fill8",
        "overlap_supp_with_tag128": float(len(tag_set & tag_meta.get("tag128_set", set())) / max(1, len(tag_set))) if tag_meta else 0.0,
        "support_indices": sorted(support_set),
        "tag_indices": sorted(tag_set),
    }
    return final.long(), diag


def _supportcore_goal_v2_log(diag):
    print(
        "[SUPPORTCORE-GOAL-V2] "
        "selector_mode=supportcore_goal_v2 "
        f"method_name={diag.get('method_name', 'supportcore_goal_v2_celladaptive112_tag16')} "
        f"support_family={diag.get('support_family', 'celladaptive')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_support={int(diag.get('K_support', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"support_actual={int(diag.get('support_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"duplicate_count={int(diag.get('duplicate_count', 0))} "
        f"support_drop_count={int(diag.get('support_drop_count', 0))} "
        f"candidate_pool={int(diag.get('candidate_pool', 0))} "
        f"support_active_cells_4x4={int(diag.get('support_active_cells_4x4', 0))} "
        f"support_micro_cluster={float(diag.get('support_micro_cluster', 0.0)):.4f} "
        f"support_near_neighbor_rate={float(diag.get('support_near_neighbor_rate', 0.0)):.4f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def _supportcore_goal_v2_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    supportcore_variant="supportcore_goal_v2_celladaptive112_tag16",
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(supportcore_variant or "supportcore_goal_v2_celladaptive112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "supportcore_goal_v2",
            "method_name": variant,
            "support_family": _supportcore_goal_v2_variant_config(variant, int(selected.numel())).get("family", "celladaptive"),
            "K_total": int(selected.numel()),
            "K_support": int(selected.numel()),
            "K_tag": 0,
            "support_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": 0,
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "candidate_pool": 0,
            "support_active_cells_4x4": 0,
            "support_micro_cluster": 0.0,
            "support_near_neighbor_rate": 0.0,
            "support_indices": selected.detach().cpu().tolist(),
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("supportcore_goal_v2", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        _supportcore_goal_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        selected, diag = _supportcore_goal_v2_select(
            image_token.float(),
            image_attention.float(),
            num_patches,
            keep,
            supportcore_variant=variant,
            esp=esp,
        )
        diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
        _sota_log("supportcore_goal_v2", keep, selected, image_attention.float(), diag.get("support_actual", 0), started, diag.get("fallback_reason", "none"))
        _supportcore_goal_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _tag_v3_finalize_indices(None, keep, image_attention.float())
        cfg = _supportcore_goal_v2_variant_config(variant, keep)
        diag = {
            "selector_mode": "supportcore_goal_v2",
            "method_name": variant,
            "support_family": str(cfg.get("family", "celladaptive")),
            "K_total": int(keep),
            "K_support": int(cfg.get("support", 0)),
            "K_tag": int(cfg.get("tag", 0)),
            "support_actual": 0,
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": int(cfg.get("support", 0)),
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": int(selected.numel()),
            "candidate_pool": 0,
            "support_active_cells_4x4": 0,
            "support_micro_cluster": 0.0,
            "support_near_neighbor_rate": 0.0,
            "support_indices": [],
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("supportcore_goal_v2", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _supportcore_goal_v2_log(diag)
        return (selected, diag) if return_diagnostics else selected


_R2C_TAG_ALIASES = {
    "r2c_tag",
    "r2c_di_r192_s112_tag16",
    "r2c_di_r224_s112_tag16",
    "r2c_di_r256_s112_tag16",
    "r2c_tail_r192_s112_tag16",
    "r2c_tail_r224_s112_tag16",
    "r2c_tail_r256_s112_tag16",
    "r2c_tail_r300_s112_tag16",
    "r2c_quota_r192_s112_tag16",
    "r2c_quota_r224_s112_tag16",
    "r2c_quota_r256_s112_tag16",
    "r2c_hybrid_r192_s112_tag16",
    "r2c_hybrid_r224_s112_tag16",
    "r2c_hybrid_r256_s112_tag16",
    "r2c_hybrid_r300_s112_tag16",
    "r2c_hybrid_log_r256_s112_tag16",
    "r2c_hybrid_zscore_r256_s112_tag16",
    "r2c_hybrid_quantile_r256_s112_tag16",
    "r2c_hybrid_proj_r256_s112_tag16",
}


def _r2c_tag_variant_config(variant, keep, token_count=None):
    name = str(variant or "r2c_hybrid_r256_s112_tag16").lower()
    if name == "r2c_tag":
        name = "r2c_hybrid_r256_s112_tag16"
    match = re.match(
        r"^r2c_(?P<family>di|tail|quota|hybrid)(?:_(?P<debias>ratio|log|zscore|quantile|proj))?_r(?P<reservoir>\d+)_s(?P<support>\d+)_tag(?P<tag>\d+)$",
        name,
    )
    if not match:
        name = "r2c_hybrid_r256_s112_tag16"
        match = re.match(
            r"^r2c_(?P<family>di|tail|quota|hybrid)(?:_(?P<debias>ratio|log|zscore|quantile|proj))?_r(?P<reservoir>\d+)_s(?P<support>\d+)_tag(?P<tag>\d+)$",
            name,
        )
    keep = int(keep)
    requested_reservoir = int(match.group("reservoir"))
    max_tokens = int(token_count) if token_count is not None else max(keep, requested_reservoir)
    family = match.group("family")
    cfg = {
        "method": name,
        "family": family,
        "debias_mode": match.group("debias") or ("log" if family == "hybrid" else "ratio"),
        "reservoir": min(max_tokens, requested_reservoir),
        "support": min(keep, int(match.group("support"))) if keep > 0 else int(match.group("support")),
        "tag": int(match.group("tag")),
        "tau_R": 0.70,
        "tau_S": 0.75,
        "support_slack": 1,
    }
    if family == "di":
        cfg.update(
            {
                "res_weights": {"D": 0.70, "L": 0.20, "cell": 0.10, "dup": 0.05},
                "core_weights": {"D": 0.65, "L": 0.20, "tail": 0.00, "quota": 0.10, "mild": 0.05, "redundancy": 0.10, "over": 0.10},
            }
        )
    elif family == "tail":
        cfg.update(
            {
                "res_weights": {"D": 0.60, "L": 0.25, "cell": 0.10, "dup": 0.05},
                "core_weights": {"D": 0.42, "L": 0.18, "tail": 0.30, "quota": 0.10, "mild": 0.05, "redundancy": 0.10, "over": 0.10},
            }
        )
    elif family == "quota":
        cfg.update(
            {
                "res_weights": {"D": 0.60, "L": 0.25, "cell": 0.10, "dup": 0.05},
                "core_weights": {"D": 0.45, "L": 0.20, "tail": 0.10, "quota": 0.20, "mild": 0.05, "redundancy": 0.10, "over": 0.10},
                "support_slack": 0,
            }
        )
    else:
        cfg.update(
            {
                "res_weights": {"D": 0.60, "L": 0.25, "cell": 0.10, "dup": 0.05},
                "core_weights": {"D": 0.45, "L": 0.20, "tail": 0.20, "quota": 0.10, "mild": 0.05, "redundancy": 0.10, "over": 0.10},
            }
        )
    cfg["support"] = max(0, min(int(cfg["support"]), keep))
    cfg["tag"] = max(0, min(int(cfg["tag"]), max(0, keep - int(cfg["support"]))))
    cfg["reservoir"] = max(int(cfg["support"]), min(int(cfg["reservoir"]), max_tokens))
    return cfg


def _r2c_rank_norm(values):
    n = int(values.numel())
    if n <= 1:
        return torch.zeros_like(values.float())
    order = torch.argsort(values.float(), descending=False)
    rank = torch.empty(n, device=values.device, dtype=torch.float32)
    rank[order] = torch.arange(n, device=values.device, dtype=torch.float32)
    return rank / max(1.0, float(n - 1))


def _r2c_group_mean(values, group_id, group_count):
    group_count = max(1, int(group_count))
    sums = torch.zeros(group_count, device=values.device, dtype=torch.float32)
    counts = torch.zeros(group_count, device=values.device, dtype=torch.float32)
    sums.scatter_add_(0, group_id.long().clamp(0, group_count - 1), values.float())
    counts.scatter_add_(0, group_id.long().clamp(0, group_count - 1), torch.ones_like(values.float()))
    return sums / counts.clamp_min(1.0)


def _r2c_robust_norm(values, esp=1e-6):
    values = values.float()
    if int(values.numel()) <= 1:
        return torch.zeros_like(values)
    try:
        lo = torch.quantile(values, 0.02)
        hi = torch.quantile(values, 0.98)
    except Exception:
        lo = values.min()
        hi = values.max()
    return ((values - lo) / (hi - lo + float(esp))).clamp(0.0, 1.0)


def _r2c_debiased_importance(attn, row, col, cell_id, rows, cols, mode="log", esp=1e-6):
    attn = attn.float().clamp_min(float(esp))
    row_mean = _r2c_group_mean(attn, row.long(), max(1, int(rows)))
    col_mean = _r2c_group_mean(attn, col.long(), max(1, int(cols)))
    num_cells = int(cell_id.max().item()) + 1 if int(cell_id.numel()) > 0 else 1
    cell_mean = _r2c_group_mean(attn, cell_id.long(), num_cells)
    bias = (0.40 * row_mean[row.long()] + 0.40 * col_mean[col.long()] + 0.20 * cell_mean[cell_id.long()]).clamp_min(float(esp))
    mode = str(mode or "log").lower()
    if mode == "ratio":
        raw = attn / bias
    elif mode == "zscore":
        residual = attn - bias
        row_res = residual - _r2c_group_mean(residual, row.long(), max(1, int(rows)))[row.long()]
        raw = row_res / row_res.std(unbiased=False).clamp_min(float(esp))
    elif mode == "quantile":
        raw = _r2c_rank_norm(attn / bias)
    elif mode == "proj":
        raw = attn - bias
    else:
        raw = torch.log(attn + float(esp)) - torch.log(bias + float(esp))
    return _r2c_robust_norm(raw, esp=esp)


def _r2c_exact_quota(cell_scores, budget, min_q, max_q, tau=0.75):
    device = cell_scores.device
    c = int(cell_scores.numel())
    budget = max(0, int(budget))
    if c <= 0 or budget <= 0:
        return torch.zeros(c, device=device, dtype=torch.long)
    min_q = max(0, min(int(min_q), budget // max(1, c)))
    max_q = max(min_q, int(max_q))
    probs = torch.softmax(cell_scores.float() / max(float(tau), 1e-3), dim=0)
    raw = (probs * float(budget)).clamp(float(min_q), float(max_q))
    quota = torch.floor(raw).long()
    frac = raw - quota.float()
    while int(quota.sum().item()) < budget:
        room = quota < int(max_q)
        if not bool(room.any().item()):
            break
        score = torch.where(room, frac, torch.full_like(frac, float("-inf")))
        idx = int(torch.argmax(score).item())
        quota[idx] += 1
        frac[idx] = 0.0
    while int(quota.sum().item()) > budget:
        room = quota > int(min_q)
        if not bool(room.any().item()):
            break
        score = torch.where(room, frac, torch.full_like(frac, float("inf")))
        idx = int(torch.argmin(score).item())
        quota[idx] -= 1
        frac[idx] = 1.0
    if int(quota.sum().item()) != budget:
        quota.zero_()
        order = torch.argsort(cell_scores.float(), descending=True)
        for pos in range(budget):
            quota[int(order[pos % c].item())] += 1
    return quota.long()


def _r2c_cell_scores(D, L, cell_id, cell_count, esp=1e-6):
    token_score = _minmax(0.65 * D.float() + 0.35 * L.float(), esp=esp)
    scores = torch.zeros(cell_count, device=D.device, dtype=torch.float32)
    for cell in range(cell_count):
        ids = torch.nonzero(cell_id.long() == int(cell), as_tuple=False).view(-1)
        if int(ids.numel()) <= 0:
            continue
        k = min(4, int(ids.numel()))
        top_h = torch.topk(token_score[ids].float(), k=k).values.mean()
        top_l = torch.topk(L[ids].float(), k=k).values.mean()
        scores[cell] = top_h + 0.20 * top_l
    return _minmax(scores, esp=esp), token_score


def _r2c_select_by_quota(score, cell_id, quota, selected_mask=None, candidate_mask=None):
    device = score.device
    n = int(score.numel())
    if selected_mask is None:
        selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    if candidate_mask is None:
        candidate_mask = torch.ones(n, device=device, dtype=torch.bool)
    chosen = []
    used = selected_mask.clone()
    for cell in range(int(quota.numel())):
        need = int(quota[cell].item())
        if need <= 0:
            continue
        ids = torch.nonzero((cell_id.long() == int(cell)) & candidate_mask.bool() & ~used.bool(), as_tuple=False).view(-1)
        if int(ids.numel()) <= 0:
            continue
        take = min(need, int(ids.numel()))
        local = ids[torch.argsort(score[ids].float(), descending=True)[:take]]
        for idx in local.detach().cpu().tolist():
            idx = int(idx)
            if not bool(used[idx].item()):
                chosen.append(idx)
                used[idx] = True
    return torch.tensor(chosen, device=device, dtype=torch.long)


def _r2c_repair_to_target(selected, target, score, candidate_mask=None):
    device = score.device
    n = int(score.numel())
    target = max(0, min(int(target), n))
    selected = torch.as_tensor(selected, device=device, dtype=torch.long).view(-1)
    selected = selected[(selected >= 0) & (selected < n)]
    selected = torch.unique(selected, sorted=True) if int(selected.numel()) > 0 else selected
    if int(selected.numel()) > target:
        selected = selected[torch.argsort(score[selected].float(), descending=True)[:target]]
        return torch.sort(selected.long()).values
    if int(selected.numel()) < target:
        used = torch.zeros(n, device=device, dtype=torch.bool)
        if int(selected.numel()) > 0:
            used[selected.long()] = True
        valid = ~used
        if candidate_mask is not None:
            valid = valid & candidate_mask.bool()
        fill = _tag_v2_top_unselected(score.float(), ~valid, target - int(selected.numel()))
        if int(fill.numel()) > 0:
            selected = torch.cat([selected.long(), fill.long()])
            selected = torch.unique(selected, sorted=True)
    if int(selected.numel()) != target:
        selected = _tag_v3_finalize_indices(selected, target, score.float())
    return torch.sort(selected.long()).values


def _r2c_feature_pack(image_token, image_attention, rows, cols, debias_mode="log", esp=1e-6):
    device = image_token.device
    n = int(image_token.shape[0])
    object_score, global_score, attn, norm, local, neighbor_idx, neighbor_mask = _tag_v3_object_score(
        image_token.float(), image_attention.float(), rows, cols, esp=esp
    )
    ids = torch.arange(n, device=device, dtype=torch.long)
    row = ids // max(1, int(cols))
    col = ids % max(1, int(cols))
    cell_id = _tag_v2_cell_ids(n, rows, cols, coarse_grid=4, device=device)
    cell_count = int(cell_id.max().item()) + 1 if n > 0 else 16
    D = _r2c_debiased_importance(attn.float(), row, col, cell_id, rows, cols, mode=debias_mode, esp=esp)
    L = local.float()
    cell_scores, hybrid_score = _r2c_cell_scores(D, L, cell_id, cell_count, esp=esp)
    neighbor_count_proxy = (neighbor_mask.float() * (1.0 - L[:, None]).clamp(0.0, 1.0)).mean(dim=-1)
    return {
        "D": D.float(),
        "L": L.float(),
        "attn": attn.float(),
        "norm": norm.float(),
        "object": object_score.float(),
        "global": global_score.float(),
        "hybrid": hybrid_score.float(),
        "cell_scores": cell_scores.float(),
        "cell_id": cell_id.long(),
        "cell_count": cell_count,
        "row": row.long(),
        "col": col.long(),
        "neighbor_idx": neighbor_idx.long(),
        "neighbor_mask": neighbor_mask.bool(),
        "local_dup_proxy": _minmax(neighbor_count_proxy.float(), esp=esp),
    }


def _r2c_reservoir_select(pack, cfg, k_reservoir, esp=1e-6):
    weights = cfg.get("res_weights", {})
    score = _minmax(
        float(weights.get("D", 0.60)) * pack["D"]
        + float(weights.get("L", 0.25)) * pack["L"]
        + float(weights.get("cell", 0.10)) * pack["cell_scores"][pack["cell_id"]]
        - float(weights.get("dup", 0.05)) * pack["local_dup_proxy"],
        esp=esp,
    )
    cell_count = int(pack["cell_count"])
    min_q = max(2, int(k_reservoir) // max(1, cell_count * 3))
    max_q = int(math.ceil(float(k_reservoir) / max(1.0, float(cell_count)) * 2.0))
    quota = _r2c_exact_quota(pack["cell_scores"], k_reservoir, min_q, max_q, tau=float(cfg.get("tau_R", 0.70)))
    selected = _r2c_select_by_quota(score, pack["cell_id"], quota)
    selected = _r2c_repair_to_target(selected, k_reservoir, score)
    return selected.long(), score.float(), quota.long()


def _r2c_core_select(pack, cfg, reservoir, reservoir_score, k_support, esp=1e-6):
    device = pack["D"].device
    n = int(pack["D"].numel())
    k_support = max(0, min(int(k_support), int(reservoir.numel())))
    if k_support <= 0:
        return torch.empty(0, device=device, dtype=torch.long), {
            "safe_actual": 0,
            "tail_candidate_count": 0,
            "support_tail_ratio": 0.0,
            "support_quota": torch.zeros(int(pack["cell_count"]), device=device, dtype=torch.long),
            "tail_support": torch.zeros(n, device=device),
        }
    safe_score = _minmax(0.70 * pack["D"] + 0.30 * pack["L"], esp=esp)
    cell_count = int(pack["cell_count"])
    qS = _r2c_exact_quota(pack["cell_scores"], k_support, 2, 12, tau=float(cfg.get("tau_S", 0.75)))
    reservoir_mask = torch.zeros(n, device=device, dtype=torch.bool)
    reservoir_mask[reservoir.long()] = True
    safe = _r2c_select_by_quota(safe_score, pack["cell_id"], qS, candidate_mask=reservoir_mask)
    safe = _r2c_repair_to_target(safe, k_support, safe_score, candidate_mask=reservoir_mask)
    safe_mask = torch.zeros(n, device=device, dtype=torch.bool)
    safe_mask[safe.long()] = True
    safe_counts = torch.bincount(pack["cell_id"][safe.long()].long(), minlength=cell_count).float() if int(safe.numel()) > 0 else torch.zeros(cell_count, device=device)
    cell_need = (1.0 - safe_counts / qS.float().clamp_min(1.0)).clamp(0.0, 1.0)
    tail_mask = reservoir_mask & ~safe_mask
    tail_support = torch.zeros(n, device=device, dtype=torch.float32)
    tail_support[tail_mask] = (pack["D"][tail_mask] * pack["L"][tail_mask] * cell_need[pack["cell_id"][tail_mask].long()]).float()
    tail_support = _minmax(tail_support, esp=esp)
    weights = cfg.get("core_weights", {})
    base_score = _minmax(
        float(weights.get("D", 0.45)) * pack["D"]
        + float(weights.get("L", 0.20)) * pack["L"]
        + float(weights.get("tail", 0.20)) * tail_support
        + 0.05 * reservoir_score.float(),
        esp=esp,
    )
    selected = []
    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    cell_counts = torch.zeros(cell_count, device=device, dtype=torch.long)
    slack = int(cfg.get("support_slack", 1))
    for _step in range(k_support):
        under = (1.0 - cell_counts.float() / qS.float().clamp_min(1.0)).clamp(0.0, 1.0)
        neigh_count = _supportcore_neighbor_selected_count(selected_mask, pack["neighbor_idx"], pack["neighbor_mask"])
        mild = ((neigh_count > 0) & (neigh_count <= 3)).float()
        touch = (neigh_count > 0).float()
        over = ((neigh_count.float() - 3.0).clamp_min(0.0) / 3.0).float()
        score = (
            base_score.float()
            + float(weights.get("quota", 0.10)) * under[pack["cell_id"].long()]
            + float(weights.get("mild", 0.05)) * mild
            - float(weights.get("touch", 0.28)) * touch
            - float(weights.get("redundancy", 0.10)) * (neigh_count.float() / 8.0).clamp(0.0, 1.0)
            - float(weights.get("over", 0.10)) * over
        )
        invalid = (~reservoir_mask) | selected_mask
        cell_full = cell_counts[pack["cell_id"].long()] >= (qS[pack["cell_id"].long()] + int(slack))
        if _step < max(1, k_support - cell_count):
            invalid = invalid | cell_full
        score = torch.where(invalid, torch.full_like(score, float("-inf")), score)
        if int(torch.isfinite(score).sum().item()) <= 0:
            score = torch.where((reservoir_mask & ~selected_mask), base_score, torch.full_like(base_score, float("-inf")))
        idx = int(torch.argmax(score).item())
        if not math.isfinite(float(score[idx].item())):
            break
        selected.append(idx)
        selected_mask[idx] = True
        cell_counts[int(pack["cell_id"][idx].item())] += 1
    support = torch.tensor(selected, device=device, dtype=torch.long)
    support = _r2c_repair_to_target(support, k_support, base_score, candidate_mask=reservoir_mask)
    support_set = set(int(x) for x in support.detach().cpu().tolist())
    tail_set = set(int(x) for x in torch.nonzero(tail_mask, as_tuple=False).view(-1).detach().cpu().tolist())
    return support.long(), {
        "safe_actual": int(safe.numel()),
        "tail_candidate_count": int(tail_mask.sum().item()),
        "support_tail_ratio": float(len(support_set & tail_set) / max(1, len(support_set))),
        "support_quota": qS.long(),
        "tail_support": tail_support.float(),
        "core_score": base_score.float(),
    }


def _r2c_tag_select(
    image_token,
    image_attention,
    num_patches,
    keep,
    r2c_variant="r2c_hybrid_r256_s112_tag16",
    esp=1e-6,
):
    del num_patches
    device = image_token.device
    n = int(image_token.shape[0])
    keep = max(0, min(int(keep), n))
    cfg = _r2c_tag_variant_config(r2c_variant, keep, token_count=n)
    rows, cols = _sota_grid_shape(n)
    pack = _r2c_feature_pack(image_token.float(), image_attention.float(), rows, cols, debias_mode=cfg.get("debias_mode", "log"), esp=esp)
    k_reservoir = max(int(cfg["support"]), min(int(cfg["reservoir"]), n))
    k_support = max(0, min(int(cfg["support"]), keep))
    k_tag = max(0, min(int(cfg["tag"]), keep - k_support))
    reservoir, reservoir_score, qR = _r2c_reservoir_select(pack, cfg, k_reservoir, esp=esp)
    support, core_diag = _r2c_core_select(pack, cfg, reservoir, reservoir_score, k_support, esp=esp)
    tag_ids, tag_meta = _supportcore_goal_v2_tag_supplement(image_token, image_attention, keep, rows, cols, support, k_tag, esp=esp)
    support_set = set(int(x) for x in support.detach().cpu().tolist())
    tag_set = set(int(x) for x in tag_ids.detach().cpu().tolist())
    final_values = sorted(support_set | tag_set)
    used = set(final_values)
    if len(final_values) < keep:
        fill_score = _minmax(0.50 * pack["D"] + 0.30 * pack["L"] + 0.20 * reservoir_score, esp=esp)
        for idx in torch.argsort(fill_score.float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if idx in used:
                continue
            used.add(idx)
            final_values.append(idx)
            if len(final_values) >= keep:
                break
    final = torch.tensor(sorted(final_values[:keep]), device=device, dtype=torch.long)
    final = _r2c_repair_to_target(final, keep, _minmax(0.50 * pack["D"] + 0.30 * pack["L"] + 0.20 * reservoir_score, esp=esp))
    final_set = set(int(x) for x in final.detach().cpu().tolist())
    support_tensor = torch.tensor(sorted(support_set), device=device, dtype=torch.long)
    final_counts = torch.bincount(pack["cell_id"][final.long()].long(), minlength=int(pack["cell_count"])).float() if int(final.numel()) > 0 else torch.zeros(int(pack["cell_count"]), device=device)
    support_counts = torch.bincount(pack["cell_id"][support_tensor.long()].long(), minlength=int(pack["cell_count"])).float() if int(support_tensor.numel()) > 0 else torch.zeros(int(pack["cell_count"]), device=device)
    reservoir_set = set(int(x) for x in reservoir.detach().cpu().tolist())
    diag = {
        "selector_mode": "r2c_tag",
        "method_name": str(cfg["method"]),
        "r2c_family": str(cfg["family"]),
        "debias_mode": str(cfg.get("debias_mode", "log")),
        "K_total": int(keep),
        "K_R": int(k_reservoir),
        "K_support": int(k_support),
        "K_tag": int(k_tag),
        "reservoir_actual": int(len(reservoir_set)),
        "support_actual": int(len(support_set & final_set)),
        "tag_actual": int(len(tag_set & final_set)),
        "final_tokens": int(final.numel()),
        "duplicate_count": int(k_support + len(tag_set) - len(support_set | tag_set)),
        "support_drop_count": int(len(support_set - final_set)),
        "fallback_reason": "none",
        "fallback_count": 0,
        "active_cells_4x4": int((final_counts > 0).sum().item()),
        "support_active_cells_4x4": int((support_counts > 0).sum().item()),
        "support_cell_min": int(support_counts[support_counts > 0].min().item()) if bool((support_counts > 0).any().item()) else 0,
        "support_cell_max": int(support_counts.max().item()) if int(support_counts.numel()) > 0 else 0,
        "final_cell_min": int(final_counts[final_counts > 0].min().item()) if bool((final_counts > 0).any().item()) else 0,
        "final_cell_max": int(final_counts.max().item()) if int(final_counts.numel()) > 0 else 0,
        "reservoir_tail_ratio": float(max(0, int(reservoir.numel()) - int(core_diag.get("safe_actual", 0))) / max(1, int(reservoir.numel()))),
        "support_tail_ratio": float(core_diag.get("support_tail_ratio", 0.0)),
        "tail_candidate_count": int(core_diag.get("tail_candidate_count", 0)),
        "mean_D_support": _tag_v2_tensor_mean(pack["D"], support_tensor),
        "mean_L_support": _tag_v2_tensor_mean(pack["L"], support_tensor),
        "mean_tail_support": _tag_v2_tensor_mean(core_diag.get("tail_support", torch.zeros_like(pack["D"])), support_tensor),
        "mean_D_final": _tag_v2_tensor_mean(pack["D"], final),
        "mean_L_final": _tag_v2_tensor_mean(pack["L"], final),
        "support_micro_cluster": _supportcore_micro_cluster_rate(sorted(support_set), pack["neighbor_idx"], pack["neighbor_mask"]),
        "near_neighbor_rate": _globalcore_near_neighbor_rate(sorted(final_set), pack["neighbor_idx"], pack["neighbor_mask"]),
        "tag_supp_source": "tag_v3_obj24_g96_fill8",
        "overlap_tag_with_tag128": float(len(tag_set & tag_meta.get("tag128_set", set())) / max(1, len(tag_set))) if tag_meta else 0.0,
        "reservoir_quota_min": int(qR.min().item()) if int(qR.numel()) > 0 else 0,
        "reservoir_quota_max": int(qR.max().item()) if int(qR.numel()) > 0 else 0,
        "support_quota_min": int(core_diag.get("support_quota", torch.zeros(1, device=device)).min().item()),
        "support_quota_max": int(core_diag.get("support_quota", torch.zeros(1, device=device)).max().item()),
        "reservoir_indices": sorted(reservoir_set),
        "support_indices": sorted(support_set),
        "tag_indices": sorted(tag_set),
    }
    return final.long(), diag


def _r2c_tag_log(diag):
    print(
        "[R2C-TAG] "
        "selector_mode=r2c_tag "
        f"method_name={diag.get('method_name', 'r2c_hybrid_r256_s112_tag16')} "
        f"family={diag.get('r2c_family', 'hybrid')} "
        f"debias_mode={diag.get('debias_mode', 'log')} "
        f"K_total={int(diag.get('K_total', 0))} "
        f"K_R={int(diag.get('K_R', 0))} "
        f"K_support={int(diag.get('K_support', 0))} "
        f"K_tag={int(diag.get('K_tag', 0))} "
        f"reservoir_actual={int(diag.get('reservoir_actual', 0))} "
        f"support_actual={int(diag.get('support_actual', 0))} "
        f"tag_actual={int(diag.get('tag_actual', 0))} "
        f"final_tokens={int(diag.get('final_tokens', 0))} "
        f"active_cells_4x4={int(diag.get('active_cells_4x4', 0))} "
        f"support_micro_cluster={float(diag.get('support_micro_cluster', 0.0)):.4f} "
        f"reservoir_tail_ratio={float(diag.get('reservoir_tail_ratio', 0.0)):.4f} "
        f"support_tail_ratio={float(diag.get('support_tail_ratio', 0.0)):.4f} "
        f"mean_D_support={float(diag.get('mean_D_support', 0.0)):.4f} "
        f"mean_L_support={float(diag.get('mean_L_support', 0.0)):.4f} "
        f"fallback_reason={diag.get('fallback_reason', 'none')} "
        f"fallback_count={int(diag.get('fallback_count', 0))} "
        f"selector_ms={float(diag.get('selector_ms', 0.0)):.3f}",
        flush=True,
    )


def _r2c_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    r2c_variant="r2c_hybrid_r256_s112_tag16",
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(r2c_variant or "r2c_hybrid_r256_s112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        cfg = _r2c_tag_variant_config(variant, int(selected.numel()), token_count=n)
        diag = {
            "selector_mode": "r2c_tag",
            "method_name": variant,
            "r2c_family": cfg.get("family", "hybrid"),
            "debias_mode": cfg.get("debias_mode", "log"),
            "K_total": int(selected.numel()),
            "K_R": int(selected.numel()),
            "K_support": int(selected.numel()),
            "K_tag": 0,
            "reservoir_actual": int(selected.numel()),
            "support_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": 0,
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "active_cells_4x4": 0,
            "support_micro_cluster": 0.0,
            "reservoir_tail_ratio": 0.0,
            "support_tail_ratio": 0.0,
            "reservoir_indices": selected.detach().cpu().tolist(),
            "support_indices": selected.detach().cpu().tolist(),
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("r2c_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        _r2c_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    try:
        selected, diag = _r2c_tag_select(
            image_token.float(),
            image_attention.float(),
            num_patches,
            keep,
            r2c_variant=variant,
            esp=esp,
        )
        diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
        _sota_log("r2c_tag", keep, selected, image_attention.float(), diag.get("support_actual", 0), started, diag.get("fallback_reason", "none"))
        _r2c_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected
    except Exception as exc:
        selected = _tag_v3_finalize_indices(None, keep, image_attention.float())
        cfg = _r2c_tag_variant_config(variant, keep, token_count=n)
        diag = {
            "selector_mode": "r2c_tag",
            "method_name": variant,
            "r2c_family": str(cfg.get("family", "hybrid")),
            "debias_mode": str(cfg.get("debias_mode", "log")),
            "K_total": int(keep),
            "K_R": int(cfg.get("reservoir", 0)),
            "K_support": int(cfg.get("support", 0)),
            "K_tag": int(cfg.get("tag", 0)),
            "reservoir_actual": 0,
            "support_actual": 0,
            "tag_actual": 0,
            "final_tokens": int(selected.numel()),
            "duplicate_count": 0,
            "support_drop_count": int(cfg.get("support", 0)),
            "fallback_reason": exc.__class__.__name__,
            "fallback_count": int(selected.numel()),
            "active_cells_4x4": 0,
            "support_micro_cluster": 0.0,
            "reservoir_tail_ratio": 0.0,
            "support_tail_ratio": 0.0,
            "reservoir_indices": [],
            "support_indices": [],
            "tag_indices": [],
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("r2c_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _r2c_tag_log(diag)
        return (selected, diag) if return_diagnostics else selected


_PRF_TAG_ALIASES = {
    "prf_debiasonly_core112_tag16",
    "prf_nodeprior_lam005_core112_tag16",
    "prf_nodeprior_lam010_core112_tag16",
    "prf_nodeprior_lam020_core112_tag16",
    "prf_quotaprior_lam010_core112_tag16",
    "prf_flow_lam010_a05_b025_core112_tag16",
    "prf_full_core112_tag16",
}


_RELRES_TAG_ALIASES = {
    "static_relres_node_lam005_core112_tag16",
    "static_relres_node_lam010_core112_tag16",
    "static_relres_node_lam020_core112_tag16",
    "static_relres_quota_lam010_core112_tag16",
    "static_relres_signed_quota_lam010_core112_tag16",
    "static_absrelres_quota_lam010_core112_tag16",
}


_RELOBJ_RATIO_ALIASES = {
    "relobj_ratio_fixedcrop_balanced_core112_tag16",
    "relobj_ratio_fixedcrop_relheavy_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_core112_tag16",
    "relobj_ratio_fixedcrop_relonly_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam020_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam050_core112_tag16",
    "debiasonly_crop8_core112_tag16",
    "objonly_l002_crop8_core40_tag24",
    "objonly_l002_crop8_core48_tag16",
    "objonly_l002_crop8_core52_tag12",
    "objonly_l002_crop8_core56_tag8",
    "objonly_l002_crop8_core112_tag16",
    "objonly_l002_crop8_core144_tag48",
    "objonly_l002_crop8_core160_tag32",
    "objonly_l002_crop8_core168_tag24",
    "objonly_l002_crop8_core176_tag16",
    "objonly_l005_crop8_core48_tag16",
    "objonly_l005_crop8_core160_tag32",
    "objonly_l005_crop8_core168_tag24",
    "objonly_l005_crop8_core112_tag16",
    "objonly_l002_crop12_core56_tag8",
    "objonly_l002_crop12_core168_tag24",
    "objonly_l002_crop12_core112_tag16",
    "objonly_l005_crop12_core56_tag8",
    "objonly_l005_crop12_core168_tag24",
    "objonly_l005_crop12_core112_tag16",
    "relobj_v1_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v1_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v1_k192_objonly_l002_crop8_core176_tag16",
    "objtag_v1_t1_k192_l002_crop8_core168_tag24_default",
    "objtag_v1_t2_k192_l002_crop8_core168_tag24_ocrplus",
    "objtag_v1_t3_k192_l002_crop8_core160_tag32_ocrplus",
    "objtag_v1_t4_k192_l003_crop8_core168_tag24_default",
    "objtag_v1_t5_k192_l003_crop8_core168_tag24_ocrplus",
    "objtag_v1_t6_k128_l002_crop8_core104_tag24_ocrplus",
    "objtag_v1_t7_k128_l003_crop8_core104_tag24_default",
    "objtag_v1_t8_k64_l003_crop12_core52_tag12_ocrplus",
    "relobj_v2_fast_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v2_fast_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v2_fast_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v3_masked_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v3_masked_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v3_masked_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v4_shared_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v4_shared_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v4_shared_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v5_parallel_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v5_parallel_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v5_parallel_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v6_speedcore_k64_objonly_l005_crop12_core64_tag0",
    "relobj_v6_speedcore_k128_objonly_l002_crop8_core128_tag0",
    "relobj_v6_speedcore_k192_objonly_l002_crop8_core192_tag0",
    "relobj_v7_speedceil_topk_k64",
    "relobj_v7_speedceil_topk_k128",
    "relobj_v7_speedceil_topk_k192",
    "relobj_v8_lighttag_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v8_lighttag_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v8_lighttag_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v9_scoretag_k64_objonly_l005_crop12_core56_tag8",
    "relobj_v9_scoretag_k128_objonly_l002_crop8_core112_tag16",
    "relobj_v9_scoretag_k192_objonly_l002_crop8_core176_tag16",
    "relobj_v10_scoreceil_topk_k64_objonly_l005",
    "relobj_v10_scoreceil_topk_k128_objonly_l002",
    "relobj_v10_scoreceil_topk_k192_objonly_l002",
    "relobj_ratio_fixedcrop_objonly_lam100_core112_tag16",
    "relobj_ratio_fixedcrop_objonly_lam150_core112_tag16",
    "relobj_ratio_fixedcrop_relonly_lam020_core112_tag16",
    "relobj_ratio_fixedcrop_balanced_lam020_core112_tag16",
    "relobj_ratio_globalnms_balanced_core112_tag16",
    "relobj_ratio_globalnms_relheavy_core112_tag16",
    "relobj_ratio_pool160_balanced_core112_tag16",
    "relobj_ratio_pool192_balanced_core112_tag16",
    "relobj_ratio_pool160_relheavy_core112_tag16",
    "relobj_ratio_pool192_relheavy_core112_tag16",
    "relobj_ratio_holopool160_balanced_core112_tag16",
    "relobj_ratio_holopool192_balanced_core112_tag16",
    "relobj_ratio_holopool224_balanced_core112_tag16",
    "relobj_ratio_holopool192_relheavy_core112_tag16",
    "relobj_ratio_holopool192_objonly_core112_tag16",
    "relobj_ratio_holopool192_relonly_core112_tag16",
    "holopool192_shrink_by_holovscore_core112_tag16",
    "holopool192_shrink_by_rawattention_core112_tag16",
}


def _prf_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    prf_variant="prf_flow_lam010_a05_b025_core112_tag16",
    prf_prior_dir=None,
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(prf_variant or "prf_flow_lam010_a05_b025_core112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "prf_tag",
            "method_name": variant,
            "variant_kind": "no_prune",
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "selector_total_ms": (time.perf_counter() - started) * 1000.0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("prf_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        from llava.model.prf_selector import prf_log

        prf_log(diag)
        return (selected, diag) if return_diagnostics else selected
    from llava.model.prf_selector import prf_log, prf_select_indices

    selected, diag = prf_select_indices(
        image_token.float(),
        image_attention.float(),
        num_patches,
        keep,
        prior_dir=prf_prior_dir,
        variant=variant,
        tag_supplement_fn=_supportcore_goal_v2_tag_supplement,
        return_diagnostics=True,
        esp=esp,
    )
    diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
    diag["selector_total_ms"] = diag["selector_ms"]
    _sota_log("prf_tag", keep, selected, image_attention.float(), diag.get("core_actual", 0), started, diag.get("fallback_reason", "none"))
    prf_log(diag)
    return (selected, diag) if return_diagnostics else selected


def _relres_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    relres_variant="static_relres_quota_lam010_core112_tag16",
    relres_prior_dir=None,
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(relres_variant or "static_relres_quota_lam010_core112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "relres_tag",
            "method_name": variant,
            "variant_kind": "no_prune",
            "R_static_type": "none",
            "lambda": 0.0,
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("relres_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        from llava.model.relres_selector import relres_log

        relres_log(diag)
        return (selected, diag) if return_diagnostics else selected

    from llava.model.relres_selector import relres_log, relres_select_indices

    selected, diag = relres_select_indices(
        image_token.float(),
        image_attention.float(),
        num_patches,
        keep,
        prior_dir=relres_prior_dir,
        variant=variant,
        tag_supplement_fn=_supportcore_goal_v2_tag_supplement,
        return_diagnostics=True,
        esp=esp,
    )
    diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
    diag["selector_total_ms"] = diag["selector_ms"]
    _sota_log(
        "relres_tag",
        keep,
        selected,
        image_attention.float(),
        diag.get("core_actual", 0),
        started,
        diag.get("fallback_reason", "none"),
    )
    relres_log(diag)
    return (selected, diag) if return_diagnostics else selected


def _relobj_ratio_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    relobj_variant="relobj_ratio_holopool192_balanced_core112_tag16",
    relobj_prior_dir=None,
    return_diagnostics=False,
):
    started = time.perf_counter()
    suppress_selector_log = str(os.environ.get("RELOBJ_SUPPRESS_SELECTOR_LOG", "")).lower() in {"1", "true", "yes", "on"}
    suppress_detail_log = str(os.environ.get("RELOBJ_SUPPRESS_DETAIL_LOG", "")).lower() in {"1", "true", "yes", "on"}
    need_diag = bool(return_diagnostics or not suppress_selector_log or not suppress_detail_log)
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(relobj_variant or "relobj_ratio_holopool192_balanced_core112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        if not need_diag:
            return selected
        diag = {
            "selector_mode": "relobj_ratio_tag",
            "method_name": variant,
            "selection_mode": "no_prune",
            "score_mode": "none",
            "pool_type": "none",
            "pool_k": 0,
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        if not suppress_selector_log:
            _sota_log("relobj_ratio_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        from llava.model.relobj_relative_selector import relobj_log

        if not suppress_detail_log:
            relobj_log(diag)
        return (selected, diag) if return_diagnostics else selected

    if variant.startswith("relobj_v7_speedceil_topk_"):
        selected = torch.argsort(image_attention.float(), descending=True, stable=True)[:keep]
        selected = torch.sort(selected.long()).values
        if not need_diag:
            return selected
        diag = {
            "selector_mode": "relobj_ratio_tag",
            "method_name": variant,
            "selection_mode": "attention_topk",
            "score_mode": "attention_topk",
            "pool_type": "none",
            "pool_k": 0,
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "none",
            "fallback_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        if not suppress_selector_log:
            _sota_log("relobj_ratio_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "none")
        from llava.model.relobj_relative_selector import relobj_log

        if not suppress_detail_log:
            relobj_log(diag)
        return (selected, diag) if return_diagnostics else selected

    if variant.startswith("relobj_v10_scoreceil_topk_"):
        from llava.model.relobj_relative_selector import (
            _relobj_score,
            load_relobj_prior,
            relobj_log,
        )

        if "k64" in variant:
            lambda_obj = 0.050
        else:
            lambda_obj = 0.020
        prior = load_relobj_prior(relobj_prior_dir, device=image_attention.device)
        B = prior["B_generic"][:n].to(device=image_attention.device).float()
        P_obj = prior["P_obj_ratio_z"][:n].to(device=image_attention.device).float()
        P_rel = prior["P_rel_ratio_z"][:n].to(device=image_attention.device).float()
        if int(B.numel()) != n or int(P_obj.numel()) != n or int(P_rel.numel()) != n:
            raise ValueError("relobj prior length mismatch")
        cfg = {
            "method": variant,
            "score_mode": "objonly",
            "lambda_obj": float(lambda_obj),
            "lambda_rel": 0.0,
        }
        S, D_img = _relobj_score(image_attention.float(), B, P_obj, P_rel, cfg, eps=1e-7)
        selected = torch.argsort(S.float(), descending=True, stable=True)[:keep]
        selected = torch.sort(selected.long()).values
        if not need_diag:
            return selected
        prior_contrib = float(lambda_obj) * P_obj.float()
        mean_abs_D_img = float(D_img.abs().mean().item()) if int(D_img.numel()) else 0.0
        max_abs_D_img = float(D_img.abs().max().item()) if int(D_img.numel()) else 0.0
        mean_abs_prior = float(prior_contrib.abs().mean().item()) if int(prior_contrib.numel()) else 0.0
        max_abs_prior = float(prior_contrib.abs().max().item()) if int(prior_contrib.numel()) else 0.0
        diag = {
            "selector_mode": "relobj_ratio_tag",
            "method_name": variant,
            "attention_source": "image_attention_or_holov_attention",
            "selection_mode": "scoreceil_topk",
            "score_mode": "objonly",
            "pool_type": "none",
            "pool_k": 0,
            "crop_grid": 1,
            "crop_cell_count": 0,
            "quota_min": 0,
            "quota_max": 0,
            "quota_histogram": "",
            "lambda_obj": float(lambda_obj),
            "lambda_rel": 0.0,
            "K_total": int(keep),
            "K_core": int(keep),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "none",
            "fallback_count": 0,
            "active_cells": 0,
            "core_active_cells": 0,
            "core_min_cell_count": 0,
            "core_max_cell_count": 0,
            "min_cell_count": 0,
            "max_cell_count": 0,
            "micro_cluster": 0.0,
            "mean_abs_D_img": mean_abs_D_img,
            "mean_abs_prior": mean_abs_prior,
            "mean_abs_prior_ratio": mean_abs_prior / max(mean_abs_D_img, 1e-7),
            "max_abs_D_img": max_abs_D_img,
            "max_abs_prior": max_abs_prior,
            "max_abs_prior_ratio": max_abs_prior / max(max_abs_D_img, 1e-7),
            "corr_D_obj": 0.0,
            "corr_D_rel": 0.0,
            "corr_obj_rel": 0.0,
            "selected_D_img_mass": float(D_img[selected.long()].sum().item()) if int(selected.numel()) else 0.0,
            "selected_P_obj_mass": float(P_obj[selected.long()].sum().item()) if int(selected.numel()) else 0.0,
            "selected_P_rel_mass": float(P_rel[selected.long()].sum().item()) if int(selected.numel()) else 0.0,
            "selected_prior_mass": float(prior_contrib[selected.long()].sum().item()) if int(selected.numel()) else 0.0,
            "selected_score_mass": float(S[selected.long()].sum().item()) if int(selected.numel()) else 0.0,
            "core_from_pool_ratio": 0.0,
            "tag_overlap_pool": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        if not suppress_selector_log:
            _sota_log("relobj_ratio_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "none")
        if not suppress_detail_log:
            relobj_log(diag)
        return (selected, diag) if return_diagnostics else selected

    from llava.model.relobj_relative_selector import relobj_log, relobj_select_indices

    parallel_tag = str(os.environ.get("RELOBJ_PARALLEL_TAG", "")).lower() in {"1", "true", "yes", "on"}
    if variant.startswith("relobj_v4_shared_"):
        tag_supplement_fn = _relobj_tag_v3_supplement_shared_parts
        parallel_tag = False
    elif variant.startswith("relobj_v5_parallel_"):
        tag_supplement_fn = _relobj_tag_v3_supplement_masked
        parallel_tag = True
    elif variant.startswith("relobj_v6_speedcore_"):
        tag_supplement_fn = None
        parallel_tag = False
    elif variant.startswith("relobj_v8_lighttag_"):
        tag_supplement_fn = _relobj_tag_v3_supplement_light_shared_parts
        parallel_tag = False
    elif variant.startswith("relobj_v9_scoretag_"):
        tag_supplement_fn = _relobj_tag_v3_supplement_scoreonly
        parallel_tag = False
    elif variant.startswith("relobj_v3_masked_"):
        tag_supplement_fn = _relobj_tag_v3_supplement_masked
    else:
        tag_supplement_fn = _relobj_tag_v3_supplement_fast
    result = relobj_select_indices(
        image_token.float(),
        image_attention.float(),
        num_patches,
        keep,
        prior_dir=relobj_prior_dir,
        variant=variant,
        tag_supplement_fn=tag_supplement_fn,
        tag_precompute_fn=_relobj_tag_v3_precompute_candidates if parallel_tag else None,
        tag_select_from_precompute_fn=_relobj_tag_v3_select_from_precompute_masked
        if variant.startswith("relobj_v5_parallel_")
        else (_relobj_tag_v3_select_from_precompute if parallel_tag else None),
        holov_pool_fn=_holov_select_indices,
        return_diagnostics=need_diag,
        esp=esp,
    )
    if not need_diag:
        return result
    selected, diag = result
    diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
    if not suppress_selector_log:
        _sota_log("relobj_ratio_tag", keep, selected, image_attention.float(), diag.get("core_actual", 0), started, diag.get("fallback_reason", "none"))
    if not suppress_detail_log:
        relobj_log(diag)
    return (selected, diag) if return_diagnostics else selected


_QDH_QFLOW_ALIASES = {
    "qdebias_holocore112_tag16",
    "qflow_holocore112_tag16",
    "qflow_detaildrop_holocore112_tag16",
}


_QATTN_QFLOW_ALIASES = {
    "qattn_last_debias_holocore112_tag16",
    "qattn_content_debias_holocore112_tag16",
    "qattn_mix_lam050_holocore112_tag16",
    "qattn_flow1_a020_holocore112_tag16",
    "qattn_flow_quotaonly_holocore112_tag16",
    "qattn_pivot64_flow48_tag16",
}


def _qattn_qflow_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    qattn_variant="qattn_content_debias_holocore112_tag16",
    qattn_context=None,
    qattn_generic_bias_path=None,
    qattn_heatmap_dir=None,
    qattn_heatmap_limit=0,
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(qattn_variant or "qattn_content_debias_holocore112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "qattn_qflow_tag",
            "method_name": variant,
            "attn_source": "language_q_to_visual" if qattn_context else "qattn_unavailable",
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
            "num_visual_tokens": int(qattn_context.get("num_visual_tokens", 0)) if isinstance(qattn_context, dict) else 0,
            "num_question_tokens": int(qattn_context.get("num_question_tokens", 0)) if isinstance(qattn_context, dict) else 0,
        }
        _sota_log("qattn_qflow_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        from llava.model.qattn_selector import qattn_log

        qattn_log(diag)
        return (selected, diag) if return_diagnostics else selected

    from llava.model.qattn_selector import qattn_log, qattn_select_indices

    selected, diag = qattn_select_indices(
        image_token.float(),
        image_attention.float(),
        num_patches,
        keep,
        qattn_context=qattn_context,
        generic_bias_path=qattn_generic_bias_path,
        variant=variant,
        tag_supplement_fn=_supportcore_goal_v2_tag_supplement,
        return_diagnostics=True,
        esp=esp,
        heatmap_dir=qattn_heatmap_dir,
        heatmap_limit=qattn_heatmap_limit,
    )
    diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
    _sota_log(
        "qattn_qflow_tag",
        keep,
        selected,
        image_attention.float(),
        diag.get("core_actual", 0),
        started,
        diag.get("fallback_reason", "none"),
    )
    qattn_log(diag)
    return (selected, diag) if return_diagnostics else selected


def _qdh_qflow_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    qdh_variant="qflow_holocore112_tag16",
    qdh_generic_bias_path=None,
    qdh_heatmap_dir=None,
    qdh_heatmap_limit=0,
    return_diagnostics=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    variant = str(qdh_variant or "qflow_holocore112_tag16").lower()
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        diag = {
            "selector_mode": "qdh_qflow_tag",
            "method_name": variant,
            "attn_source": "current_image_attention",
            "K_total": int(selected.numel()),
            "K_core": int(selected.numel()),
            "K_tag": 0,
            "core_actual": int(selected.numel()),
            "tag_actual": 0,
            "final_k": int(selected.numel()),
            "final_tokens": int(selected.numel()),
            "fallback_reason": "no_prune_needed",
            "fallback_count": 0,
            "selector_ms": (time.perf_counter() - started) * 1000.0,
        }
        _sota_log("qdh_qflow_tag", keep, selected, image_attention.float(), int(selected.numel()), started, "no_prune_needed")
        from llava.model.qdh_selector import qdh_log

        qdh_log(diag)
        return (selected, diag) if return_diagnostics else selected

    from llava.model.qdh_selector import qdh_log, qdh_select_indices

    selected, diag = qdh_select_indices(
        image_token.float(),
        image_attention.float(),
        num_patches,
        keep,
        generic_bias_path=qdh_generic_bias_path,
        variant=variant,
        tag_supplement_fn=_supportcore_goal_v2_tag_supplement,
        return_diagnostics=True,
        esp=esp,
        heatmap_dir=qdh_heatmap_dir,
        heatmap_limit=qdh_heatmap_limit,
    )
    diag["selector_ms"] = (time.perf_counter() - started) * 1000.0
    _sota_log(
        "qdh_qflow_tag",
        keep,
        selected,
        image_attention.float(),
        diag.get("core_actual", 0),
        started,
        diag.get("fallback_reason", "none"),
    )
    qdh_log(diag)
    return (selected, diag) if return_diagnostics else selected


def _tag_desc_rank(score):
    n = int(score.numel())
    rank = torch.full((n,), n + 1, device=score.device, dtype=torch.long)
    if n <= 0:
        return rank
    order = torch.argsort(score.float(), descending=True)
    rank[order] = torch.arange(1, n + 1, device=score.device, dtype=torch.long)
    return rank


def _tag_cell_ids(n, rows, cols, root_grid=4):
    device = None
    root = max(1, int(root_grid or 4))
    ids = []
    for idx in range(int(n)):
        row = idx // int(cols)
        col = idx % int(cols)
        r_bin = min(root - 1, int(row * root / max(1, int(rows))))
        c_bin = min(root - 1, int(col * root / max(1, int(cols))))
        ids.append(r_bin * root + c_bin)
    return torch.tensor(ids, device=device, dtype=torch.long)


def _tag_make_metadata(
    n,
    device,
    holov_score,
    tag_score,
    tag_detail,
    tag_ocr,
    leaves,
    *,
    rows,
    cols,
    core,
    stripe_picks,
    selected,
    root_grid=4,
    esp=1e-6,
):
    del esp
    n = int(n)
    leaf_id = torch.full((n,), -1, device=device, dtype=torch.long)
    for leaf_idx, leaf in enumerate(leaves or []):
        for token_idx in _tag_leaf_indices(leaf, n, int(cols)):
            leaf_id[int(token_idx)] = int(leaf_idx)
    cell_id = _tag_cell_ids(n, int(rows), int(cols), root_grid=root_grid).to(device)
    is_core = torch.zeros(n, device=device, dtype=torch.bool)
    is_stripe = torch.zeros(n, device=device, dtype=torch.bool)
    for idx in core or []:
        if 0 <= int(idx) < n:
            is_core[int(idx)] = True
    for idx in stripe_picks or []:
        if 0 <= int(idx) < n:
            is_stripe[int(idx)] = True
    tag_rank = torch.full((n,), n + 1, device=device, dtype=torch.long)
    selected_list = [int(idx) for idx in selected.tolist()] if torch.is_tensor(selected) else [int(idx) for idx in selected]
    selected_order = sorted(selected_list, key=lambda idx: float(tag_score[int(idx)].item()), reverse=True)
    for rank, idx in enumerate(selected_order, start=1):
        tag_rank[int(idx)] = int(rank)
    return {
        "tag_score": tag_score.float(),
        "tag_detail": tag_detail.float(),
        "tag_ocr": tag_ocr.float(),
        "tag_leaf_id": leaf_id,
        "tag_cell_id": cell_id,
        "is_core": is_core,
        "is_stripe": is_stripe,
        "tag_rank": tag_rank,
        "holov_rank": _tag_desc_rank(holov_score.float()),
        "holov_score": holov_score.float(),
    }


_QSENT_STOPWORDS = {
    "is", "there", "a", "an", "the", "in", "on", "of", "to", "and", "or",
    "image", "picture", "photo", "question", "answer", "using", "single",
    "word", "phrase", "what", "which", "where", "who", "how", "many",
    "does", "do", "are", "be", "this", "that", "with", "without", "please",
}


def _qsent_extract_query_terms(prompt, max_terms=8):
    text = str(prompt or "").strip().lower()
    if not text:
        return []
    match = re.search(r"\bis\s+there\s+(?:a|an|the)?\s*(.+?)\s+in\s+the\s+image\b", text)
    if match:
        phrase = re.sub(r"[^a-z0-9\s-]+", " ", match.group(1)).strip()
        phrase = re.sub(r"\s+", " ", phrase)
        return [phrase] if phrase else []
    cleaned = re.sub(r"[^a-z0-9\s-]+", " ", text)
    terms = []
    for token in cleaned.split():
        if token in _QSENT_STOPWORDS:
            continue
        if token not in terms:
            terms.append(token)
        if len(terms) >= int(max_terms):
            break
    return terms


def _qsent_compute_query_relevance(image_features, query_embeddings, esp=1e-6):
    n = int(image_features.shape[0])
    if query_embeddings is None:
        return torch.zeros(n, device=image_features.device, dtype=torch.float32)
    query = query_embeddings
    if not torch.is_tensor(query):
        return torch.zeros(n, device=image_features.device, dtype=torch.float32)
    if query.dim() == 1:
        query = query.view(1, -1)
    if query.dim() != 2 or int(query.shape[0]) <= 0 or int(query.shape[1]) != int(image_features.shape[1]):
        return torch.zeros(n, device=image_features.device, dtype=torch.float32)
    visual = image_features.float()
    query = query.to(device=image_features.device).float()
    visual = visual / visual.norm(dim=1, keepdim=True).clamp_min(float(esp))
    query = query / query.norm(dim=1, keepdim=True).clamp_min(float(esp))
    return (visual @ query.T).max(dim=1).values.float()


def _qsent_filter_query_embeddings(
    query_embeddings,
    token_ids=None,
    *,
    stop_token_ids=None,
    max_query_tokens=8,
    query_mode="subtoken_max",
):
    if query_embeddings is None or not torch.is_tensor(query_embeddings):
        diag = {
            "query_filter_mode": str(query_mode),
            "query_count_before": 0,
            "query_count_after": 0,
            "query_filter_fallback": True,
        }
        return query_embeddings, diag
    query = query_embeddings
    if query.dim() == 1:
        query = query.view(1, -1)
    mode = str(query_mode or "subtoken_max").lower()
    before = int(query.shape[0])
    diag = {
        "query_filter_mode": mode,
        "query_count_before": before,
        "query_count_after": before,
        "query_filter_fallback": False,
    }
    if before <= 0:
        return query, diag
    if mode in {"subtoken_max", "all_prompt", "current", "baseline"}:
        return query, diag

    max_tokens = int(max_query_tokens or 0)
    stop_ids = {int(idx) for idx in (stop_token_ids or [])}
    kept = None
    if token_ids is not None and torch.is_tensor(token_ids) and int(token_ids.numel()) > 0 and stop_ids:
        ids = token_ids.detach().view(-1).to(device=query.device)
        usable = min(int(ids.numel()), before)
        keep_mask = torch.ones(usable, device=query.device, dtype=torch.bool)
        for stop_id in stop_ids:
            keep_mask &= ids[:usable].long() != int(stop_id)
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).view(-1)
        if int(keep_idx.numel()) > 0:
            kept = query[keep_idx]
    if kept is None or int(kept.numel()) == 0:
        diag["query_filter_fallback"] = True
        kept = query
    if max_tokens > 0 and int(kept.shape[0]) > max_tokens:
        kept = kept[:max_tokens]
    diag["query_count_after"] = int(kept.shape[0])
    return kept, diag


def _qsent_budget_for_keep(keep, qsent_budget=0, qsent_budget_k64=1, qsent_budget_k128=3, qsent_budget_k192=4):
    if int(qsent_budget) > 0:
        return int(qsent_budget)
    keep = int(keep)
    if keep <= 80:
        return max(0, int(qsent_budget_k64))
    if keep <= 160:
        return max(0, int(qsent_budget_k128))
    return max(0, int(qsent_budget_k192))


def _qsent_query_confidence(query_relevance, candidate_ids, esp=1e-6):
    ids = [int(idx) for idx in candidate_ids if 0 <= int(idx) < int(query_relevance.numel())]
    if not ids:
        return 0.0
    values = query_relevance[torch.tensor(ids, device=query_relevance.device, dtype=torch.long)].float()
    if int(values.numel()) <= 1:
        return float(values.max().item()) if int(values.numel()) else 0.0
    return float((values.max() - values.median()).clamp_min(0.0).item())


def _qsent_adaptive_budget(query_relevance, candidate_ids, bmax=3, gap_lambda=0.5, esp=1e-6):
    ids = [int(idx) for idx in candidate_ids if 0 <= int(idx) < int(query_relevance.numel())]
    stats = {
        "qsent_query_top1": 0.0,
        "qsent_query_median": 0.0,
        "qsent_query_q75": 0.0,
        "qsent_query_iqr": 0.0,
        "qsent_query_conf_robust": 0.0,
        "qsent_eligible_count": 0,
    }
    if not ids or int(bmax) <= 0:
        return 0, stats
    idx = torch.tensor(ids, device=query_relevance.device, dtype=torch.long)
    values = query_relevance[idx].float()
    if int(values.numel()) <= 0:
        return 0, stats
    q25 = torch.quantile(values, 0.25)
    q50 = torch.quantile(values, 0.50)
    q75 = torch.quantile(values, 0.75)
    top1 = values.max()
    iqr = (q75 - q25).clamp_min(0.0)
    threshold = q50 + float(gap_lambda) * (q75 - q50).clamp_min(0.0)
    eligible = values >= threshold
    eligible_count = int(eligible.sum().item())
    stats.update(
        {
            "qsent_query_top1": float(top1.item()),
            "qsent_query_median": float(q50.item()),
            "qsent_query_q75": float(q75.item()),
            "qsent_query_iqr": float(iqr.item()),
            "qsent_query_conf_robust": float(((top1 - q50).clamp_min(0.0) / (iqr + float(esp))).item()),
            "qsent_eligible_count": int(eligible_count),
        }
    )
    return min(int(bmax), max(0, eligible_count)), stats


def _qsent_tensor_mean(score, indices):
    ids = [int(idx) for idx in indices if 0 <= int(idx) < int(score.numel())]
    if not ids:
        return 0.0
    tensor = torch.tensor(ids, device=score.device, dtype=torch.long)
    return float(score[tensor].float().mean().item())


def _qsent_apply_sentinel(
    tag_selected,
    holov_selected,
    query_relevance,
    tag_score,
    holov_score,
    attention,
    *,
    keep,
    qsent_budget,
    core_mask=None,
    ocr_mask=None,
    protect_top_attention=0.20,
    protect_core=True,
    protect_ocr=True,
    drop_mode="drop_value",
    use_conf_gate=False,
    conf_threshold=0.03,
    adaptive_budget=False,
    qsent_bmax=None,
    qsent_gap_lambda=0.5,
    detail_score=None,
    esp=1e-6,
):
    device = tag_selected.device if torch.is_tensor(tag_selected) else attention.device
    n = int(attention.numel())
    keep = _sota_keep_count(n, keep)
    tag_selected = tag_selected.long().to(device)
    holov_selected = holov_selected.long().to(device)
    tag_set = {int(idx) for idx in tag_selected.tolist() if 0 <= int(idx) < n}
    holov_set = {int(idx) for idx in holov_selected.tolist() if 0 <= int(idx) < n}
    candidate_ids = sorted(holov_set - tag_set)
    drop_pool = sorted(tag_set - holov_set)
    diag = {
        "fallback_reason": None,
        "qsent_budget": int(qsent_budget),
        "h_only_count": int(len(candidate_ids)),
        "tag_only_count": int(len(drop_pool)),
        "sentinel_added": [],
        "sentinel_query_relevance": [],
        "dropped_tokens": [],
        "dropped_drop_values": [],
        "query_conf": 0.0,
        "qsent_query_top1": 0.0,
        "qsent_query_median": 0.0,
        "qsent_query_q75": 0.0,
        "qsent_query_iqr": 0.0,
        "qsent_query_conf_robust": 0.0,
        "qsent_eligible_count": 0,
        "qsent_effective_budget": int(qsent_budget),
        "gate_pass": True,
        "overlap_with_tag": int(len(tag_set)),
        "overlap_with_holov": int(len(tag_set & holov_set)),
        "exact_fill_count": 0,
    }
    if int(qsent_budget) <= 0:
        diag["fallback_reason"] = "zero_budget"
        return torch.tensor(sorted(tag_set), device=device, dtype=torch.long), diag
    if not candidate_ids or not drop_pool:
        diag["fallback_reason"] = "empty_candidate_or_drop_pool"
        return torch.tensor(sorted(tag_set), device=device, dtype=torch.long), diag
    query_relevance = query_relevance.float().to(device)
    tag_score = tag_score.float().to(device)
    holov_score = holov_score.float().to(device)
    attention = attention.float().to(device)
    query_conf = _qsent_query_confidence(query_relevance, candidate_ids, esp=esp)
    diag["query_conf"] = float(query_conf)
    if _as_bool_like(use_conf_gate) and query_conf < float(conf_threshold):
        diag["gate_pass"] = False
        diag["fallback_reason"] = "low_query_conf"
        return torch.tensor(sorted(tag_set), device=device, dtype=torch.long), diag

    requested_budget = int(qsent_budget)
    if _as_bool_like(adaptive_budget):
        requested_budget, adaptive_stats = _qsent_adaptive_budget(
            query_relevance,
            candidate_ids,
            bmax=int(qsent_bmax if qsent_bmax is not None else qsent_budget),
            gap_lambda=float(qsent_gap_lambda),
            esp=esp,
        )
        diag.update(adaptive_stats)
    else:
        adaptive_stats = _qsent_adaptive_budget(query_relevance, candidate_ids, bmax=int(qsent_budget), gap_lambda=0.0, esp=esp)[1]
        diag.update(adaptive_stats)
    diag["qsent_effective_budget"] = int(requested_budget)
    if requested_budget <= 0:
        diag["fallback_reason"] = "zero_effective_budget"
        return torch.tensor(sorted(tag_set), device=device, dtype=torch.long), diag

    budget = min(int(requested_budget), len(candidate_ids), len(drop_pool))
    candidate_ids.sort(key=lambda idx: (float(query_relevance[int(idx)].item()), float(holov_score[int(idx)].item()), -int(idx)), reverse=True)
    sentinel_ids = candidate_ids[:budget]

    tag_norm = _minmax(tag_score, esp=esp)
    holov_norm = _minmax(holov_score, esp=esp)
    attn_norm = _minmax(attention, esp=esp)
    query_norm = _minmax(query_relevance.float(), esp=esp)
    if detail_score is None:
        detail_norm = torch.zeros(n, device=device, dtype=torch.float32)
    else:
        detail_norm = _minmax(detail_score.float().to(device), esp=esp)
    if str(drop_mode).lower() in {"safe", "safe_drop", "object_safe"}:
        drop_value = _minmax(0.40 * tag_norm + 0.20 * holov_norm + 0.15 * attn_norm + 0.15 * query_norm + 0.10 * detail_norm, esp=esp)
    else:
        drop_value = _minmax(0.45 * tag_norm + 0.35 * holov_norm + 0.20 * attn_norm, esp=esp)
    protected = torch.zeros(n, device=device, dtype=torch.bool)
    if core_mask is not None and _as_bool_like(protect_core):
        protected |= core_mask.bool().to(device)
    if ocr_mask is not None and _as_bool_like(protect_ocr):
        protected |= ocr_mask.bool().to(device)
    protect_top = max(0, min(keep, int(round(float(keep) * max(0.0, min(1.0, float(protect_top_attention)))))))
    if protect_top > 0:
        protected[torch.topk(attn_norm, k=min(protect_top, n)).indices] = True
    filtered_drop_pool = [idx for idx in drop_pool if not bool(protected[int(idx)].item())]
    if str(drop_mode).lower() in {"lowest_tag", "tag"}:
        drop_pool_ranked = sorted(filtered_drop_pool, key=lambda idx: (float(tag_norm[int(idx)].item()), -int(idx)))
    else:
        drop_pool_ranked = sorted(filtered_drop_pool, key=lambda idx: (float(drop_value[int(idx)].item()), -int(idx)))
    if len(drop_pool_ranked) < len(sentinel_ids):
        fallback_pool = [idx for idx in drop_pool if idx not in drop_pool_ranked]
        fallback_pool.sort(key=lambda idx: (float(drop_value[int(idx)].item()), -int(idx)))
        drop_pool_ranked.extend(fallback_pool)
    drop_ids = drop_pool_ranked[: len(sentinel_ids)]
    if len(drop_ids) < len(sentinel_ids):
        sentinel_ids = sentinel_ids[: len(drop_ids)]
    current = set(tag_set)
    for idx in drop_ids:
        current.discard(int(idx))
    for idx in sentinel_ids:
        current.add(int(idx))
    selected = _sota_select_fixed(tag_score, keep, attention, sorted(current))
    final_set = {int(idx) for idx in selected.tolist()}
    diag["sentinel_added"] = [int(idx) for idx in sentinel_ids if int(idx) in final_set]
    diag["sentinel_query_relevance"] = [float(query_relevance[int(idx)].item()) for idx in diag["sentinel_added"]]
    diag["dropped_tokens"] = [int(idx) for idx in drop_ids if int(idx) not in final_set]
    diag["dropped_drop_values"] = [float(drop_value[int(idx)].item()) for idx in diag["dropped_tokens"]]
    diag["overlap_with_tag"] = int(len(final_set & tag_set))
    diag["overlap_with_holov"] = int(len(final_set & holov_set))
    diag["exact_fill_count"] = int(max(0, keep - len(current)))
    return selected, diag


def _qsent_log(diag):
    def _fmt(values):
        return "|".join(str(int(v)) for v in values) if values else "none"

    print(
        "[QSENT-TAG] "
        f"qsent_budget={int(diag.get('qsent_budget', 0))} "
        f"qsent_effective_budget={int(diag.get('qsent_effective_budget', diag.get('qsent_budget', 0)))} "
        f"qsent_query_mode={diag.get('query_filter_mode') or diag.get('qsent_query_mode') or 'none'} "
        f"qsent_query_count={int(diag.get('query_count', 0))} "
        f"qsent_query_count_before={int(diag.get('query_count_before', diag.get('query_count', 0)))} "
        f"qsent_query_count_after={int(diag.get('query_count_after', diag.get('query_count', 0)))} "
        f"qsent_query_filter_fallback={str(bool(diag.get('query_filter_fallback', False))).lower()} "
        f"qsent_query_conf={float(diag.get('query_conf', 0.0)):.6f} "
        f"qsent_query_top1={float(diag.get('qsent_query_top1', 0.0)):.6f} "
        f"qsent_query_median={float(diag.get('qsent_query_median', 0.0)):.6f} "
        f"qsent_query_iqr={float(diag.get('qsent_query_iqr', 0.0)):.6f} "
        f"qsent_eligible_count={int(diag.get('qsent_eligible_count', 0))} "
        f"qsent_gate_pass={str(bool(diag.get('gate_pass', False))).lower()} "
        f"qsent_h_only_count={int(diag.get('h_only_count', 0))} "
        f"qsent_tag_only_count={int(diag.get('tag_only_count', 0))} "
        f"qsent_added_count={len(diag.get('sentinel_added', []))} "
        f"qsent_dropped_count={len(diag.get('dropped_tokens', []))} "
        f"qsent_overlap_with_tag={int(diag.get('overlap_with_tag', 0))} "
        f"qsent_overlap_with_holov={int(diag.get('overlap_with_holov', 0))} "
        f"qsent_exact_fill_count={int(diag.get('exact_fill_count', 0))} "
        f"qsent_added={_fmt(diag.get('sentinel_added', []))} "
        f"qsent_dropped={_fmt(diag.get('dropped_tokens', []))} "
        f"qsent_fallback_reason={diag.get('fallback_reason') or 'none'}",
        flush=True,
    )


def _qsent_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    qsent_text_features=None,
    qsent_text_token_ids=None,
    qsent_stop_token_ids=None,
    qsent_budget=0,
    qsent_budget_k64=1,
    qsent_budget_k128=3,
    qsent_budget_k192=4,
    qsent_use_conf_gate=False,
    qsent_conf_threshold=0.03,
    qsent_max_query_tokens=8,
    qsent_query_mode="subtoken_max",
    qsent_drop_mode="drop_value",
    qsent_bmax=3,
    qsent_gap_lambda=0.5,
    qsent_protect_core=True,
    qsent_protect_ocr=True,
    qsent_protect_top_attention=0.20,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("qsent_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _qsent_log({"qsent_budget": 0, "fallback_reason": "no_prune_needed"})
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches=0,
                new_image_token_num=new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            tag_score = meta["tag_score"].float()
            holov_score = meta["holov_score"].float()
            holov_selected = _sota_select_fixed(holov_score, keep, image_attention, [])
            if qsent_text_features is None or not torch.is_tensor(qsent_text_features) or int(qsent_text_features.numel()) == 0:
                selected = tag_selected
                diag = {
                    "qsent_budget": 0,
                    "query_count": 0,
                    "fallback_reason": "no_query",
                    "h_only_count": int(len(set(holov_selected.tolist()) - set(tag_selected.tolist()))),
                    "tag_only_count": int(len(set(tag_selected.tolist()) - set(holov_selected.tolist()))),
                    "overlap_with_tag": int(keep),
                    "overlap_with_holov": int(len(set(tag_selected.tolist()) & set(holov_selected.tolist()))),
                }
            else:
                query, filter_diag = _qsent_filter_query_embeddings(
                    qsent_text_features.to(device=image_token.device),
                    qsent_text_token_ids.to(device=image_token.device) if torch.is_tensor(qsent_text_token_ids) else None,
                    stop_token_ids=qsent_stop_token_ids,
                    max_query_tokens=qsent_max_query_tokens,
                    query_mode=qsent_query_mode,
                )
                if query is None or not torch.is_tensor(query) or int(query.numel()) == 0:
                    selected = tag_selected
                    diag = {
                        "qsent_budget": 0,
                        "query_count": 0,
                        "fallback_reason": "empty_filtered_query",
                        "h_only_count": int(len(set(holov_selected.tolist()) - set(tag_selected.tolist()))),
                        "tag_only_count": int(len(set(tag_selected.tolist()) - set(holov_selected.tolist()))),
                        "overlap_with_tag": int(keep),
                        "overlap_with_holov": int(len(set(tag_selected.tolist()) & set(holov_selected.tolist()))),
                    }
                    diag.update(filter_diag)
                    _sota_log("qsent_tag", keep, selected, tag_score, 0, started, "empty_filtered_query")
                    _qsent_log(diag)
                    return selected
                relevance = _qsent_compute_query_relevance(image_token, query, esp=esp)
                budget = _qsent_budget_for_keep(
                    keep,
                    qsent_budget=qsent_budget,
                    qsent_budget_k64=qsent_budget_k64,
                    qsent_budget_k128=qsent_budget_k128,
                    qsent_budget_k192=qsent_budget_k192,
                )
                ocr_mask = _minmax(meta["tag_ocr"].float(), esp=esp) >= 0.85
                selected, diag = _qsent_apply_sentinel(
                    tag_selected,
                    holov_selected,
                    relevance,
                    tag_score,
                    holov_score,
                    image_attention.float(),
                    keep=keep,
                    qsent_budget=budget,
                    core_mask=meta.get("is_core"),
                    ocr_mask=ocr_mask,
                    protect_top_attention=qsent_protect_top_attention,
                    protect_core=qsent_protect_core,
                    protect_ocr=qsent_protect_ocr,
                    drop_mode=qsent_drop_mode,
                    use_conf_gate=qsent_use_conf_gate,
                    conf_threshold=qsent_conf_threshold,
                    adaptive_budget=str(qsent_query_mode).lower() in {"object_adaptive", "object_safe", "adaptive", "adaptive_safe"},
                    qsent_bmax=qsent_bmax,
                    qsent_gap_lambda=qsent_gap_lambda,
                    detail_score=meta.get("tag_detail"),
                    esp=esp,
                )
                diag.update(filter_diag)
                diag["qsent_query_mode"] = str(qsent_query_mode)
                diag["query_count"] = int(query.shape[0])
        _sota_log("qsent_tag", keep, selected, tag_score, len(diag.get("sentinel_added", [])), started, "none")
        _qsent_log(diag)
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("qsent_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _qsent_log({"qsent_budget": 0, "fallback_reason": exc.__class__.__name__})
        return selected


def _frag_support_budget_for_keep(keep, k64=4, k128=8, k192=12):
    keep = int(keep)
    if keep <= 80:
        budget = int(k64)
    elif keep <= 160:
        budget = int(k128)
    else:
        budget = int(k192)
    return max(0, budget)


def _frag_get_neighbors(idx, grid_h, grid_w, radius=1):
    idx = int(idx)
    grid_h = int(grid_h)
    grid_w = int(grid_w)
    radius = max(1, int(radius or 1))
    row = idx // max(1, grid_w)
    col = idx % max(1, grid_w)
    out = []
    for rr in range(max(0, row - radius), min(grid_h, row + radius + 1)):
        for cc in range(max(0, col - radius), min(grid_w, col + radius + 1)):
            nid = rr * grid_w + cc
            if nid != idx:
                out.append(int(nid))
    return out


def _frag_component_stats(selected_indices, grid_h, grid_w):
    selected = {int(idx) for idx in selected_indices}
    component_size_by_token = {idx: 0 for idx in selected}
    selected_degree = {idx: 0 for idx in selected}
    visited = set()
    sizes = []
    for idx in selected:
        degree = 0
        for nid in _frag_get_neighbors(idx, grid_h, grid_w, radius=1):
            if int(nid) in selected:
                degree += 1
        selected_degree[int(idx)] = int(degree)
    for idx in selected:
        if idx in visited:
            continue
        stack = [idx]
        visited.add(idx)
        component = []
        while stack:
            cur = stack.pop()
            component.append(cur)
            for nid in _frag_get_neighbors(cur, grid_h, grid_w, radius=1):
                if nid in selected and nid not in visited:
                    visited.add(nid)
                    stack.append(nid)
        size = len(component)
        sizes.append(size)
        for item in component:
            component_size_by_token[int(item)] = int(size)
    if not sizes:
        sizes = [0]
    return {
        "component_count": int(len([size for size in sizes if size > 0])),
        "isolated_count": int(sum(1 for size in sizes if size == 1)),
        "mean_component_size": float(sum(sizes) / max(1, len(sizes))),
        "largest_component_size": int(max(sizes)),
        "component_size_by_token": component_size_by_token,
        "selected_degree": selected_degree,
    }


def _frag_quantile(score, indices, q):
    values = [float(score[int(idx)].item()) for idx in indices if 0 <= int(idx) < int(score.numel())]
    if not values:
        return 0.0
    values.sort()
    q = max(0.0, min(1.0, float(q)))
    pos = int(round(q * (len(values) - 1)))
    pos = max(0, min(len(values) - 1, pos))
    return float(values[pos])


def _frag_mask_indices(mask):
    if mask is None:
        return set()
    if not torch.is_tensor(mask):
        return {int(idx) for idx in mask}
    if mask.dtype == torch.bool:
        return {int(idx) for idx in torch.nonzero(mask, as_tuple=False).flatten().tolist()}
    return {int(idx) for idx in mask.flatten().tolist()}


def _frag_mean(score, indices):
    if not indices:
        return 0.0
    tensor = torch.tensor(sorted({int(idx) for idx in indices}), device=score.device, dtype=torch.long)
    if int(tensor.numel()) == 0:
        return 0.0
    return float(score[tensor].float().mean().item())


def _frag_exact_repair(selected, keep, n, fill_score, drop_score, protected, device):
    selected = {int(idx) for idx in selected if 0 <= int(idx) < int(n)}
    keep = int(keep)
    protected = {int(idx) for idx in protected if int(idx) in selected}
    if len(selected) > keep:
        candidates = [idx for idx in selected if idx not in protected]
        candidates.sort(key=lambda idx: (float(drop_score[int(idx)].item()), -int(idx)))
        for idx in candidates[: max(0, len(selected) - keep)]:
            selected.discard(int(idx))
    if len(selected) < keep:
        candidates = [idx for idx in range(int(n)) if idx not in selected]
        candidates.sort(key=lambda idx: (float(fill_score[int(idx)].item()), -int(idx)), reverse=True)
        for idx in candidates[: max(0, keep - len(selected))]:
            selected.add(int(idx))
    if len(selected) > keep:
        candidates = sorted(selected, key=lambda idx: (0 if idx in protected else 1, float(drop_score[int(idx)].item()), -int(idx)))
        selected = set(candidates[-keep:])
    return torch.tensor(sorted(selected)[:keep], device=device, dtype=torch.long)


def _frag_tag_lite_repair_selected(
    selected_tag,
    meta,
    image_attention,
    keep_tokens,
    *,
    grid_shape=None,
    frag_support_budget=None,
    frag_seed_score_quantile=0.70,
    frag_attn_protect_quantile=0.80,
    frag_max_seed_component_size=2,
    frag_max_seed_degree=1,
    frag_ring_radius=1,
    frag_protect_core=True,
    frag_protect_ocr=True,
    frag_drop_from_tail_only=True,
    frag_use_context_guard=False,
    esp=1e-6,
):
    del frag_use_context_guard
    device = selected_tag.device if torch.is_tensor(selected_tag) else image_attention.device
    selected_tag = selected_tag.long().to(device)
    n = int(image_attention.numel())
    keep = int(keep_tokens)
    if grid_shape is None:
        rows, cols = _sota_grid_shape(n)
    else:
        rows, cols = int(grid_shape[0]), int(grid_shape[1])
    selected = {int(idx) for idx in selected_tag.tolist()}
    tag_score = meta.get("tag_score", image_attention.float()).float().to(device)
    holov_score = meta.get("holov_score", image_attention.float()).float().to(device)
    attn = _minmax(image_attention.float().to(device).clamp_min(0.0), esp=esp)
    tag_norm = _minmax(tag_score, esp=esp)
    holov_norm = _minmax(holov_score, esp=esp)
    local_attn = _minmax(_sota_local_mean(attn, 3), esp=esp)
    support_score = _minmax(0.50 * holov_norm + 0.30 * attn + 0.20 * local_attn, esp=esp)
    drop_score = _minmax(0.45 * tag_norm + 0.35 * holov_norm + 0.20 * attn, esp=esp)
    core = _frag_mask_indices(meta.get("is_core"))
    stripe = _frag_mask_indices(meta.get("is_stripe"))
    if _as_bool_like(frag_protect_core):
        protected = set(core)
    else:
        protected = set()
    if _as_bool_like(frag_protect_ocr):
        protected.update(stripe)
    selected_attn_floor = _frag_quantile(attn, selected, frag_attn_protect_quantile)
    top_attn_selected = {idx for idx in selected if float(attn[int(idx)].item()) >= selected_attn_floor}
    protected.update(top_attn_selected)
    protected = {idx for idx in protected if idx in selected}
    tail = selected - core if _as_bool_like(frag_drop_from_tail_only) else set(selected)
    before = _frag_component_stats(selected, rows, cols)
    comp_size = before["component_size_by_token"]
    degree = before["selected_degree"]
    fragile_tail = [
        idx
        for idx in sorted(tail)
        if idx not in protected
        and int(comp_size.get(idx, 0)) <= int(frag_max_seed_component_size)
        and int(degree.get(idx, 0)) <= int(frag_max_seed_degree)
    ]
    seed_floor = _frag_quantile(tag_norm, tail, frag_seed_score_quantile)
    seeds = [idx for idx in fragile_tail if float(tag_norm[int(idx)].item()) >= seed_floor]
    support_candidates = set()
    for seed in seeds:
        for nid in _frag_get_neighbors(seed, rows, cols, radius=frag_ring_radius):
            if 0 <= int(nid) < n and int(nid) not in selected:
                support_candidates.add(int(nid))
    drop_candidates = [
        idx
        for idx in sorted(tail)
        if idx not in protected
        and (int(comp_size.get(idx, 0)) <= 2 or int(degree.get(idx, 0)) <= 1)
    ]
    if frag_support_budget is None:
        frag_support_budget = _frag_support_budget_for_keep(keep)
    budget = max(0, int(frag_support_budget))
    actual = min(budget, len(support_candidates), len(drop_candidates))
    added = []
    dropped = []
    fallback_reason = "none"
    exact_fill_count = 0
    if actual > 0:
        add_order = sorted(support_candidates, key=lambda idx: (float(support_score[int(idx)].item()), float(holov_norm[int(idx)].item()), -int(idx)), reverse=True)
        drop_order = sorted(drop_candidates, key=lambda idx: (float(drop_score[int(idx)].item()), int(idx)))
        added = [int(idx) for idx in add_order[:actual]]
        dropped = [int(idx) for idx in drop_order[:actual]]
        for idx in dropped:
            selected.discard(int(idx))
        for idx in added:
            selected.add(int(idx))
    if len(selected) != keep:
        exact_fill_count = abs(len(selected) - keep)
        fallback_reason = "exact_repair"
    final = _frag_exact_repair(selected, keep, n, support_score, drop_score, protected, device)
    after_set = {int(idx) for idx in final.tolist()}
    after = _frag_component_stats(after_set, rows, cols)
    diag = {
        "support_budget": int(budget),
        "support_added_count": int(len([idx for idx in added if idx in after_set])),
        "dropped_tail_count": int(len([idx for idx in dropped if idx not in after_set])),
        "seed_count": int(len(seeds)),
        "seed_indices": [int(idx) for idx in seeds],
        "added_indices": [int(idx) for idx in added],
        "dropped_indices": [int(idx) for idx in dropped],
        "fragile_tail_count": int(len(fragile_tail)),
        "support_candidate_count": int(len(support_candidates)),
        "drop_candidate_count": int(len(drop_candidates)),
        "B_actual": int(actual),
        "fallback_reason": fallback_reason,
        "component_count_before": int(before["component_count"]),
        "component_count_after": int(after["component_count"]),
        "isolated_count_before": int(before["isolated_count"]),
        "isolated_count_after": int(after["isolated_count"]),
        "mean_component_size_before": float(before["mean_component_size"]),
        "mean_component_size_after": float(after["mean_component_size"]),
        "largest_component_size_before": int(before["largest_component_size"]),
        "largest_component_size_after": int(after["largest_component_size"]),
        "protected_core_count": int(len(core & selected)),
        "protected_ocr_count": int(len(stripe & selected)),
        "protected_top_attention_count": int(len(top_attn_selected)),
        "overlap_with_tag": int(len(after_set & {int(idx) for idx in selected_tag.tolist()})),
        "exact_fill_count": int(exact_fill_count),
        "frag_use_context_guard": False,
        "added_score_mean": _frag_mean(support_score, added),
        "dropped_score_mean": _frag_mean(drop_score, dropped),
    }
    return final, diag


def _frag_tag_lite_log(diag):
    print(
        "[FRAG-TAG-lite] "
        f"frag_support_budget={int(diag.get('support_budget', 0))} "
        f"frag_support_added_count={int(diag.get('support_added_count', 0))} "
        f"frag_dropped_tail_count={int(diag.get('dropped_tail_count', 0))} "
        f"frag_seed_count={int(diag.get('seed_count', 0))} "
        f"fragile_tail_count={int(diag.get('fragile_tail_count', 0))} "
        f"frag_support_candidate_count={int(diag.get('support_candidate_count', 0))} "
        f"frag_drop_candidate_count={int(diag.get('drop_candidate_count', 0))} "
        f"frag_B_actual={int(diag.get('B_actual', 0))} "
        f"frag_fallback_reason={diag.get('fallback_reason', 'none')} "
        f"frag_component_count_before={int(diag.get('component_count_before', 0))} "
        f"frag_component_count_after={int(diag.get('component_count_after', 0))} "
        f"frag_isolated_count_before={int(diag.get('isolated_count_before', 0))} "
        f"frag_isolated_count_after={int(diag.get('isolated_count_after', 0))} "
        f"frag_mean_component_size_before={float(diag.get('mean_component_size_before', 0.0)):.6f} "
        f"frag_mean_component_size_after={float(diag.get('mean_component_size_after', 0.0)):.6f} "
        f"frag_largest_component_size_before={int(diag.get('largest_component_size_before', 0))} "
        f"frag_largest_component_size_after={int(diag.get('largest_component_size_after', 0))} "
        f"frag_protected_core_count={int(diag.get('protected_core_count', 0))} "
        f"frag_protected_ocr_count={int(diag.get('protected_ocr_count', 0))} "
        f"frag_protected_top_attention_count={int(diag.get('protected_top_attention_count', 0))} "
        f"frag_overlap_with_tag={int(diag.get('overlap_with_tag', 0))} "
        f"frag_exact_fill_count={int(diag.get('exact_fill_count', 0))} "
        f"frag_use_context_guard={str(bool(diag.get('frag_use_context_guard', False))).lower()} "
        f"frag_added_score_mean={float(diag.get('added_score_mean', 0.0)):.6f} "
        f"frag_dropped_score_mean={float(diag.get('dropped_score_mean', 0.0)):.6f}",
        flush=True,
    )


def _frag_tag_lite_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    frag_support_budget_k64=4,
    frag_support_budget_k128=8,
    frag_support_budget_k192=12,
    frag_ring_radius=1,
    frag_seed_score_quantile=0.70,
    frag_attn_protect_quantile=0.80,
    frag_max_seed_component_size=2,
    frag_max_seed_degree=1,
    frag_protect_core=True,
    frag_protect_ocr=True,
    frag_drop_from_tail_only=True,
    frag_use_context_guard=False,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    try:
        tag_selected, meta = _tag_select_indices(
            image_token,
            image_attention,
            num_patches,
            new_image_token_num,
            esp=esp,
            tag_root_grid=tag_root_grid,
            tag_max_leaf_count=tag_max_leaf_count,
            tag_max_split_depth=tag_max_split_depth,
            tag_core_ratio=tag_core_ratio,
            tag_detail_weight=tag_detail_weight,
            tag_query_weight=tag_query_weight,
            tag_hetero_weight=tag_hetero_weight,
            tag_ocr_weight=tag_ocr_weight,
            tag_use_ocr_safe=tag_use_ocr_safe,
            tag_min_leaf_tokens=tag_min_leaf_tokens,
            tag_max_quota_shift=tag_max_quota_shift,
            tag_stripe_count=tag_stripe_count,
            return_metadata=True,
        )
        if n <= keep:
            selected = tag_selected.long()
            diag = {
                "support_budget": 0,
                "support_added_count": 0,
                "dropped_tail_count": 0,
                "seed_count": 0,
                "fragile_tail_count": 0,
                "support_candidate_count": 0,
                "drop_candidate_count": 0,
                "B_actual": 0,
                "fallback_reason": "no_prune_needed",
                "component_count_before": 1,
                "component_count_after": 1,
                "isolated_count_before": 0,
                "isolated_count_after": 0,
                "mean_component_size_before": float(len(selected)),
                "mean_component_size_after": float(len(selected)),
                "largest_component_size_before": int(len(selected)),
                "largest_component_size_after": int(len(selected)),
                "protected_core_count": 0,
                "protected_ocr_count": 0,
                "protected_top_attention_count": 0,
                "overlap_with_tag": int(len(selected)),
                "exact_fill_count": 0,
                "frag_use_context_guard": False,
            }
            _sota_log("frag_tag_lite", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
            _frag_tag_lite_log(diag)
            return selected
        support_budget = _frag_support_budget_for_keep(
            keep,
            k64=frag_support_budget_k64,
            k128=frag_support_budget_k128,
            k192=frag_support_budget_k192,
        )
        selected, diag = _frag_tag_lite_repair_selected(
            tag_selected,
            meta,
            image_attention,
            keep,
            frag_support_budget=support_budget,
            frag_seed_score_quantile=frag_seed_score_quantile,
            frag_attn_protect_quantile=frag_attn_protect_quantile,
            frag_max_seed_component_size=frag_max_seed_component_size,
            frag_max_seed_degree=frag_max_seed_degree,
            frag_ring_radius=frag_ring_radius,
            frag_protect_core=frag_protect_core,
            frag_protect_ocr=frag_protect_ocr,
            frag_drop_from_tail_only=frag_drop_from_tail_only,
            frag_use_context_guard=frag_use_context_guard,
            esp=esp,
        )
        _sota_log(
            "frag_tag_lite",
            keep,
            selected,
            meta.get("tag_score", image_attention.float()).float(),
            int(diag.get("support_added_count", 0)),
            started,
            diag.get("fallback_reason", "none"),
        )
        _frag_tag_lite_log(diag)
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("frag_tag_lite", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _frag_tag_lite_log({
            "support_budget": 0,
            "support_added_count": 0,
            "dropped_tail_count": 0,
            "seed_count": 0,
            "fragile_tail_count": 0,
            "support_candidate_count": 0,
            "drop_candidate_count": 0,
            "B_actual": 0,
            "fallback_reason": exc.__class__.__name__,
            "component_count_before": 0,
            "component_count_after": 0,
            "isolated_count_before": 0,
            "isolated_count_after": 0,
            "mean_component_size_before": 0.0,
            "mean_component_size_after": 0.0,
            "largest_component_size_before": 0,
            "largest_component_size_after": 0,
            "protected_core_count": 0,
            "protected_ocr_count": 0,
            "protected_top_attention_count": 0,
            "overlap_with_tag": 0,
            "exact_fill_count": 0,
            "frag_use_context_guard": False,
        })
        return selected


def _sc_core_ratio_for_keep(keep, k64=0.66, k128=0.64, k192=0.60):
    keep = int(keep)
    if keep <= 80:
        ratio = float(k64)
    elif keep <= 160:
        ratio = float(k128)
    else:
        ratio = float(k192)
    return max(0.0, min(1.0, ratio))


def _sc_mass(score, indices):
    if indices is None:
        return 0.0
    if torch.is_tensor(indices):
        if int(indices.numel()) == 0:
            return 0.0
        return float(score[indices.long()].sum().item())
    values = [int(idx) for idx in indices]
    if not values:
        return 0.0
    return float(score[torch.tensor(values, device=score.device, dtype=torch.long)].sum().item())


def _sc_take_top(score, mask, count):
    count = int(count)
    if count <= 0:
        return []
    masked = torch.where(mask.bool(), score.float(), torch.full_like(score.float(), -1.0e9))
    available = int(mask.bool().sum().item())
    if available <= 0:
        return []
    top = torch.topk(masked, k=min(count, available)).indices.tolist()
    return [int(idx) for idx in top if bool(mask[int(idx)].item())]


def _sc_fill_order(scores, selected_set, n):
    order = []
    seen = set(int(idx) for idx in selected_set)
    device = scores[0].device if scores and torch.is_tensor(scores[0]) else None
    for score in scores:
        for idx in torch.argsort(score.float(), descending=True).tolist():
            idx = int(idx)
            if idx not in seen:
                order.append(idx)
                seen.add(idx)
    for idx in range(int(n)):
        if idx not in seen:
            order.append(idx)
            seen.add(idx)
    del device
    return order


def _sc_leaf_ids(meta):
    leaf_id = meta["tag_leaf_id"].long()
    if int((leaf_id >= 0).sum().item()) > 0:
        return leaf_id
    return meta["tag_cell_id"].long()


def _sc_allocate_leaf_quotas(
    leaf_id,
    risk,
    core_mask,
    excluded_mask,
    tail_budget,
    *,
    sc_core_penalty_eta=0.50,
    sc_leaf_tau=1.0,
    sc_max_quota_shift=2,
):
    tail_budget = int(max(0, tail_budget))
    valid = leaf_id >= 0
    leaves = [int(x) for x in torch.unique(leaf_id[valid]).tolist()] if int(valid.sum().item()) else []
    records = []
    for lid in leaves:
        leaf_mask = leaf_id == int(lid)
        available_mask = leaf_mask & (~core_mask.bool()) & (~excluded_mask.bool())
        available = int(available_mask.sum().item())
        if available <= 0:
            continue
        core_count = int((leaf_mask & core_mask.bool()).sum().item())
        risk_mass = float(risk[available_mask].sum().item())
        priority = risk_mass / ((1.0 + float(core_count)) ** float(sc_core_penalty_eta))
        records.append(
            {
                "leaf": lid,
                "available": available,
                "priority": max(0.0, priority),
                "quota": 0,
                "frac": 0.0,
            }
        )
    if not records or tail_budget <= 0:
        return {}, records
    priority_sum = sum((rec["priority"] ** float(sc_leaf_tau)) for rec in records)
    if priority_sum <= 0.0:
        priority_sum = float(sum(rec["available"] for rec in records))
        for rec in records:
            rec["priority"] = float(rec["available"])
    cap = int(math.ceil(tail_budget / max(1, len(records))) + max(0, int(sc_max_quota_shift)))
    cap = max(1, cap)
    used = 0
    for rec in records:
        weight = (rec["priority"] ** float(sc_leaf_tau)) / max(priority_sum, 1.0e-12)
        raw = weight * float(tail_budget)
        quota = min(int(math.floor(raw)), rec["available"], cap)
        rec["quota"] = max(0, quota)
        rec["frac"] = raw - math.floor(raw)
        used += rec["quota"]
    remaining = max(0, tail_budget - used)
    while remaining > 0:
        progressed = False
        for rec in sorted(records, key=lambda x: (x["frac"], x["priority"], x["available"]), reverse=True):
            if rec["quota"] >= min(rec["available"], cap):
                continue
            rec["quota"] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return {int(rec["leaf"]): int(rec["quota"]) for rec in records}, records


def _sc_tag_log(diag):
    print(
        "[SC-TAG] "
        f"sc_core_ratio={float(diag['core_ratio']):.4f} "
        f"sc_core_count={int(diag['core_count'])} "
        f"sc_tail_count={int(diag['tail_count'])} "
        f"sc_leaf_count={int(diag['leaf_count'])} "
        f"sc_core_holov_mass={float(diag['core_holov_mass']):.6f} "
        f"sc_tail_tag_mass={float(diag['tail_tag_mass']):.6f} "
        f"sc_tail_risk_mass={float(diag['tail_risk_mass']):.6f} "
        f"sc_tail_detail_mass={float(diag['tail_detail_mass']):.6f} "
        f"sc_tail_ocr_mass={float(diag['tail_ocr_mass']):.6f} "
        f"sc_exact_fill_count={int(diag['exact_fill_count'])} "
        f"sc_max_leaf_quota={int(diag['max_leaf_quota'])} "
        f"sc_mean_leaf_quota={float(diag['mean_leaf_quota']):.3f} "
        f"sc_core_leaf_coverage={float(diag['core_leaf_coverage']):.4f}",
        flush=True,
    )


def _sc_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    sc_core_ratio_k64=0.66,
    sc_core_ratio_k128=0.64,
    sc_core_ratio_k192=0.60,
    sc_core_penalty_eta=0.50,
    sc_leaf_tau=1.0,
    sc_max_quota_shift=2,
    sc_ocr_anchor_ratio=0.05,
    sc_stripe_count=3,
):
    del tag_max_quota_shift
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("sc_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _sc_tag_log(
            {
                "core_ratio": 1.0,
                "core_count": int(selected.numel()),
                "tail_count": 0,
                "leaf_count": 1,
                "core_holov_mass": _sc_mass(image_attention.float(), selected),
                "tail_tag_mass": 0.0,
                "tail_risk_mass": 0.0,
                "tail_detail_mass": 0.0,
                "tail_ocr_mass": 0.0,
                "exact_fill_count": 0,
                "max_leaf_quota": 0,
                "mean_leaf_quota": 0.0,
                "core_leaf_coverage": 1.0,
            }
        )
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=2,
                tag_stripe_count=int(sc_stripe_count or tag_stripe_count),
                return_metadata=True,
            )
            tag_score = _minmax(meta["tag_score"].float(), esp=esp)
            holov_score = _minmax(meta["holov_score"].float(), esp=esp)
            detail = _minmax(meta["tag_detail"].float(), esp=esp)
            ocr = _minmax(meta["tag_ocr"].float(), esp=esp)
            leaf_id = _sc_leaf_ids(meta)
            risk = _minmax(0.55 * tag_score + 0.25 * detail + 0.20 * ocr, esp=esp)
            core_ratio = _sc_core_ratio_for_keep(
                keep,
                k64=sc_core_ratio_k64,
                k128=sc_core_ratio_k128,
                k192=sc_core_ratio_k192,
            )
            core_count = max(0, min(keep, int(round(float(keep) * core_ratio))))
            core = _sc_take_top(holov_score, torch.ones(n, device=image_token.device, dtype=torch.bool), core_count)
            core_set = set(core)
            core_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            if core:
                core_mask[torch.tensor(core, device=image_token.device, dtype=torch.long)] = True

            tail_budget = max(0, keep - len(core_set))
            selected_set = set(core_set)
            excluded_mask = core_mask.clone()
            anchor_budget = min(
                tail_budget,
                min(8, int(round(0.08 * float(tail_budget)))),
                max(0, int(round(float(sc_ocr_anchor_ratio) * float(tail_budget)))),
            )
            stripe_mask = meta["is_stripe"].bool() if "is_stripe" in meta else torch.zeros(n, device=image_token.device, dtype=torch.bool)
            anchor_mask = (~core_mask) & (stripe_mask | (ocr >= torch.quantile(ocr, 0.85)))
            anchor_score = _minmax(0.60 * ocr + 0.40 * detail, esp=esp)
            anchors = _sc_take_top(anchor_score, anchor_mask, anchor_budget)
            for idx in anchors:
                selected_set.add(int(idx))
            if anchors:
                excluded_mask[torch.tensor(anchors, device=image_token.device, dtype=torch.long)] = True

            quota_budget = max(0, tail_budget - len([idx for idx in anchors if idx not in core_set]))
            quotas, records = _sc_allocate_leaf_quotas(
                leaf_id,
                risk,
                core_mask,
                excluded_mask,
                quota_budget,
                sc_core_penalty_eta=sc_core_penalty_eta,
                sc_leaf_tau=sc_leaf_tau,
                sc_max_quota_shift=sc_max_quota_shift,
            )
            for lid, quota in sorted(quotas.items(), key=lambda item: item[1], reverse=True):
                if len(selected_set) >= keep:
                    break
                if int(quota) <= 0:
                    continue
                candidate_mask = (leaf_id == int(lid)) & (~core_mask)
                for idx in _sc_take_top(tag_score, candidate_mask, int(quota)):
                    if idx in selected_set:
                        continue
                    selected_set.add(idx)
                    if len(selected_set) >= keep:
                        break

            exact_fill_count = 0
            if len(selected_set) > keep:
                tail = [idx for idx in selected_set if idx not in core_set]
                tail_keep = max(0, keep - len(core_set))
                tail = sorted(tail, key=lambda idx: float(tag_score[int(idx)].item()), reverse=True)[:tail_keep]
                selected_set = set(core_set) | set(tail)
            if len(selected_set) < keep:
                before = len(selected_set)
                for idx in _sc_fill_order([tag_score, holov_score, image_attention.float()], selected_set, n):
                    selected_set.add(int(idx))
                    if len(selected_set) >= keep:
                        break
                exact_fill_count = max(0, len(selected_set) - before)
            selected = torch.tensor(sorted(selected_set), device=image_token.device, dtype=torch.long)
            if int(selected.numel()) != keep:
                selected = _sota_select_fixed(tag_score, keep, image_attention, selected.tolist())
            tail_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            tail_indices = [int(idx) for idx in selected.tolist() if int(idx) not in core_set]
            if tail_indices:
                tail_mask[torch.tensor(tail_indices, device=image_token.device, dtype=torch.long)] = True
            valid_leaf_count = int(torch.unique(leaf_id[leaf_id >= 0]).numel()) if int((leaf_id >= 0).sum().item()) else 1
            core_leaf_count = int(torch.unique(leaf_id[core_mask & (leaf_id >= 0)]).numel()) if int((core_mask & (leaf_id >= 0)).sum().item()) else 0
            quota_values = [int(rec["quota"]) for rec in records]
            diag = {
                "core_ratio": core_ratio,
                "core_count": len(core_set),
                "tail_count": int(tail_mask.sum().item()),
                "leaf_count": valid_leaf_count,
                "core_holov_mass": _sc_mass(holov_score, torch.tensor(list(core_set), device=image_token.device, dtype=torch.long)),
                "tail_tag_mass": _sc_mass(tag_score, tail_mask.nonzero(as_tuple=False).flatten()),
                "tail_risk_mass": _sc_mass(risk, tail_mask.nonzero(as_tuple=False).flatten()),
                "tail_detail_mass": _sc_mass(detail, tail_mask.nonzero(as_tuple=False).flatten()),
                "tail_ocr_mass": _sc_mass(ocr, tail_mask.nonzero(as_tuple=False).flatten()),
                "exact_fill_count": exact_fill_count,
                "max_leaf_quota": max(quota_values) if quota_values else 0,
                "mean_leaf_quota": sum(quota_values) / max(1, len(quota_values)),
                "core_leaf_coverage": core_leaf_count / max(1, valid_leaf_count),
            }
        _sota_log("sc_tag", keep, selected, tag_score, exact_fill_count, started, "none")
        _sc_tag_log(diag)
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("sc_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _sc_tag_log(
            {
                "core_ratio": 0.0,
                "core_count": 0,
                "tail_count": int(selected.numel()),
                "leaf_count": 0,
                "core_holov_mass": 0.0,
                "tail_tag_mass": 0.0,
                "tail_risk_mass": 0.0,
                "tail_detail_mass": 0.0,
                "tail_ocr_mass": 0.0,
                "exact_fill_count": int(selected.numel()),
                "max_leaf_quota": 0,
                "mean_leaf_quota": 0.0,
                "core_leaf_coverage": 0.0,
            }
        )
        return selected


def _drc_value_for_keep(keep, k64, k128, k192):
    keep = int(keep)
    if keep <= 80:
        value = k64
    elif keep <= 160:
        value = k128
    else:
        value = k192
    return max(0, int(round(float(value))))


def _drc_masked_topk(score, mask, count):
    count = int(count)
    if count <= 0:
        return []
    mask = mask.bool()
    available = int(mask.sum().item())
    if available <= 0:
        return []
    masked = torch.where(mask, score.float(), torch.full_like(score.float(), -1.0e9))
    return [int(idx) for idx in torch.topk(masked, k=min(count, available)).indices.tolist() if bool(mask[int(idx)].item())]


def _drc_feature_normalize(image_token, esp=1e-6):
    token = image_token.float()
    return token / token.norm(dim=1, keepdim=True).clamp_min(float(esp))


def _drc_similarity01(lhs, rhs):
    if int(lhs.numel()) == 0 or int(rhs.numel()) == 0:
        return torch.empty((int(lhs.shape[0]), 0), device=lhs.device, dtype=lhs.dtype)
    return ((lhs @ rhs.transpose(0, 1)).clamp(-1.0, 1.0) + 1.0) * 0.5


def _drc_build_anchor_prototypes(anchor_indices, tag_score, cell_id, proto_max):
    proto_max = max(1, int(proto_max))
    anchors = [int(idx) for idx in anchor_indices]
    if not anchors:
        return []
    top_count = min(len(anchors), min(48, proto_max))
    top_anchor = sorted(anchors, key=lambda idx: float(tag_score[int(idx)].item()), reverse=True)[:top_count]
    chosen = []
    seen = set()
    for idx in top_anchor:
        if idx not in seen:
            chosen.append(idx)
            seen.add(idx)
        if len(chosen) >= proto_max:
            return chosen
    per_cell = {}
    for idx in anchors:
        cid = int(cell_id[int(idx)].item())
        old = per_cell.get(cid)
        if old is None or float(tag_score[int(idx)].item()) > float(tag_score[int(old)].item()):
            per_cell[cid] = idx
    for _cid, idx in sorted(per_cell.items(), key=lambda item: float(tag_score[int(item[1])].item()), reverse=True):
        if idx not in seen:
            chosen.append(int(idx))
            seen.add(int(idx))
        if len(chosen) >= proto_max:
            break
    return chosen


def _drc_cell_coverage(cell_id, selected_mask):
    offset = cell_id.long() + 1
    max_id = int(offset.max().item()) if int(offset.numel()) else 0
    counts = torch.bincount(offset.clamp_min(0), weights=selected_mask.float(), minlength=max_id + 1)
    return 1.0 / (1.0 + counts[offset.clamp_min(0)].float())


def _drc_log(diag):
    print(
        "[DRC-TAG] "
        f"drc_anchor_count={int(diag['anchor_count'])} "
        f"drc_complement_count={int(diag['complement_count'])} "
        f"drc_candidate_pool_size={int(diag['candidate_pool_size'])} "
        f"drc_anchor_proto_count={int(diag['anchor_proto_count'])} "
        f"drc_quality_quantile={float(diag['quality_quantile']):.3f} "
        f"drc_mean_quality_selected_comp={float(diag['mean_quality_selected_comp']):.6f} "
        f"drc_mean_novelty_to_anchor={float(diag['mean_novelty_to_anchor']):.6f} "
        f"drc_mean_mutual_similarity_comp={float(diag['mean_mutual_similarity_comp']):.6f} "
        f"drc_max_mutual_similarity_comp={float(diag['max_mutual_similarity_comp']):.6f} "
        f"drc_mean_coverage_comp={float(diag['mean_coverage_comp']):.6f} "
        f"drc_exact_fill_count={int(diag['exact_fill_count'])} "
        f"drc_alpha_quality={float(diag['alpha_quality']):.3f} "
        f"drc_beta_novelty={float(diag['beta_novelty']):.3f} "
        f"drc_gamma_coverage={float(diag['gamma_coverage']):.3f}",
        flush=True,
    )


def _drc_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    drc_comp_k64=6,
    drc_comp_k128=16,
    drc_comp_k192=20,
    drc_pool_k64=64,
    drc_pool_k128=96,
    drc_pool_k192=128,
    drc_alpha_quality=0.45,
    drc_beta_novelty=0.40,
    drc_gamma_coverage=0.15,
    drc_anchor_proto_max=64,
    drc_quality_quantile=0.40,
    drc_use_sim_cap=False,
    drc_sim_cap=0.88,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("drc_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _drc_log(
            {
                "anchor_count": int(selected.numel()),
                "complement_count": 0,
                "candidate_pool_size": 0,
                "anchor_proto_count": 0,
                "quality_quantile": drc_quality_quantile,
                "mean_quality_selected_comp": 0.0,
                "mean_novelty_to_anchor": 0.0,
                "mean_mutual_similarity_comp": 0.0,
                "max_mutual_similarity_comp": 0.0,
                "mean_coverage_comp": 0.0,
                "exact_fill_count": 0,
                "alpha_quality": drc_alpha_quality,
                "beta_novelty": drc_beta_novelty,
                "gamma_coverage": drc_gamma_coverage,
            }
        )
        return selected
    try:
        with torch.no_grad():
            comp_target = min(
                keep - 1,
                _drc_value_for_keep(keep, drc_comp_k64, drc_comp_k128, drc_comp_k192),
            )
            anchor_keep = max(1, keep - comp_target)
            tag_anchor, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                anchor_keep,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            tag_score = _minmax(meta["tag_score"].float(), esp=esp)
            holov_score = _minmax(meta["holov_score"].float(), esp=esp)
            cell_id = meta["tag_cell_id"].long()
            anchor_list = [int(idx) for idx in tag_anchor.tolist()]
            anchor_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            if anchor_list:
                anchor_mask[torch.tensor(anchor_list, device=image_token.device, dtype=torch.long)] = True

            norm = _minmax(image_token.float().norm(dim=1), esp=esp)
            local_attn = _sota_local_mean(holov_score, 3)
            quality = _minmax(0.60 * holov_score + 0.25 * norm + 0.15 * local_attn, esp=esp)

            proto = _drc_build_anchor_prototypes(
                anchor_list,
                tag_score,
                cell_id,
                drc_anchor_proto_max,
            )
            z = _drc_feature_normalize(image_token, esp=esp)
            if proto:
                proto_ids = torch.tensor(proto, device=image_token.device, dtype=torch.long)
                sim_anchor01 = _drc_similarity01(z, z[proto_ids]).max(dim=1).values
            else:
                sim_anchor01 = torch.zeros(n, device=image_token.device)
            novelty_anchor = (1.0 - sim_anchor01).clamp(0.0, 1.0)

            selected_mask = anchor_mask.clone()
            coverage = _drc_cell_coverage(cell_id, selected_mask)
            q = max(0.0, min(0.95, float(drc_quality_quantile)))
            threshold = torch.quantile(quality, q)
            candidate_mask = (~anchor_mask) & (quality >= threshold)
            if int(candidate_mask.sum().item()) < max(1, comp_target):
                q = 0.30
                threshold = torch.quantile(quality, q)
                candidate_mask = (~anchor_mask) & (quality >= threshold)
            if _as_bool_like(drc_use_sim_cap):
                candidate_mask = candidate_mask & (sim_anchor01 <= float(drc_sim_cap))
                if int(candidate_mask.sum().item()) < max(1, comp_target):
                    candidate_mask = (~anchor_mask) & (quality >= threshold)

            pool_target = max(
                comp_target,
                _drc_value_for_keep(keep, drc_pool_k64, drc_pool_k128, drc_pool_k192),
            )
            pre_score = _minmax(
                float(drc_alpha_quality) * quality
                + float(drc_beta_novelty) * novelty_anchor
                + float(drc_gamma_coverage) * coverage,
                esp=esp,
            )
            pool = []
            seen_pool = set()
            per_score_count = max(comp_target, int(math.ceil(pool_target / 3.0)))
            for score in [quality, novelty_anchor, coverage, pre_score]:
                for idx in _drc_masked_topk(score, candidate_mask, per_score_count):
                    if idx not in seen_pool:
                        pool.append(idx)
                        seen_pool.add(idx)
                    if len(pool) >= pool_target:
                        break
                if len(pool) >= pool_target:
                    break
            if len(pool) < pool_target:
                for idx in _drc_masked_topk(pre_score, ~anchor_mask, pool_target):
                    if idx not in seen_pool:
                        pool.append(idx)
                        seen_pool.add(idx)
                    if len(pool) >= pool_target:
                        break

            complement = []
            comp_sim01 = torch.zeros(n, device=image_token.device)
            pool_ids = torch.tensor(pool, device=image_token.device, dtype=torch.long) if pool else torch.empty(0, device=image_token.device, dtype=torch.long)
            pool_alive = torch.ones(int(pool_ids.numel()), device=image_token.device, dtype=torch.bool)
            for _step in range(comp_target):
                if int(pool_alive.sum().item()) <= 0:
                    break
                dynamic_coverage = _drc_cell_coverage(cell_id, selected_mask)
                dynamic_novelty = (1.0 - torch.maximum(sim_anchor01, comp_sim01)).clamp(0.0, 1.0)
                dynamic_score = (
                    float(drc_alpha_quality) * quality
                    + float(drc_beta_novelty) * dynamic_novelty
                    + float(drc_gamma_coverage) * dynamic_coverage
                )
                pool_score = torch.where(pool_alive, dynamic_score[pool_ids], torch.full_like(pool_ids.float(), -1.0e9))
                best_pos = int(torch.argmax(pool_score).item())
                if not bool(pool_alive[best_pos].item()) or not torch.isfinite(pool_score[best_pos]):
                    break
                best_idx = int(pool_ids[best_pos].item())
                complement.append(best_idx)
                selected_mask[best_idx] = True
                pool_alive[best_pos] = False
                sim_new = _drc_similarity01(z, z[best_idx : best_idx + 1]).view(-1)
                comp_sim01 = torch.maximum(comp_sim01, sim_new)

            selected_seed = anchor_list + complement
            exact_fill_count = max(0, keep - len(set(selected_seed)))
            final_score = _minmax(
                float(drc_alpha_quality) * quality
                + float(drc_beta_novelty) * (1.0 - torch.maximum(sim_anchor01, comp_sim01)).clamp(0.0, 1.0)
                + float(drc_gamma_coverage) * _drc_cell_coverage(cell_id, selected_mask),
                esp=esp,
            )
            selected = _sota_select_fixed(final_score, keep, image_attention, selected_seed)

            comp_tensor = torch.tensor(complement, device=image_token.device, dtype=torch.long)
            if int(comp_tensor.numel()) > 0:
                mean_quality = float(quality[comp_tensor].mean().item())
                mean_novelty = float(novelty_anchor[comp_tensor].mean().item())
                mean_cov = float(coverage[comp_tensor].mean().item())
            else:
                mean_quality = 0.0
                mean_novelty = 0.0
                mean_cov = 0.0
            if int(comp_tensor.numel()) > 1:
                comp_z = z[comp_tensor]
                sim = _drc_similarity01(comp_z, comp_z)
                eye = torch.eye(int(comp_tensor.numel()), device=image_token.device, dtype=torch.bool)
                off_diag = sim[~eye]
                mean_mutual = float(off_diag.mean().item()) if int(off_diag.numel()) else 0.0
                max_mutual = float(off_diag.max().item()) if int(off_diag.numel()) else 0.0
            else:
                mean_mutual = 0.0
                max_mutual = 0.0

            diag = {
                "anchor_count": len(anchor_list),
                "complement_count": len(complement),
                "candidate_pool_size": len(pool),
                "anchor_proto_count": len(proto),
                "quality_quantile": q,
                "mean_quality_selected_comp": mean_quality,
                "mean_novelty_to_anchor": mean_novelty,
                "mean_mutual_similarity_comp": mean_mutual,
                "max_mutual_similarity_comp": max_mutual,
                "mean_coverage_comp": mean_cov,
                "exact_fill_count": exact_fill_count,
                "alpha_quality": drc_alpha_quality,
                "beta_novelty": drc_beta_novelty,
                "gamma_coverage": drc_gamma_coverage,
            }
        _sota_log("drc_tag", keep, selected, final_score, len(complement), started, "none")
        _drc_log(diag)
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("drc_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _drc_log(
            {
                "anchor_count": 0,
                "complement_count": 0,
                "candidate_pool_size": 0,
                "anchor_proto_count": 0,
                "quality_quantile": drc_quality_quantile,
                "mean_quality_selected_comp": 0.0,
                "mean_novelty_to_anchor": 0.0,
                "mean_mutual_similarity_comp": 0.0,
                "max_mutual_similarity_comp": 0.0,
                "mean_coverage_comp": 0.0,
                "exact_fill_count": int(selected.numel()),
                "alpha_quality": drc_alpha_quality,
                "beta_novelty": drc_beta_novelty,
                "gamma_coverage": drc_gamma_coverage,
            }
        )
        return selected


def _hq_tag_score_components(
    image_token,
    image_attention,
    *,
    esp=1e-6,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    text_features=None,
):
    attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
    token = image_token.float()
    norm = _minmax(token.norm(dim=1), esp=esp)
    local_attn = _sota_local_mean(attn, 3)
    local_norm = _sota_local_mean(norm, 3)
    detail = _minmax(
        _sota_grid_gradient(attn)
        + _sota_grid_gradient(norm)
        + (norm - local_norm).abs(),
        esp=esp,
    )
    hetero = _minmax((attn - local_attn).abs() + detail, esp=esp)
    ocr = _minmax(_sota_grid_gradient(attn + norm) + detail, esp=esp)
    query = _tag_query_score(token, text_features, esp=esp)
    risk = _minmax(
        0.55 * attn
        + float(tag_detail_weight) * detail
        + float(tag_hetero_weight) * hetero
        + float(tag_ocr_weight) * ocr
        + float(tag_query_weight) * query,
        esp=esp,
    )
    tag_score = _minmax(0.70 * attn + 0.30 * risk + 0.15 * detail, esp=esp)
    return tag_score, detail, ocr


def _hq_normalize_1d(values, norm_type="rank", esp=1e-6):
    values = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if int(values.numel()) <= 0:
        return values
    if int(values.numel()) == 1:
        return torch.ones_like(values.float())
    norm_type = str(norm_type or "rank").lower()
    if norm_type == "rank":
        order = torch.argsort(values, descending=True)
        normalized = torch.zeros_like(values.float())
        normalized[order] = torch.linspace(1.0, 0.0, steps=int(values.numel()), device=values.device)
        return normalized
    return _minmax(values, esp=esp)


def _hq_mean(score, indices):
    if indices is None or int(indices.numel()) == 0:
        return 0.0
    return float(score[indices.long()].float().mean().item())


def _hq_log(diag):
    print(
        "[HQ-TAG] "
        f"hq_lambda={float(diag['lambda']):.3f} "
        f"hq_norm={diag['norm']} "
        f"hq_safety_floor_ratio={float(diag['safety_floor_ratio']):.3f} "
        f"hq_quota_preserved={'true' if bool(diag['quota_preserved']) else 'false'} "
        f"hq_crop_count={int(diag['crop_count'])} "
        f"hq_quota_sum={int(diag['quota_sum'])} "
        f"hq_min_crop_quota={int(diag['min_crop_quota'])} "
        f"hq_max_crop_quota={int(diag['max_crop_quota'])} "
        f"hq_overlap_with_holov={float(diag['overlap_with_holov']):.6f} "
        f"hq_changed_count={int(diag['changed_count'])} "
        f"hq_mean_holov_score_selected={float(diag['mean_holov_score_selected']):.6f} "
        f"hq_mean_tag_score_selected={float(diag['mean_tag_score_selected']):.6f} "
        f"hq_mean_fused_score_selected={float(diag['mean_fused_score_selected']):.6f} "
        f"hq_exact_fill_count={int(diag['exact_fill_count'])}",
        flush=True,
    )


def _hq_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    hq_lambda=0.25,
    hq_norm="rank",
    hq_safety_floor_ratio=0.0,
    text_features=None,
):
    del tag_root_grid, tag_max_leaf_count, tag_max_split_depth, tag_core_ratio
    del tag_use_ocr_safe, tag_min_leaf_tokens, tag_max_quota_shift, tag_stripe_count
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("hq_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _hq_log(
            {
                "lambda": hq_lambda,
                "norm": str(hq_norm or "rank").lower(),
                "safety_floor_ratio": hq_safety_floor_ratio,
                "quota_preserved": True,
                "crop_count": 1,
                "quota_sum": int(selected.numel()),
                "min_crop_quota": int(selected.numel()),
                "max_crop_quota": int(selected.numel()),
                "overlap_with_holov": 1.0,
                "changed_count": 0,
                "mean_holov_score_selected": _hq_mean(image_attention.float(), selected),
                "mean_tag_score_selected": _hq_mean(image_attention.float(), selected),
                "mean_fused_score_selected": _hq_mean(image_attention.float(), selected),
                "exact_fill_count": 0,
            }
        )
        return selected
    try:
        with torch.no_grad():
            ranges, _patch_scores, allocated, _token_scores = _holov_patch_state(
                image_token,
                image_attention,
                num_patches,
                keep,
                esp=esp,
            )
            holov_score = torch.nan_to_num(image_attention.float(), nan=0.0, posinf=0.0, neginf=0.0)
            tag_score, _detail, _ocr = _hq_tag_score_components(
                image_token,
                image_attention,
                esp=esp,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                text_features=text_features,
            )
            lam = max(0.0, min(1.0, float(hq_lambda)))
            norm_type = str(hq_norm or "rank").lower()
            safety_floor = max(0.0, min(1.0, float(hq_safety_floor_ratio)))
            fused_score = torch.full((n,), float("-inf"), device=image_token.device, dtype=torch.float32)
            selected = []
            holov_selected = []
            per_crop_counts = []
            exact_fill_count = 0
            for patch_idx, (start, end) in enumerate(ranges):
                quota = int(allocated[patch_idx].item()) if patch_idx < int(allocated.numel()) else 0
                patch_size = int(end - start)
                if quota <= 0 or patch_size <= 0:
                    per_crop_counts.append(0)
                    continue
                quota = min(quota, patch_size)
                ids = torch.arange(start, end, device=image_token.device, dtype=torch.long)
                h_patch = holov_score[ids]
                t_patch = tag_score[ids]
                h_norm = _hq_normalize_1d(h_patch, norm_type=norm_type, esp=esp)
                t_norm = _hq_normalize_1d(t_patch, norm_type=norm_type, esp=esp)
                f_patch = (1.0 - lam) * h_norm + lam * t_norm
                fused_score[ids] = f_patch
                h_top = torch.topk(h_patch, k=quota).indices
                holov_selected.extend(int(idx) for idx in ids[h_top].tolist())
                if safety_floor > 0.0 and quota > 1:
                    floor_n = max(0, min(quota, int(math.ceil(safety_floor * quota))))
                    core_pos = torch.topk(h_patch, k=floor_n).indices if floor_n > 0 else torch.empty(0, device=image_token.device, dtype=torch.long)
                    chosen = [int(idx) for idx in ids[core_pos].tolist()]
                    if floor_n < quota:
                        mask = torch.ones(patch_size, device=image_token.device, dtype=torch.bool)
                        if int(core_pos.numel()) > 0:
                            mask[core_pos.long()] = False
                        tail_ids = ids[mask]
                        tail_scores = f_patch[mask]
                        tail_pos = torch.topk(tail_scores, k=min(quota - floor_n, int(tail_ids.numel()))).indices
                        chosen.extend(int(idx) for idx in tail_ids[tail_pos].tolist())
                else:
                    top_pos = torch.topk(f_patch, k=quota).indices
                    chosen = [int(idx) for idx in ids[top_pos].tolist()]
                selected.extend(chosen)
                per_crop_counts.append(len(set(chosen)))

            selected = _dedupe_preserve_order(selected)
            if len(selected) < keep:
                exact_fill_count = keep - len(selected)
                selected = _sota_select_fixed(holov_score, keep, image_attention, selected).tolist()
            elif len(selected) > keep:
                selected_tensor = torch.tensor(selected, device=image_token.device, dtype=torch.long)
                selected = [int(idx) for idx in selected_tensor[torch.topk(fused_score[selected_tensor], k=keep).indices].tolist()]
            selected_tensor = torch.tensor(sorted(set(selected))[:keep], device=image_token.device, dtype=torch.long)
            if int(selected_tensor.numel()) != keep:
                exact_fill_count += abs(keep - int(selected_tensor.numel()))
                selected_tensor = _sota_select_fixed(holov_score, keep, image_attention, selected_tensor.tolist())

            selected_set = set(int(idx) for idx in selected_tensor.tolist())
            holov_set = set(int(idx) for idx in holov_selected)
            overlap = len(selected_set & holov_set) / max(1, keep)
            quota_values = [
                min(int(allocated[idx].item()), int(end - start))
                for idx, (start, end) in enumerate(ranges)
                if idx < int(allocated.numel()) and int(allocated[idx].item()) > 0
            ]
            quota_preserved = (
                int(selected_tensor.numel()) == keep
                and exact_fill_count == 0
                and len(per_crop_counts) == len(ranges)
                and all(
                    int(count) == min(int(allocated[idx].item()) if idx < int(allocated.numel()) else 0, int(ranges[idx][1] - ranges[idx][0]))
                    for idx, count in enumerate(per_crop_counts)
                    if (int(allocated[idx].item()) if idx < int(allocated.numel()) else 0) > 0
                )
            )
            diag = {
                "lambda": lam,
                "norm": norm_type,
                "safety_floor_ratio": safety_floor,
                "quota_preserved": quota_preserved,
                "crop_count": len(ranges),
                "quota_sum": int(sum(quota_values)),
                "min_crop_quota": min(quota_values) if quota_values else 0,
                "max_crop_quota": max(quota_values) if quota_values else 0,
                "overlap_with_holov": overlap,
                "changed_count": keep - len(selected_set & holov_set),
                "mean_holov_score_selected": _hq_mean(holov_score, selected_tensor),
                "mean_tag_score_selected": _hq_mean(tag_score, selected_tensor),
                "mean_fused_score_selected": _hq_mean(fused_score, selected_tensor),
                "exact_fill_count": exact_fill_count,
            }
        _sota_log("hq_tag", keep, selected_tensor, fused_score, diag["changed_count"], started, "none")
        _hq_log(diag)
        return selected_tensor
    except Exception as exc:
        selected = _holov_select_indices(image_token, image_attention, num_patches, keep, esp=esp)
        if int(selected.numel()) != keep:
            selected = _sota_select_fixed(image_attention.float(), keep, image_attention, selected.tolist())
        _sota_log("hq_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _hq_log(
            {
                "lambda": hq_lambda,
                "norm": str(hq_norm or "rank").lower(),
                "safety_floor_ratio": hq_safety_floor_ratio,
                "quota_preserved": False,
                "crop_count": 0,
                "quota_sum": int(selected.numel()),
                "min_crop_quota": 0,
                "max_crop_quota": 0,
                "overlap_with_holov": 1.0,
                "changed_count": 0,
                "mean_holov_score_selected": _hq_mean(image_attention.float(), selected),
                "mean_tag_score_selected": _hq_mean(image_attention.float(), selected),
                "mean_fused_score_selected": _hq_mean(image_attention.float(), selected),
                "exact_fill_count": 0,
            }
        )
        return selected


def _mars_tag_safe_thresholds(keep):
    keep = int(keep)
    if keep <= 80:
        return 0.65, 2.00, 4, 2, 4
    if keep <= 160:
        return 0.55, 1.75, 8, 4, 8
    return 0.50, 1.50, 12, 6, 12


def _mars_count_coverage(ids, selected_mask):
    ids = ids.long()
    offset = ids + 1
    max_id = int(offset.max().item()) if offset.numel() else 0
    counts = torch.bincount(offset.clamp_min(0), weights=selected_mask.float(), minlength=max_id + 1)
    return 1.0 / (1.0 + counts[offset.clamp_min(0)].float())


def _mars_build_swap_plan(
    selected,
    meta,
    global_score,
    noise_score,
    density_score,
    coverage_score,
    stable_score,
    *,
    keep,
    tail_ratio,
    holov_rank_limit,
    max_swap,
    repair_gain_margin,
    eps_tag,
    eps_detail,
    eps_ocr,
):
    n = int(global_score.numel())
    selected_mask = torch.zeros(n, device=global_score.device, dtype=torch.bool)
    for idx in selected.tolist():
        selected_mask[int(idx)] = True
    tag_score = meta["tag_score"].float()
    detail = meta["tag_detail"].float()
    ocr = meta["tag_ocr"].float()
    tag_rank = meta["tag_rank"].float()
    holov_rank = meta["holov_rank"].float()
    is_core = meta["is_core"].bool()
    is_stripe = meta["is_stripe"].bool()

    victim_mask = selected_mask & (~is_core) & (~is_stripe) & (tag_rank > float(tail_ratio) * float(keep))
    candidate_mask = (~selected_mask) & (holov_rank <= float(holov_rank_limit))
    victim_indices = torch.nonzero(victim_mask, as_tuple=False).view(-1)
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
    if victim_indices.numel() == 0 or candidate_indices.numel() == 0:
        return []

    sat_weight = 0.34 if int(keep) >= 180 else 0.20
    victim_liability = (
        0.30 * noise_score
        + 0.25 * (1.0 - global_score)
        + 0.15 * (1.0 - stable_score)
        + 0.10 * (tag_rank.float() / max(1.0, float(keep)))
        + sat_weight * (1.0 - coverage_score)
    )
    candidate_utility = (
        0.35 * global_score
        + 0.20 * (1.0 - noise_score)
        + 0.15 * density_score
        + 0.15 * coverage_score
        + 0.15 * stable_score
    )
    victim_order = sorted(victim_indices.tolist(), key=lambda idx: float(victim_liability[int(idx)].item()), reverse=True)
    candidate_order = sorted(candidate_indices.tolist(), key=lambda idx: float(candidate_utility[int(idx)].item()), reverse=True)
    victim_order = victim_order[: min(len(victim_order), max(16, int(max_swap) * 6))]
    candidate_order = candidate_order[: min(len(candidate_order), max(32, int(max_swap) * 10))]

    proposals = []
    for victim in victim_order:
        for candidate in candidate_order:
            gain = (
                0.35 * (float(global_score[candidate].item()) - float(global_score[victim].item()))
                + 0.25 * (float(noise_score[victim].item()) - float(noise_score[candidate].item()))
                + 0.15 * (float(density_score[candidate].item()) - float(density_score[victim].item()))
                + 0.15 * (float(coverage_score[candidate].item()) - float(coverage_score[victim].item()))
                + 0.10 * (float(stable_score[candidate].item()) - float(stable_score[victim].item()))
                - 0.20 * max(0.0, float(tag_score[victim].item()) - float(tag_score[candidate].item()))
                - 0.15 * max(0.0, float(detail[victim].item()) - float(detail[candidate].item()))
                - 0.15 * max(0.0, float(ocr[victim].item()) - float(ocr[candidate].item()))
            )
            if gain > float(repair_gain_margin):
                proposals.append((gain, int(victim), int(candidate)))
    proposals.sort(reverse=True, key=lambda item: item[0])

    accepted = []
    used_victims = set()
    used_candidates = set()
    total_tag_loss = 0.0
    total_detail_loss = 0.0
    total_ocr_loss = 0.0
    total_stable_gain = 0.0
    total_noise_drop = 0.0
    for gain, victim, candidate in proposals:
        if len(accepted) >= int(max_swap):
            break
        if victim in used_victims or candidate in used_candidates:
            continue
        tag_loss = max(0.0, float(tag_score[victim].item()) - float(tag_score[candidate].item()))
        detail_loss = max(0.0, float(detail[victim].item()) - float(detail[candidate].item()))
        ocr_loss = max(0.0, float(ocr[victim].item()) - float(ocr[candidate].item()))
        next_tag_loss = total_tag_loss + tag_loss
        next_detail_loss = total_detail_loss + detail_loss
        next_ocr_loss = total_ocr_loss + ocr_loss
        if next_tag_loss > float(eps_tag) * float(keep):
            continue
        if next_detail_loss > float(eps_detail) * float(keep):
            continue
        if next_ocr_loss > float(eps_ocr) * float(keep):
            continue
        accepted.append((victim, candidate, gain))
        used_victims.add(victim)
        used_candidates.add(candidate)
        total_tag_loss = next_tag_loss
        total_detail_loss = next_detail_loss
        total_ocr_loss = next_ocr_loss
        total_stable_gain += float(stable_score[candidate].item()) - float(stable_score[victim].item())
        total_noise_drop += float(noise_score[victim].item()) - float(noise_score[candidate].item())
    if accepted and (total_stable_gain <= 0.0 or total_noise_drop <= 0.0):
        return []
    return accepted


def _mars_tag_safe_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    mars_repair_gain_margin=0.02,
    mars_eps_tag=0.006,
    mars_eps_detail=0.006,
    mars_eps_ocr=0.006,
):
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("mars_tag_safe", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        print(
            "[MARS-TAG-SAFE] mars_swap_count=0 mars_max_swap=0 mars_tail_threshold=0.000 "
            "mars_holov_rank_limit=0 mars_guard_pass=true mars_margin=0.000",
            flush=True,
        )
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches,
                new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            token = image_token.float()
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            norm = _minmax(token.norm(dim=1), esp=esp)
            local_attn = _sota_local_mean(attn, 3)
            local_norm = _sota_local_mean(norm, 3)
            rowcol = _pact_rowcol_bias(attn, esp=esp)
            density = _minmax(attn / (rowcol + float(esp)), esp=esp)
            locality = _minmax(local_attn, esp=esp)
            detail = meta["tag_detail"].float()
            ocr = meta["tag_ocr"].float()
            consensus = torch.minimum(torch.minimum(attn, density), locality)
            global_score = _minmax(
                0.35 * density + 0.25 * locality + 0.20 * attn + 0.20 * norm + 0.30 * consensus,
                esp=esp,
            )
            noise_score = _minmax(
                0.45 * detail
                + 0.30 * (attn - local_attn).abs()
                + 0.15 * (norm - local_norm).abs()
                + 0.10 * (1.0 - density),
                esp=esp,
            )
            holov_rank = meta["holov_rank"].float()
            stable_score = _minmax(1.0 - ((holov_rank - 1.0) / max(1.0, float(n - 1))), esp=esp)
            selected_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            for idx in tag_selected.tolist():
                selected_mask[int(idx)] = True
            leaf_cov = _mars_count_coverage(meta["tag_leaf_id"], selected_mask)
            cell_cov = _mars_count_coverage(meta["tag_cell_id"], selected_mask)
            coverage_score = _minmax(0.5 * leaf_cov + 0.5 * cell_cov, esp=esp)

            tail_ratio, holov_multiplier, max_swap, _target_min, _target_max = _mars_tag_safe_thresholds(keep)
            holov_rank_limit = min(float(n), float(holov_multiplier) * float(keep))
            effective_margin = float(mars_repair_gain_margin)
            swaps = _mars_build_swap_plan(
                tag_selected,
                meta,
                global_score,
                noise_score,
                density,
                coverage_score,
                stable_score,
                keep=keep,
                tail_ratio=tail_ratio,
                holov_rank_limit=holov_rank_limit,
                max_swap=max_swap,
                repair_gain_margin=effective_margin,
                eps_tag=mars_eps_tag,
                eps_detail=mars_eps_detail,
                eps_ocr=mars_eps_ocr,
            )
            if len(swaps) < 2 and effective_margin > 0.01:
                effective_margin = 0.01
                swaps = _mars_build_swap_plan(
                    tag_selected,
                    meta,
                    global_score,
                    noise_score,
                    density,
                    coverage_score,
                    stable_score,
                    keep=keep,
                    tail_ratio=tail_ratio,
                    holov_rank_limit=holov_rank_limit,
                    max_swap=max_swap,
                    repair_gain_margin=effective_margin,
                    eps_tag=mars_eps_tag,
                    eps_detail=mars_eps_detail,
                    eps_ocr=mars_eps_ocr,
                )

            final_set = set(int(idx) for idx in tag_selected.tolist())
            for victim, candidate, _gain in swaps:
                final_set.discard(int(victim))
                final_set.add(int(candidate))
            selected = _sota_select_fixed(meta["tag_score"], keep, image_attention, list(final_set))
            guard_pass = bool(len(selected) == keep and len(set(selected.tolist())) == keep)
        _sota_log("mars_tag_safe", keep, selected, meta["tag_score"], len(swaps), started, "none")
        print(
            "[MARS-TAG-SAFE] "
            f"mars_swap_count={len(swaps)} mars_max_swap={int(max_swap)} "
            f"mars_tail_threshold={tail_ratio:.3f} mars_holov_rank_limit={holov_rank_limit:.3f} "
            f"mars_guard_pass={str(guard_pass).lower()} mars_margin={effective_margin:.3f}",
            flush=True,
        )
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("mars_tag_safe", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        print(
            "[MARS-TAG-SAFE] mars_swap_count=0 mars_max_swap=0 mars_tail_threshold=0.000 "
            "mars_holov_rank_limit=0 mars_guard_pass=false mars_margin=0.000",
            flush=True,
        )
        return selected


def _rank_veto_params(keep, config_name):
    keep = int(keep)
    name = str(config_name or "medium").strip().lower()
    if name not in {"gentle", "medium", "strong", "rescue"}:
        name = "medium"
    table = {
        "gentle": {
            "small": (36, 28, 4, 0.45),
            "mid": (64, 48, 6, 0.40),
            "large": (96, 68, 8, 0.35),
        },
        "medium": {
            "small": (40, 32, 4, 0.45),
            "mid": (72, 56, 8, 0.40),
            "large": (104, 78, 10, 0.35),
        },
        "strong": {
            "small": (44, 36, 6, 0.45),
            "mid": (80, 64, 10, 0.40),
            "large": (112, 88, 12, 0.35),
        },
        "rescue": {
            "small": (56, 48, 8, 0.40),
            "mid": (112, 108, 14, 0.35),
            "large": (168, 152, 18, 0.30),
        },
    }
    bucket = "small" if keep <= 80 else "mid" if keep <= 160 else "large"
    hcore_size, preserve_min, max_replace, protect_top = table[name][bucket]
    return name, int(hcore_size), int(preserve_min), int(max_replace), float(protect_top)


def _rank_veto_mean(score, indices):
    if not indices:
        return 0.0
    idx = torch.tensor(indices, device=score.device, dtype=torch.long)
    if idx.numel() == 0:
        return 0.0
    return float(score[idx].float().mean().item())


def _rank_veto_select_indices(
    tag_selected,
    meta,
    image_attention,
    keep,
    *,
    rank_veto_config="medium",
    rank_veto_detail_protect_q=0.90,
    rank_veto_ocr_protect_q=0.90,
    rank_veto_quality_lambda_h=0.25,
    rank_veto_quality_eps=0.15,
    rank_veto_use_saturation=True,
    esp=1e-6,
):
    device = tag_selected.device
    n = int(meta["tag_score"].numel())
    config_name, hcore_size, preserve_min, max_replace, protect_top_ratio = _rank_veto_params(
        keep, rank_veto_config
    )
    hcore_size = max(1, min(int(hcore_size), n))
    preserve_min = max(0, min(int(preserve_min), hcore_size, int(keep)))
    max_replace = max(0, min(int(max_replace), int(keep)))

    tag_score = _minmax(meta["tag_score"].float(), esp=esp)
    detail = _minmax(meta["tag_detail"].float(), esp=esp)
    ocr = _minmax(meta["tag_ocr"].float(), esp=esp)
    holov_score = _minmax(meta["holov_score"].float(), esp=esp)
    holov_rank = meta["holov_rank"].long()
    tag_rank = meta["tag_rank"].long()
    holov_order = torch.argsort(holov_rank, descending=False)
    hcore = holov_order[:hcore_size].long()
    holov_selected = holov_order[: min(int(keep), n)].long()

    tag_set = set(int(idx) for idx in tag_selected.tolist())
    hcore_set = set(int(idx) for idx in hcore.tolist())
    holov_set = set(int(idx) for idx in holov_selected.tolist())
    preserved_before = len(tag_set & hcore_set)
    missing = max(0, preserve_min - preserved_before)
    need = min(missing, max_replace)

    selected_mask = torch.zeros(n, device=device, dtype=torch.bool)
    selected_mask[tag_selected.long()] = True
    protected = selected_mask & (meta["is_core"].bool() | meta["is_stripe"].bool())

    protect_top = max(0, min(int(keep), int(round(float(keep) * max(0.0, min(1.0, protect_top_ratio))))))
    if protect_top > 0:
        masked_tag = torch.where(selected_mask, tag_score, torch.full_like(tag_score, -1.0e9))
        protected[torch.topk(masked_tag, k=min(protect_top, int(keep))).indices] = True
    if tag_selected.numel() > 0:
        detail_q = max(0.0, min(1.0, float(rank_veto_detail_protect_q)))
        ocr_q = max(0.0, min(1.0, float(rank_veto_ocr_protect_q)))
        detail_thr = torch.quantile(detail[tag_selected.long()].float(), detail_q)
        ocr_thr = torch.quantile(ocr[tag_selected.long()].float(), ocr_q)
        protected |= selected_mask & (detail >= detail_thr)
        protected |= selected_mask & (ocr >= ocr_thr)

    local_strength = _minmax(0.50 * tag_score + 0.30 * detail + 0.20 * ocr, esp=esp)
    local_thr = torch.quantile(local_strength[tag_selected.long()].float(), 0.90)
    if _as_bool_like(rank_veto_use_saturation):
        sat_leaf = _mars_lite_selected_count_score(meta["tag_leaf_id"], selected_mask, expected_groups=8)
        sat_cell = _mars_lite_selected_count_score(meta["tag_cell_id"], selected_mask, expected_groups=16)
        saturation = _minmax(0.60 * sat_leaf + 0.40 * sat_cell, esp=esp)
    else:
        saturation = torch.zeros_like(tag_score)

    if int(keep) > 160:
        drop_score = _minmax(
            0.35 * (1.0 - tag_score)
            + 0.20 * (1.0 - detail)
            + 0.15 * (1.0 - ocr)
            + 0.30 * saturation,
            esp=esp,
        )
    else:
        drop_score = _minmax(
            0.45 * (1.0 - tag_score)
            + 0.25 * (1.0 - detail)
            + 0.20 * (1.0 - ocr)
            + 0.10 * saturation,
            esp=esp,
        )

    add_ids = [idx for idx in hcore_set - tag_set]
    add_ids.sort(key=lambda idx: int(holov_rank[int(idx)].item()))
    drop_ids = []
    for idx in tag_set - holov_set:
        idx = int(idx)
        if bool(protected[idx].item()):
            continue
        if float(local_strength[idx].item()) > float(local_thr.item()):
            continue
        drop_ids.append(idx)
    drop_ids.sort(key=lambda idx: float(drop_score[int(idx)].item()), reverse=True)

    detail_before = _veto_tag_mass(detail, tag_selected)
    ocr_before = _veto_tag_mass(ocr, tag_selected)
    tag_before = _veto_tag_mass(tag_score, tag_selected)

    current = set(tag_set)
    added = []
    dropped = []
    drop_cursor = 0
    if need > 0:
        for add_idx in add_ids:
            if len(added) >= need:
                break
            add_idx = int(add_idx)
            while drop_cursor < len(drop_ids):
                drop_idx = int(drop_ids[drop_cursor])
                drop_cursor += 1
                if drop_idx not in current:
                    continue
                lhs = float((tag_score[add_idx] + float(rank_veto_quality_lambda_h) * holov_score[add_idx]).item())
                rhs = float((tag_score[drop_idx] - float(rank_veto_quality_eps)).item())
                if lhs < rhs:
                    continue
                current.discard(drop_idx)
                current.add(add_idx)
                added.append(add_idx)
                dropped.append(drop_idx)
                break

    selected = _sota_select_fixed(tag_score, int(keep), image_attention, list(current))
    final_set = set(int(idx) for idx in selected.tolist())
    preserved_after = len(final_set & hcore_set)
    detail_after = _veto_tag_mass(detail, selected)
    ocr_after = _veto_tag_mass(ocr, selected)
    tag_after = _veto_tag_mass(tag_score, selected)

    added_rank_values = [float(holov_rank[int(idx)].item()) for idx in added]
    dropped_rank_values = [float(tag_rank[int(idx)].item()) for idx in dropped]
    diag = {
        "config": config_name,
        "hcore_size": hcore_size,
        "preserve_min": preserve_min,
        "preserve_before": preserved_before,
        "preserve_after": preserved_after,
        "missing_count": max(0, preserve_min - preserved_before),
        "need": need,
        "replaced_count": len(added),
        "max_replace": max_replace,
        "add_candidate_count": len(add_ids),
        "drop_candidate_count": len(drop_ids),
        "protected_count": int((protected & selected_mask).sum().item()),
        "added_holov_rank_mean": sum(added_rank_values) / max(1, len(added_rank_values)),
        "added_holov_rank_min": min(added_rank_values) if added_rank_values else 0.0,
        "added_holov_rank_max": max(added_rank_values) if added_rank_values else 0.0,
        "dropped_tag_rank_mean": sum(dropped_rank_values) / max(1, len(dropped_rank_values)),
        "dropped_tag_score_mean": _rank_veto_mean(tag_score, dropped),
        "dropped_detail_mean": _rank_veto_mean(detail, dropped),
        "dropped_ocr_mean": _rank_veto_mean(ocr, dropped),
        "detail_mass_before": detail_before,
        "detail_mass_after": detail_after,
        "ocr_mass_before": ocr_before,
        "ocr_mass_after": ocr_after,
        "tag_mass_before": tag_before,
        "tag_mass_after": tag_after,
    }
    return selected, diag, tag_score


def _rank_veto_log(diag):
    print(
        "[RANK-VETO-TAG] "
        f"rank_veto_config={diag['config']} "
        f"rank_veto_hcore_size={int(diag['hcore_size'])} "
        f"rank_veto_preserve_min={int(diag['preserve_min'])} "
        f"rank_veto_preserve_before={int(diag['preserve_before'])} "
        f"rank_veto_preserve_after={int(diag['preserve_after'])} "
        f"rank_veto_missing_count={int(diag['missing_count'])} "
        f"rank_veto_need={int(diag['need'])} "
        f"rank_veto_replaced_count={int(diag['replaced_count'])} "
        f"rank_veto_max_replace={int(diag['max_replace'])} "
        f"rank_veto_add_candidate_count={int(diag['add_candidate_count'])} "
        f"rank_veto_drop_candidate_count={int(diag['drop_candidate_count'])} "
        f"rank_veto_protected_count={int(diag['protected_count'])} "
        f"rank_veto_added_holov_rank_mean={float(diag['added_holov_rank_mean']):.6f} "
        f"rank_veto_added_holov_rank_min={float(diag['added_holov_rank_min']):.6f} "
        f"rank_veto_added_holov_rank_max={float(diag['added_holov_rank_max']):.6f} "
        f"rank_veto_dropped_tag_rank_mean={float(diag['dropped_tag_rank_mean']):.6f} "
        f"rank_veto_dropped_tag_score_mean={float(diag['dropped_tag_score_mean']):.6f} "
        f"rank_veto_dropped_detail_mean={float(diag['dropped_detail_mean']):.6f} "
        f"rank_veto_dropped_ocr_mean={float(diag['dropped_ocr_mean']):.6f} "
        f"rank_veto_detail_mass_before={float(diag['detail_mass_before']):.6f} "
        f"rank_veto_detail_mass_after={float(diag['detail_mass_after']):.6f} "
        f"rank_veto_ocr_mass_before={float(diag['ocr_mass_before']):.6f} "
        f"rank_veto_ocr_mass_after={float(diag['ocr_mass_after']):.6f} "
        f"rank_veto_tag_mass_before={float(diag['tag_mass_before']):.6f} "
        f"rank_veto_tag_mass_after={float(diag['tag_mass_after']):.6f}",
        flush=True,
    )


def _rank_veto_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    rank_veto_config="medium",
    rank_veto_detail_protect_q=0.90,
    rank_veto_ocr_protect_q=0.90,
    rank_veto_quality_lambda_h=0.25,
    rank_veto_quality_eps=0.15,
    rank_veto_use_saturation=True,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("rank_veto_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        _rank_veto_log({
            "config": str(rank_veto_config or "medium"),
            "hcore_size": 0,
            "preserve_min": 0,
            "preserve_before": 0,
            "preserve_after": 0,
            "missing_count": 0,
            "need": 0,
            "replaced_count": 0,
            "max_replace": 0,
            "add_candidate_count": 0,
            "drop_candidate_count": 0,
            "protected_count": 0,
            "added_holov_rank_mean": 0.0,
            "added_holov_rank_min": 0.0,
            "added_holov_rank_max": 0.0,
            "dropped_tag_rank_mean": 0.0,
            "dropped_tag_score_mean": 0.0,
            "dropped_detail_mean": 0.0,
            "dropped_ocr_mean": 0.0,
            "detail_mass_before": 0.0,
            "detail_mass_after": 0.0,
            "ocr_mass_before": 0.0,
            "ocr_mass_after": 0.0,
            "tag_mass_before": 0.0,
            "tag_mass_after": 0.0,
        })
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches=0,
                new_image_token_num=new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            selected, diag, tag_score = _rank_veto_select_indices(
                tag_selected,
                meta,
                image_attention,
                keep,
                rank_veto_config=rank_veto_config,
                rank_veto_detail_protect_q=rank_veto_detail_protect_q,
                rank_veto_ocr_protect_q=rank_veto_ocr_protect_q,
                rank_veto_quality_lambda_h=rank_veto_quality_lambda_h,
                rank_veto_quality_eps=rank_veto_quality_eps,
                rank_veto_use_saturation=rank_veto_use_saturation,
                esp=esp,
            )
        _sota_log("rank_veto_tag", keep, selected, tag_score, int(diag["replaced_count"]), started, "none")
        _rank_veto_log(diag)
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("rank_veto_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        _rank_veto_log({
            "config": str(rank_veto_config or "medium"),
            "hcore_size": 0,
            "preserve_min": 0,
            "preserve_before": 0,
            "preserve_after": 0,
            "missing_count": 0,
            "need": 0,
            "replaced_count": 0,
            "max_replace": 0,
            "add_candidate_count": 0,
            "drop_candidate_count": 0,
            "protected_count": 0,
            "added_holov_rank_mean": 0.0,
            "added_holov_rank_min": 0.0,
            "added_holov_rank_max": 0.0,
            "dropped_tag_rank_mean": 0.0,
            "dropped_tag_score_mean": 0.0,
            "dropped_detail_mean": 0.0,
            "dropped_ocr_mean": 0.0,
            "detail_mass_before": 0.0,
            "detail_mass_after": 0.0,
            "ocr_mass_before": 0.0,
            "ocr_mass_after": 0.0,
            "tag_mass_before": 0.0,
            "tag_mass_after": 0.0,
        })
        return selected


def _veto_tag_params(
    keep,
    *,
    veto_phi_k64,
    veto_phi_k128,
    veto_phi_k192,
    veto_protect_top_k64,
    veto_protect_top_k128,
    veto_protect_top_k192,
    veto_max_replace_k64,
    veto_max_replace_k128,
    veto_max_replace_k192,
):
    keep = int(keep)
    if keep <= 80:
        return float(veto_phi_k64), float(veto_protect_top_k64), int(veto_max_replace_k64)
    if keep <= 160:
        return float(veto_phi_k128), float(veto_protect_top_k128), int(veto_max_replace_k128)
    return float(veto_phi_k192), float(veto_protect_top_k192), int(veto_max_replace_k192)


def _veto_tag_mass(score, indices):
    if indices is None or int(indices.numel()) == 0:
        return 0.0
    return float(score[indices.long()].sum().item())


def _veto_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    veto_phi_k64=0.68,
    veto_phi_k128=0.64,
    veto_phi_k192=0.60,
    veto_protect_top_k64=0.50,
    veto_protect_top_k128=0.45,
    veto_protect_top_k192=0.40,
    veto_max_replace_k64=6,
    veto_max_replace_k128=10,
    veto_max_replace_k192=14,
    veto_detail_protect_q=0.85,
    veto_ocr_protect_q=0.85,
    veto_quality_lambda_h=0.25,
    veto_quality_eps=0.10,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("veto_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        print(
            "[VETO-TAG] veto_phi=0.000 veto_floor=0 veto_need=0 veto_replaced_count=0 "
            "veto_overlap_before=0 veto_overlap_after=0 veto_protected_count=0 "
            "veto_add_candidate_count=0 veto_drop_candidate_count=0 "
            "veto_added_holov_score_mean=0.000000 veto_dropped_tag_score_mean=0.000000 "
            "veto_detail_mass_before=0.000000 veto_detail_mass_after=0.000000 "
            "veto_ocr_mass_before=0.000000 veto_ocr_mass_after=0.000000 "
            "veto_tag_mass_before=0.000000 veto_tag_mass_after=0.000000",
            flush=True,
        )
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches=0,
                new_image_token_num=new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            phi, protect_top_ratio, max_replace = _veto_tag_params(
                keep,
                veto_phi_k64=veto_phi_k64,
                veto_phi_k128=veto_phi_k128,
                veto_phi_k192=veto_phi_k192,
                veto_protect_top_k64=veto_protect_top_k64,
                veto_protect_top_k128=veto_protect_top_k128,
                veto_protect_top_k192=veto_protect_top_k192,
                veto_max_replace_k64=veto_max_replace_k64,
                veto_max_replace_k128=veto_max_replace_k128,
                veto_max_replace_k192=veto_max_replace_k192,
            )
            tag_score = _minmax(meta["tag_score"].float(), esp=esp)
            detail = _minmax(meta["tag_detail"].float(), esp=esp)
            ocr = _minmax(meta["tag_ocr"].float(), esp=esp)
            holov_score = _minmax(meta["holov_score"].float(), esp=esp)
            holov_selected = _sota_select_fixed(holov_score, keep, image_attention, [])

            tag_set = set(int(idx) for idx in tag_selected.tolist())
            holov_set = set(int(idx) for idx in holov_selected.tolist())
            overlap_before = len(tag_set & holov_set)
            floor = int(math.ceil(float(phi) * float(keep)))
            need = max(0, min(int(max_replace), int(floor - overlap_before)))

            selected_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            selected_mask[tag_selected.long()] = True
            protected = selected_mask & (meta["is_core"].bool() | meta["is_stripe"].bool())
            protect_top = max(0, min(keep, int(round(float(keep) * max(0.0, min(1.0, float(protect_top_ratio)))))))
            if protect_top > 0:
                masked_tag = torch.where(selected_mask, tag_score, torch.full_like(tag_score, -1.0e9))
                protected[torch.topk(masked_tag, k=min(protect_top, keep)).indices] = True
            if tag_selected.numel() > 0:
                detail_q = max(0.0, min(1.0, float(veto_detail_protect_q)))
                ocr_q = max(0.0, min(1.0, float(veto_ocr_protect_q)))
                detail_thr = torch.quantile(detail[tag_selected.long()].float(), detail_q)
                ocr_thr = torch.quantile(ocr[tag_selected.long()].float(), ocr_q)
                protected |= selected_mask & (detail >= detail_thr)
                protected |= selected_mask & (ocr >= ocr_thr)

            local_strength = _minmax(0.50 * tag_score + 0.30 * detail + 0.20 * ocr, esp=esp)
            local_thr = torch.quantile(local_strength[tag_selected.long()].float(), 0.85)
            sat_leaf = _mars_lite_selected_count_score(meta["tag_leaf_id"], selected_mask, expected_groups=8)
            sat_cell = _mars_lite_selected_count_score(meta["tag_cell_id"], selected_mask, expected_groups=16)
            saturation = _minmax(0.60 * sat_leaf + 0.40 * sat_cell, esp=esp)

            add_score = _minmax(0.70 * holov_score + 0.20 * tag_score + 0.10 * detail, esp=esp)
            drop_score = _minmax(
                0.35 * (1.0 - tag_score)
                + 0.25 * (1.0 - detail)
                + 0.20 * (1.0 - ocr)
                + 0.20 * saturation,
                esp=esp,
            )
            add_ids = [idx for idx in holov_set - tag_set]
            add_ids.sort(key=lambda idx: float(add_score[int(idx)].item()), reverse=True)
            drop_ids = []
            for idx in tag_set - holov_set:
                if bool(protected[int(idx)].item()):
                    continue
                if float(local_strength[int(idx)].item()) > float(local_thr.item()):
                    continue
                drop_ids.append(int(idx))
            drop_ids.sort(key=lambda idx: float(drop_score[int(idx)].item()), reverse=True)

            detail_before = _veto_tag_mass(detail, tag_selected)
            ocr_before = _veto_tag_mass(ocr, tag_selected)
            tag_before = _veto_tag_mass(tag_score, tag_selected)

            current = set(tag_set)
            added = []
            dropped = []
            ai = 0
            di = 0
            while len(added) < need and ai < len(add_ids) and di < len(drop_ids):
                add_idx = int(add_ids[ai])
                drop_idx = int(drop_ids[di])
                lhs = float((tag_score[add_idx] + float(veto_quality_lambda_h) * holov_score[add_idx]).item())
                rhs = float((tag_score[drop_idx] - float(veto_quality_eps)).item())
                if lhs >= rhs:
                    current.discard(drop_idx)
                    current.add(add_idx)
                    added.append(add_idx)
                    dropped.append(drop_idx)
                    ai += 1
                    di += 1
                else:
                    ai += 1

            selected = _sota_select_fixed(tag_score, keep, image_attention, list(current))
            final_set = set(int(idx) for idx in selected.tolist())
            overlap_after = len(final_set & holov_set)
            detail_after = _veto_tag_mass(detail, selected)
            ocr_after = _veto_tag_mass(ocr, selected)
            tag_after = _veto_tag_mass(tag_score, selected)
            added_score_mean = _veto_tag_mass(holov_score, torch.tensor(added, device=image_token.device, dtype=torch.long)) / max(1, len(added))
            dropped_score_mean = _veto_tag_mass(tag_score, torch.tensor(dropped, device=image_token.device, dtype=torch.long)) / max(1, len(dropped))

        _sota_log("veto_tag", keep, selected, tag_score, len(added), started, "none")
        print(
            "[VETO-TAG] "
            f"veto_phi={float(phi):.3f} veto_floor={int(floor)} veto_need={int(need)} "
            f"veto_replaced_count={len(added)} veto_overlap_before={int(overlap_before)} "
            f"veto_overlap_after={int(overlap_after)} "
            f"veto_protected_count={int((protected & selected_mask).sum().item())} "
            f"veto_add_candidate_count={len(add_ids)} veto_drop_candidate_count={len(drop_ids)} "
            f"veto_added_holov_score_mean={added_score_mean:.6f} "
            f"veto_dropped_tag_score_mean={dropped_score_mean:.6f} "
            f"veto_detail_mass_before={detail_before:.6f} veto_detail_mass_after={detail_after:.6f} "
            f"veto_ocr_mass_before={ocr_before:.6f} veto_ocr_mass_after={ocr_after:.6f} "
            f"veto_tag_mass_before={tag_before:.6f} veto_tag_mass_after={tag_after:.6f}",
            flush=True,
        )
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("veto_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        print(
            "[VETO-TAG] veto_phi=0.000 veto_floor=0 veto_need=0 veto_replaced_count=0 "
            "veto_overlap_before=0 veto_overlap_after=0 veto_protected_count=0 "
            "veto_add_candidate_count=0 veto_drop_candidate_count=0 "
            "veto_added_holov_score_mean=0.000000 veto_dropped_tag_score_mean=0.000000 "
            "veto_detail_mass_before=0.000000 veto_detail_mass_after=0.000000 "
            "veto_ocr_mass_before=0.000000 veto_ocr_mass_after=0.000000 "
            "veto_tag_mass_before=0.000000 veto_tag_mass_after=0.000000",
            flush=True,
        )
        return selected


def _mars_lite_params(
    keep,
    *,
    mars_lite_alpha_k64,
    mars_lite_beta_k64,
    mars_lite_gamma_k64,
    mars_lite_eta_k64,
    mars_lite_protect_top_k64,
    mars_lite_alpha_k128,
    mars_lite_beta_k128,
    mars_lite_gamma_k128,
    mars_lite_eta_k128,
    mars_lite_protect_top_k128,
    mars_lite_alpha_k192,
    mars_lite_beta_k192,
    mars_lite_gamma_k192,
    mars_lite_eta_k192,
    mars_lite_protect_top_k192,
):
    keep = int(keep)
    if keep <= 80:
        return (
            float(mars_lite_alpha_k64),
            float(mars_lite_beta_k64),
            float(mars_lite_gamma_k64),
            float(mars_lite_eta_k64),
            float(mars_lite_protect_top_k64),
        )
    if keep <= 160:
        return (
            float(mars_lite_alpha_k128),
            float(mars_lite_beta_k128),
            float(mars_lite_gamma_k128),
            float(mars_lite_eta_k128),
            float(mars_lite_protect_top_k128),
        )
    return (
        float(mars_lite_alpha_k192),
        float(mars_lite_beta_k192),
        float(mars_lite_gamma_k192),
        float(mars_lite_eta_k192),
        float(mars_lite_protect_top_k192),
    )


def _mars_lite_selected_count_score(ids, selected_mask, expected_groups):
    ids = ids.long()
    valid = ids >= 0
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    max_id = int(safe_ids.max().item()) if safe_ids.numel() else 0
    counts = torch.bincount(safe_ids, weights=selected_mask.float(), minlength=max_id + 1).float()
    per_token = counts[safe_ids]
    if valid.any():
        group_count = max(1, int(torch.unique(safe_ids[valid]).numel()))
    else:
        group_count = max(1, int(expected_groups))
    denom = (float(selected_mask.sum().item()) / float(max(1, group_count))) + 1.0
    return torch.where(valid, per_token / denom, torch.zeros_like(per_token))


def _mars_tag_lite_safe_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tag_root_grid=4,
    tag_max_leaf_count=0,
    tag_max_split_depth=2,
    tag_core_ratio=0.62,
    tag_detail_weight=0.25,
    tag_query_weight=0.15,
    tag_hetero_weight=0.20,
    tag_ocr_weight=0.15,
    tag_use_ocr_safe=True,
    tag_min_leaf_tokens=4,
    tag_max_quota_shift=3,
    tag_stripe_count=3,
    mars_lite_alpha_k64=0.10,
    mars_lite_beta_k64=0.10,
    mars_lite_gamma_k64=0.08,
    mars_lite_eta_k64=0.05,
    mars_lite_protect_top_k64=0.50,
    mars_lite_alpha_k128=0.08,
    mars_lite_beta_k128=0.08,
    mars_lite_gamma_k128=0.06,
    mars_lite_eta_k128=0.04,
    mars_lite_protect_top_k128=0.45,
    mars_lite_alpha_k192=0.06,
    mars_lite_beta_k192=0.10,
    mars_lite_gamma_k192=0.10,
    mars_lite_eta_k192=0.03,
    mars_lite_protect_top_k192=0.40,
    mars_lite_detail_protect_q=0.85,
    mars_lite_ocr_protect_q=0.85,
    mars_lite_candidate_mult=1.5,
    mars_lite_eps_tag=0.006,
    mars_lite_eps_detail=0.006,
    mars_lite_eps_ocr=0.006,
    mars_lite_use_fallback=True,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("mars_tag_lite_safe", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        print(
            "[MARS-TAG-LITE-SAFE] mars_lite_protected_count=0 mars_lite_candidate_count=0 "
            "mars_lite_changed_count=0 mars_lite_fallback=false mars_lite_tag_mass_delta=0.000000 "
            "mars_lite_detail_mass_delta=0.000000 mars_lite_ocr_mass_delta=0.000000 "
            "mars_lite_stable_mass_delta=0.000000 mars_lite_noise_mass_delta=0.000000 "
            "mars_lite_alpha=0.000 mars_lite_beta=0.000 mars_lite_gamma=0.000 mars_lite_eta=0.000",
            flush=True,
        )
        return selected
    try:
        with torch.no_grad():
            tag_selected, meta = _tag_select_indices(
                image_token,
                image_attention,
                num_patches=0,
                new_image_token_num=new_image_token_num,
                esp=esp,
                tag_root_grid=tag_root_grid,
                tag_max_leaf_count=tag_max_leaf_count,
                tag_max_split_depth=tag_max_split_depth,
                tag_core_ratio=tag_core_ratio,
                tag_detail_weight=tag_detail_weight,
                tag_query_weight=tag_query_weight,
                tag_hetero_weight=tag_hetero_weight,
                tag_ocr_weight=tag_ocr_weight,
                tag_use_ocr_safe=tag_use_ocr_safe,
                tag_min_leaf_tokens=tag_min_leaf_tokens,
                tag_max_quota_shift=tag_max_quota_shift,
                tag_stripe_count=tag_stripe_count,
                return_metadata=True,
            )
            alpha, beta, gamma, eta, protect_ratio = _mars_lite_params(
                keep,
                mars_lite_alpha_k64=mars_lite_alpha_k64,
                mars_lite_beta_k64=mars_lite_beta_k64,
                mars_lite_gamma_k64=mars_lite_gamma_k64,
                mars_lite_eta_k64=mars_lite_eta_k64,
                mars_lite_protect_top_k64=mars_lite_protect_top_k64,
                mars_lite_alpha_k128=mars_lite_alpha_k128,
                mars_lite_beta_k128=mars_lite_beta_k128,
                mars_lite_gamma_k128=mars_lite_gamma_k128,
                mars_lite_eta_k128=mars_lite_eta_k128,
                mars_lite_protect_top_k128=mars_lite_protect_top_k128,
                mars_lite_alpha_k192=mars_lite_alpha_k192,
                mars_lite_beta_k192=mars_lite_beta_k192,
                mars_lite_gamma_k192=mars_lite_gamma_k192,
                mars_lite_eta_k192=mars_lite_eta_k192,
                mars_lite_protect_top_k192=mars_lite_protect_top_k192,
            )
            token = image_token.float()
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            norm = _minmax(token.norm(dim=1), esp=esp)
            rowcol = _pact_rowcol_bias(attn, esp=esp)
            density = _minmax(attn / (rowcol + float(esp)), esp=esp)
            locality = _minmax(_sota_local_mean(attn, 3), esp=esp)
            stable_evidence = _minmax(0.40 * density + 0.25 * locality + 0.20 * attn + 0.15 * norm, esp=esp)
            tag_score = meta["tag_score"].float()
            detail = meta["tag_detail"].float()
            ocr = meta["tag_ocr"].float()
            noise = _minmax(detail * (1.0 - density) * (1.0 - stable_evidence), esp=esp)
            holov_rank = meta["holov_rank"].float()
            holov_stab = _minmax(1.0 - ((holov_rank - 1.0) / max(1.0, float(n - 1))), esp=esp)

            selected_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            selected_mask[tag_selected.long()] = True
            sat_leaf = _mars_lite_selected_count_score(meta["tag_leaf_id"], selected_mask, expected_groups=8)
            sat_cell = _mars_lite_selected_count_score(meta["tag_cell_id"], selected_mask, expected_groups=16)
            saturation = _minmax(0.60 * sat_leaf + 0.40 * sat_cell, esp=esp)

            protected_mask = selected_mask & (meta["is_core"].bool() | meta["is_stripe"].bool())
            protect_top = max(0, min(keep, int(round(float(keep) * max(0.0, min(1.0, protect_ratio))))))
            if protect_top > 0:
                masked_tag = torch.where(selected_mask, tag_score, torch.full_like(tag_score, -1.0e9))
                protected_mask[torch.topk(masked_tag, k=min(protect_top, keep)).indices] = True
            if tag_selected.numel() > 0:
                detail_q = float(max(0.0, min(1.0, mars_lite_detail_protect_q)))
                ocr_q = float(max(0.0, min(1.0, mars_lite_ocr_protect_q)))
                detail_threshold = torch.quantile(detail[tag_selected.long()].float(), detail_q)
                ocr_threshold = torch.quantile(ocr[tag_selected.long()].float(), ocr_q)
                protected_mask |= selected_mask & (detail >= detail_threshold)
                protected_mask |= selected_mask & (ocr >= ocr_threshold)

            candidate_mask = selected_mask.clone()
            candidate_top = max(1, min(n, int(math.ceil(float(keep) * max(1.0, float(mars_lite_candidate_mult))))))
            for score, k in [
                (tag_score, candidate_top),
                (stable_evidence, keep),
                (density, keep),
                (holov_stab, keep),
            ]:
                if int(k) > 0:
                    candidate_mask[torch.topk(score.float(), k=min(int(k), n)).indices] = True

            final_score = _minmax(tag_score + alpha * stable_evidence - beta * noise - gamma * saturation + eta * holov_stab, esp=esp)
            selected_list = [int(idx) for idx in torch.nonzero(protected_mask, as_tuple=False).view(-1).tolist()]
            remaining = max(0, keep - len(selected_list))
            if remaining > 0:
                fill_candidates = torch.nonzero(candidate_mask & (~protected_mask), as_tuple=False).view(-1)
                order = sorted(fill_candidates.tolist(), key=lambda idx: float(final_score[int(idx)].item()), reverse=True)
                selected_list.extend(int(idx) for idx in order[:remaining])
            selected = _sota_select_fixed(final_score, keep, image_attention, selected_list)

            def _mass(score, idx):
                if idx.numel() == 0:
                    return 0.0
                return float(score[idx.long()].sum().item())

            tag_mass_delta = _mass(tag_score, selected) - _mass(tag_score, tag_selected)
            detail_mass_delta = _mass(detail, selected) - _mass(detail, tag_selected)
            ocr_mass_delta = _mass(ocr, selected) - _mass(ocr, tag_selected)
            stable_mass_delta = _mass(stable_evidence, selected) - _mass(stable_evidence, tag_selected)
            noise_mass_delta = _mass(noise, selected) - _mass(noise, tag_selected)
            fallback = bool(
                _as_bool_like(mars_lite_use_fallback)
                and (
                    tag_mass_delta < -float(mars_lite_eps_tag) * float(keep)
                    or detail_mass_delta < -float(mars_lite_eps_detail) * float(keep)
                    or ocr_mass_delta < -float(mars_lite_eps_ocr) * float(keep)
                    or stable_mass_delta <= 0.0
                    or noise_mass_delta >= 0.0
                )
            )
            if fallback:
                selected = tag_selected
            lite_mask = torch.zeros(n, device=image_token.device, dtype=torch.bool)
            lite_mask[selected.long()] = True
            changed_count = int((lite_mask & (~selected_mask)).sum().item())
            protected_count = int(protected_mask.sum().item())
            candidate_count = int(candidate_mask.sum().item())
        _sota_log("mars_tag_lite_safe", keep, selected, final_score, protected_count, started, "none")
        print(
            "[MARS-TAG-LITE-SAFE] "
            f"mars_lite_protected_count={protected_count} mars_lite_candidate_count={candidate_count} "
            f"mars_lite_changed_count={changed_count} mars_lite_fallback={str(fallback).lower()} "
            f"mars_lite_tag_mass_delta={tag_mass_delta:.6f} "
            f"mars_lite_detail_mass_delta={detail_mass_delta:.6f} "
            f"mars_lite_ocr_mass_delta={ocr_mass_delta:.6f} "
            f"mars_lite_stable_mass_delta={stable_mass_delta:.6f} "
            f"mars_lite_noise_mass_delta={noise_mass_delta:.6f} "
            f"mars_lite_alpha={alpha:.3f} mars_lite_beta={beta:.3f} "
            f"mars_lite_gamma={gamma:.3f} mars_lite_eta={eta:.3f}",
            flush=True,
        )
        return selected
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("mars_tag_lite_safe", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        print(
            "[MARS-TAG-LITE-SAFE] mars_lite_protected_count=0 mars_lite_candidate_count=0 "
            "mars_lite_changed_count=0 mars_lite_fallback=true mars_lite_tag_mass_delta=0.000000 "
            "mars_lite_detail_mass_delta=0.000000 mars_lite_ocr_mass_delta=0.000000 "
            "mars_lite_stable_mass_delta=0.000000 mars_lite_noise_mass_delta=0.000000 "
            "mars_lite_alpha=0.000 mars_lite_beta=0.000 mars_lite_gamma=0.000 mars_lite_eta=0.000",
            flush=True,
        )
        return selected


def _pact_tag_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    pact_mode="normal",
    pact_component_threshold=0.65,
    pact_max_components=8,
    pact_relation_top_components=4,
    pact_semantic_ratio=0.30,
    pact_entity_ratio=0.18,
    pact_relation_ratio=0.08,
    pact_detail_ratio=0.06,
    pact_normal_semantic_ratio=0.30,
    pact_normal_entity_ratio=0.18,
    pact_normal_relation_ratio=0.08,
    pact_normal_detail_ratio=0.06,
    pact_yesno_semantic_ratio=0.36,
    pact_yesno_entity_ratio=0.22,
    pact_yesno_relation_ratio=0.08,
    pact_yesno_detail_ratio=0.03,
    pact_ocr_semantic_ratio=0.25,
    pact_ocr_entity_ratio=0.14,
    pact_ocr_relation_ratio=0.06,
    pact_ocr_detail_ratio=0.15,
    pact_relation_mode_semantic_ratio=0.30,
    pact_relation_mode_entity_ratio=0.18,
    pact_relation_mode_relation_ratio=0.12,
    pact_relation_mode_detail_ratio=0.05,
    pact_count_semantic_ratio=0.34,
    pact_count_entity_ratio=0.22,
    pact_count_relation_ratio=0.08,
    pact_count_detail_ratio=0.04,
    pact_choice_semantic_ratio=0.28,
    pact_choice_entity_ratio=0.17,
    pact_choice_relation_ratio=0.10,
    pact_choice_detail_ratio=0.07,
    query_text=None,
):
    del num_patches
    started = time.perf_counter()
    n = int(image_token.shape[0])
    keep = _sota_keep_count(n, new_image_token_num)
    if n <= keep:
        selected = torch.arange(n, device=image_token.device, dtype=torch.long)
        _sota_log("pact_tag", keep, selected, image_attention.float(), 0, started, "no_prune_needed")
        print(
            "[PACT-TAG] pact_mode=none pact_k_semantic=0 pact_k_entity=0 pact_k_relation=0 "
            "pact_k_detail=0 pact_k_tag=0 pact_component_count=0 pact_selected_component_count=0 "
            "pact_relation_corridor_count=0 pact_fill_count=0",
            flush=True,
        )
        return selected
    try:
        with torch.no_grad():
            token = image_token.float()
            attn = _minmax(image_attention.float().clamp_min(0.0), esp=esp)
            norm = _minmax(token.norm(dim=1), esp=esp)
            local_attn = _sota_local_mean(attn, 3)
            local_norm = _sota_local_mean(norm, 3)
            rowcol = _pact_rowcol_bias(attn, esp=esp)
            detail = _minmax(
                _sota_grid_gradient(attn)
                + _sota_grid_gradient(norm)
                + (norm - local_norm).abs(),
                esp=esp,
            )
            density = _minmax(attn / (rowcol + float(esp)), esp=esp)
            locality = _minmax(local_attn, esp=esp)
            hetero = _minmax((attn - local_attn).abs() + detail, esp=esp)
            contract = _minmax(torch.minimum(torch.minimum(attn, density), locality) + 0.5 * ((attn + density + locality) / 3.0) + 0.15 * norm, esp=esp)
            ocr_detail = _minmax(0.45 * detail + 0.35 * hetero + 0.20 * density, esp=esp)
            risk = _minmax(0.55 * attn + 0.25 * detail + 0.20 * hetero + 0.15 * ocr_detail, esp=esp)
            score = _minmax(0.70 * attn + 0.30 * risk + 0.15 * detail, esp=esp)

            mode = _pact_resolve_mode(pact_mode, query_text)
            ratios = _pact_ratios_for_mode(
                mode,
                pact_semantic_ratio,
                pact_entity_ratio,
                pact_relation_ratio,
                pact_detail_ratio,
                pact_normal_semantic_ratio,
                pact_normal_entity_ratio,
                pact_normal_relation_ratio,
                pact_normal_detail_ratio,
                pact_yesno_semantic_ratio,
                pact_yesno_entity_ratio,
                pact_yesno_relation_ratio,
                pact_yesno_detail_ratio,
                pact_ocr_semantic_ratio,
                pact_ocr_entity_ratio,
                pact_ocr_relation_ratio,
                pact_ocr_detail_ratio,
                pact_relation_mode_semantic_ratio,
                pact_relation_mode_entity_ratio,
                pact_relation_mode_relation_ratio,
                pact_relation_mode_detail_ratio,
                pact_count_semantic_ratio,
                pact_count_entity_ratio,
                pact_count_relation_ratio,
                pact_count_detail_ratio,
                pact_choice_semantic_ratio,
                pact_choice_entity_ratio,
                pact_choice_relation_ratio,
                pact_choice_detail_ratio,
            )
            k_semantic, k_entity, k_relation, k_detail, k_tag = _pact_contract_counts(keep, ratios)

            rows, cols = _sota_grid_shape(n)
            components = _pact_components(
                contract,
                rows,
                cols,
                threshold=float(pact_component_threshold),
                max_components=max(1, int(pact_max_components)),
            )
            selected = []
            seen = set()
            actual = {"semantic": 0, "entity": 0, "relation": 0, "detail": 0, "tag": 0, "fill": 0}

            semantic = _pact_top_indices(contract, k_semantic)
            actual["semantic"] += _pact_add(selected, seen, semantic, k_semantic, n)

            entity = _pact_entity_witnesses(components, contract, rows, cols, k_entity)
            actual["entity"] += _pact_add(selected, seen, entity, k_entity, n)
            if actual["entity"] < k_entity:
                entity_pool = _pact_component_pool(components, contract)
                actual["entity"] += _pact_add(selected, seen, entity_pool, k_entity - actual["entity"], n)

            relation = _pact_relation_corridor(
                components,
                contract,
                locality,
                rows,
                cols,
                k_relation,
                top_components=max(2, int(pact_relation_top_components)),
            )
            actual["relation"] += _pact_add(selected, seen, relation, k_relation, n)
            if actual["relation"] < k_relation:
                relation_fill = _pact_top_indices_excluding(locality + contract, k_relation - actual["relation"], seen)
                actual["relation"] += _pact_add(selected, seen, relation_fill, k_relation - actual["relation"], n)

            detail_indices = _pact_top_indices_excluding(ocr_detail, k_detail, seen)
            actual["detail"] += _pact_add(selected, seen, detail_indices, k_detail, n)

            if k_tag > 0:
                target_leaf_count = max(8, min(24, int(round(keep / 8.0))))
                leaves = _tag_build_leaves(
                    n,
                    rows,
                    cols,
                    risk,
                    detail,
                    root_grid=4,
                    max_leaf_count=target_leaf_count,
                    max_split_depth=2,
                    min_leaf_tokens=4,
                )
                quotas = _tag_allocate_leaf_quotas(leaves, n, cols, risk, k_tag, excluded=seen, eps=float(esp))
                for leaf, quota in zip(leaves, quotas):
                    if quota <= 0:
                        continue
                    candidates = [idx for idx in _tag_leaf_indices(leaf, n, cols) if idx not in seen]
                    ordered = sorted(candidates, key=lambda idx: float(score[int(idx)].item()), reverse=True)
                    added = _pact_add(selected, seen, ordered, int(quota), n)
                    actual["tag"] += added
                    if actual["tag"] >= k_tag or len(selected) >= keep:
                        break

            before_fill = len(seen)
            selected_tensor = _sota_select_fixed(score + 0.20 * contract + 0.10 * ocr_detail, keep, image_attention, selected)
            actual["fill"] = max(0, int(selected_tensor.numel()) - before_fill)
        anchor_count = actual["semantic"] + actual["entity"] + actual["relation"] + actual["detail"]
        _sota_log("pact_tag", keep, selected_tensor, score, anchor_count, started, "none")
        print(
            "[PACT-TAG] "
            f"pact_mode={mode} pact_k_semantic={k_semantic} pact_k_entity={k_entity} "
            f"pact_k_relation={k_relation} pact_k_detail={k_detail} pact_k_tag={k_tag} "
            f"pact_component_count={len(components)} pact_selected_component_count={min(len(components), max(0, int(pact_relation_top_components)))} "
            f"pact_relation_corridor_count={actual['relation']} "
            f"pact_semantic_count_actual={actual['semantic']} pact_entity_count_actual={actual['entity']} "
            f"pact_relation_count_actual={actual['relation']} pact_detail_count_actual={actual['detail']} "
            f"pact_tag_count_actual={actual['tag']} pact_fill_count={actual['fill']}",
            flush=True,
        )
        return selected_tensor
    except Exception as exc:
        selected = _sota_select_fixed(image_attention.float(), keep, image_attention, [])
        _sota_log("pact_tag", keep, selected, image_attention.float(), 0, started, exc.__class__.__name__)
        print(
            "[PACT-TAG] pact_mode=fallback pact_k_semantic=0 pact_k_entity=0 pact_k_relation=0 "
            "pact_k_detail=0 pact_k_tag=0 pact_component_count=0 pact_selected_component_count=0 "
            "pact_relation_corridor_count=0 pact_fill_count=0",
            flush=True,
        )
        return selected


def _pact_rowcol_bias(values, esp=1e-6):
    grid, mask, _rows, _cols = _sota_grid(values.float())
    x = grid[0, 0]
    m = mask[0, 0]
    row_mean = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(esp)
    col_mean = (x * m).sum(dim=0, keepdim=True) / m.sum(dim=0, keepdim=True).clamp_min(esp)
    global_mean = (x * m).sum() / m.sum().clamp_min(esp)
    return _minmax((0.4 * row_mean + 0.4 * col_mean + 0.2 * global_mean).view(-1)[: values.numel()], esp=esp)


def _pact_resolve_mode(pact_mode, query_text=None):
    mode = str(pact_mode or "").strip().lower()
    if mode in {"normal", "yesno", "ocr", "relation", "count", "choice"}:
        return mode
    text = str(query_text or "").lower()
    if any(word in text for word in ["read", "text", "word", "ocr", "sign"]):
        return "ocr"
    if any(word in text for word in ["how many", "count", "number of"]):
        return "count"
    if any(word in text for word in ["left", "right", "behind", "front", "between", "next to"]):
        return "relation"
    if any(word in text for word in ["yes", "no", "true", "false"]):
        return "yesno"
    if any(word in text for word in ["option", "choice", "answer from"]):
        return "choice"
    return "normal"


def _pact_ratios_for_mode(mode, base_s, base_e, base_r, base_d, normal_s, normal_e, normal_r, normal_d, yesno_s, yesno_e, yesno_r, yesno_d, ocr_s, ocr_e, ocr_r, ocr_d, rel_s, rel_e, rel_r, rel_d, count_s, count_e, count_r, count_d, choice_s, choice_e, choice_r, choice_d):
    table = {
        "normal": (normal_s, normal_e, normal_r, normal_d),
        "yesno": (yesno_s, yesno_e, yesno_r, yesno_d),
        "ocr": (ocr_s, ocr_e, ocr_r, ocr_d),
        "relation": (rel_s, rel_e, rel_r, rel_d),
        "count": (count_s, count_e, count_r, count_d),
        "choice": (choice_s, choice_e, choice_r, choice_d),
    }
    ratios = table.get(str(mode), (base_s, base_e, base_r, base_d))
    return tuple(max(0.0, float(value)) for value in ratios)


def _pact_contract_counts(keep, ratios):
    raw = [int(round(float(keep) * ratio)) for ratio in ratios]
    if sum(raw) >= keep:
        scale = 0.75 * float(keep) / max(1, sum(raw))
        raw = [int(round(value * scale)) for value in raw]
    raw = [max(0, min(int(keep), value)) for value in raw]
    used = min(int(keep), sum(raw))
    return raw[0], raw[1], raw[2], raw[3], max(0, int(keep) - used)


def _pact_components(contract, rows, cols, threshold=0.65, max_components=8):
    n = int(contract.numel())
    if n <= 0:
        return []
    threshold = min(0.95, max(0.05, float(threshold)))
    sorted_values = torch.sort(contract.float()).values
    cutoff_idx = max(0, min(n - 1, int(round((n - 1) * threshold))))
    cutoff = float(sorted_values[cutoff_idx].item())
    active = set(int(idx) for idx in torch.nonzero(contract.float() >= cutoff, as_tuple=False).view(-1).tolist())
    seen = set()
    components = []
    for start in sorted(active):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp = []
        while stack:
            idx = stack.pop()
            comp.append(idx)
            row = idx // int(cols)
            col = idx % int(cols)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr = row + dr
                    nc = col + dc
                    nxt = nr * int(cols) + nc
                    if 0 <= nr < int(rows) and 0 <= nc < int(cols) and nxt < n and nxt in active and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        components.append(comp)
    components.sort(key=lambda comp: float(contract[torch.tensor(comp, device=contract.device)].sum().item()), reverse=True)
    return components[: max(1, int(max_components))]


def _pact_top_indices(score, count):
    count = max(0, min(int(count), int(score.numel())))
    if count <= 0:
        return []
    return [int(idx) for idx in torch.topk(score.float(), k=count).indices.tolist()]


def _pact_top_indices_excluding(score, count, excluded):
    count = max(0, min(int(count), int(score.numel())))
    if count <= 0:
        return []
    masked = score.float().clone()
    for idx in excluded or set():
        idx = int(idx)
        if 0 <= idx < int(masked.numel()):
            masked[idx] = float("-inf")
    finite = int(torch.isfinite(masked).sum().item())
    if finite <= 0:
        return []
    return [int(idx) for idx in torch.topk(masked, k=min(count, finite)).indices.tolist()]


def _pact_add(selected, seen, candidates, budget, n):
    added = 0
    for idx in candidates or []:
        idx = int(idx)
        if 0 <= idx < int(n) and idx not in seen:
            selected.append(idx)
            seen.add(idx)
            added += 1
        if added >= int(budget):
            break
    return added


def _pact_component_pool(components, contract):
    pool = []
    for comp in components:
        ordered = sorted(comp, key=lambda idx: float(contract[int(idx)].item()), reverse=True)
        pool.extend(ordered)
    return _dedupe_preserve_order(pool)


def _pact_entity_witnesses(components, contract, rows, cols, budget):
    if budget <= 0:
        return []
    witnesses = []
    for comp in components:
        if not comp:
            continue
        peak = max(comp, key=lambda idx: float(contract[int(idx)].item()))
        witnesses.append(peak)
        if len(witnesses) >= budget:
            break
        mean_row = sum(idx // int(cols) for idx in comp) / max(1, len(comp))
        mean_col = sum(idx % int(cols) for idx in comp) / max(1, len(comp))
        centroid = min(comp, key=lambda idx: abs(idx // int(cols) - mean_row) + abs(idx % int(cols) - mean_col))
        witnesses.append(centroid)
        if len(witnesses) >= budget:
            break
    del rows
    return _dedupe_preserve_order(witnesses)[:budget]


def _pact_relation_corridor(components, contract, locality, rows, cols, budget, top_components=4):
    if budget <= 0 or not components:
        return []
    centers = []
    for comp in components[: max(1, int(top_components))]:
        if comp:
            centers.append(max(comp, key=lambda idx: float(contract[int(idx)].item())))
    centers = _dedupe_preserve_order(centers)
    candidates = []
    for i, src in enumerate(centers):
        for dst in centers[i + 1 :]:
            candidates.extend(_pact_grid_path(src, dst, rows, cols, int(contract.numel())))
    if not candidates:
        candidates = _pact_top_indices(locality + contract, budget)
    order = sorted(_dedupe_preserve_order(candidates), key=lambda idx: float((0.6 * contract[int(idx)] + 0.4 * locality[int(idx)]).item()), reverse=True)
    return order[:budget]


def _pact_grid_path(src, dst, rows, cols, n):
    del rows
    src = int(src)
    dst = int(dst)
    r0, c0 = divmod(src, int(cols))
    r1, c1 = divmod(dst, int(cols))
    path = []
    step_r = 1 if r1 >= r0 else -1
    for row in range(r0, r1 + step_r, step_r):
        idx = row * int(cols) + c0
        if 0 <= idx < int(n):
            path.append(idx)
    step_c = 1 if c1 >= c0 else -1
    for col in range(c0, c1 + step_c, step_c):
        idx = r1 * int(cols) + col
        if 0 <= idx < int(n):
            path.append(idx)
    return _dedupe_preserve_order(path)


def _tag_query_score(image_token, text_features=None, esp=1e-6):
    if text_features is None:
        return torch.zeros(int(image_token.shape[0]), device=image_token.device, dtype=torch.float32)
    try:
        text = text_features.float()
        if text.dim() == 0:
            return torch.zeros(int(image_token.shape[0]), device=image_token.device, dtype=torch.float32)
        if text.dim() > 1:
            query = text.mean(dim=0)
        else:
            query = text
        query = query.to(device=image_token.device, dtype=image_token.float().dtype)
        if int(query.numel()) != int(image_token.shape[1]):
            return torch.zeros(int(image_token.shape[0]), device=image_token.device, dtype=torch.float32)
        token = image_token.float()
        token = token / token.norm(dim=1, keepdim=True).clamp_min(esp)
        query = query / query.norm().clamp_min(esp)
        return _minmax((token * query.view(1, -1)).sum(dim=1), esp=esp)
    except Exception:
        return torch.zeros(int(image_token.shape[0]), device=image_token.device, dtype=torch.float32)


def _tag_build_leaves(
    n,
    rows,
    cols,
    risk,
    detail,
    root_grid=4,
    max_leaf_count=16,
    max_split_depth=2,
    min_leaf_tokens=4,
):
    root_grid = max(1, int(root_grid))
    leaves = []
    for rr in range(root_grid):
        r0 = int(round(rr * rows / root_grid))
        r1 = int(round((rr + 1) * rows / root_grid))
        for cc in range(root_grid):
            c0 = int(round(cc * cols / root_grid))
            c1 = int(round((cc + 1) * cols / root_grid))
            leaf = (r0, max(r0 + 1, r1), c0, max(c0 + 1, c1), 0)
            if _tag_leaf_indices(leaf, n, cols):
                leaves.append(leaf)
    if not leaves:
        leaves = [(0, rows, 0, cols, 0)]

    max_leaf_count = max(1, int(max_leaf_count))
    max_split_depth = max(0, int(max_split_depth))
    min_leaf_tokens = max(1, int(min_leaf_tokens))
    while len(leaves) < max_leaf_count:
        best_pos = -1
        best_score = float("-inf")
        for pos, leaf in enumerate(leaves):
            r0, r1, c0, c1, depth = leaf
            indices = _tag_leaf_indices(leaf, n, cols)
            if depth >= max_split_depth or len(indices) < 2 * min_leaf_tokens:
                continue
            values = risk[torch.tensor(indices, device=risk.device)]
            details = detail[torch.tensor(indices, device=detail.device)]
            split_score = float(values.mean().item()) + float(values.std(unbiased=False).item()) + 0.5 * float(details.mean().item())
            if split_score > best_score and ((r1 - r0) > 1 or (c1 - c0) > 1):
                best_score = split_score
                best_pos = pos
        if best_pos < 0:
            break
        leaf = leaves.pop(best_pos)
        r0, r1, c0, c1, depth = leaf
        if (r1 - r0) >= (c1 - c0) and (r1 - r0) > 1:
            mid = (r0 + r1) // 2
            children = [(r0, mid, c0, c1, depth + 1), (mid, r1, c0, c1, depth + 1)]
        elif (c1 - c0) > 1:
            mid = (c0 + c1) // 2
            children = [(r0, r1, c0, mid, depth + 1), (r0, r1, mid, c1, depth + 1)]
        else:
            children = [leaf]
        for child in children:
            if _tag_leaf_indices(child, n, cols):
                leaves.append(child)
        if len(leaves) > max_leaf_count:
            leaves = leaves[:max_leaf_count]
            break
    return leaves


def _tag_leaf_indices(leaf, n, cols):
    r0, r1, c0, c1, _depth = leaf
    indices = []
    for row in range(max(0, int(r0)), max(0, int(r1))):
        for col in range(max(0, int(c0)), max(0, int(c1))):
            idx = row * int(cols) + col
            if 0 <= idx < int(n):
                indices.append(idx)
    return indices


def _tag_allocate_leaf_quotas(leaves, n, cols, risk, budget, excluded=None, eps=1e-6):
    budget = max(0, int(budget))
    if budget <= 0 or not leaves:
        return [0 for _ in leaves]
    excluded = excluded or set()
    available = []
    masses = []
    for leaf in leaves:
        indices = [idx for idx in _tag_leaf_indices(leaf, n, cols) if idx not in excluded]
        available.append(len(indices))
        if indices:
            mass = float(risk[torch.tensor(indices, device=risk.device)].sum().item()) + float(eps)
        else:
            mass = 0.0
        masses.append(mass)
    total = sum(masses)
    if total <= 0:
        masses = [float(size) for size in available]
        total = sum(masses)
    if total <= 0:
        return [0 for _ in leaves]

    raw = [budget * mass / total for mass in masses]
    quotas = [min(available[i], int(math.floor(raw[i]))) for i in range(len(leaves))]
    remaining = budget - sum(quotas)
    order = sorted(range(len(leaves)), key=lambda i: (raw[i] - math.floor(raw[i]), masses[i]), reverse=True)
    guard = 0
    while remaining > 0 and guard < max(1, len(leaves) * max(1, budget)):
        changed = False
        for idx in order:
            if quotas[idx] < available[idx]:
                quotas[idx] += 1
                remaining -= 1
                changed = True
                if remaining <= 0:
                    break
        if not changed:
            break
        guard += 1
    return quotas


def _tag_stripe_select(leaf, candidates, score, n, cols, quota, stripe_count=3):
    del n
    if quota <= 0 or not candidates:
        return []
    r0, r1, c0, c1, _depth = leaf
    height = max(1, int(r1) - int(r0))
    width = max(1, int(c1) - int(c0))
    stripe_count = max(1, min(int(stripe_count), int(quota), max(height, width)))
    selected = []
    candidate_set = set(int(idx) for idx in candidates)
    if width >= height:
        for stripe in range(stripe_count):
            s0 = int(round(c0 + stripe * width / stripe_count))
            s1 = int(round(c0 + (stripe + 1) * width / stripe_count))
            stripe_indices = []
            for row in range(int(r0), int(r1)):
                for col in range(s0, max(s0 + 1, s1)):
                    idx = row * int(cols) + col
                    if idx in candidate_set:
                        stripe_indices.append(idx)
            if stripe_indices:
                selected.append(max(stripe_indices, key=lambda idx: float(score[int(idx)].item())))
    else:
        for stripe in range(stripe_count):
            s0 = int(round(r0 + stripe * height / stripe_count))
            s1 = int(round(r0 + (stripe + 1) * height / stripe_count))
            stripe_indices = []
            for row in range(s0, max(s0 + 1, s1)):
                for col in range(int(c0), int(c1)):
                    idx = row * int(cols) + col
                    if idx in candidate_set:
                        stripe_indices.append(idx)
            if stripe_indices:
                selected.append(max(stripe_indices, key=lambda idx: float(score[int(idx)].item())))
    return _dedupe_preserve_order(selected)[:quota]


def _sota_keep_count(n, keep_tokens):
    if n <= 0:
        return 0
    return max(1, min(int(keep_tokens), int(n)))


def _sota_grid_shape(n):
    rows = max(1, int(math.sqrt(max(1, int(n)))))
    cols = int(math.ceil(int(n) / rows))
    return rows, cols


def _sota_grid(values):
    rows, cols = _sota_grid_shape(int(values.numel()))
    total = rows * cols
    pad = total - int(values.numel())
    if pad > 0:
        padded = torch.nn.functional.pad(values.float(), (0, pad), value=0.0)
        mask = torch.nn.functional.pad(torch.ones_like(values.float()), (0, pad), value=0.0)
    else:
        padded = values.float()
        mask = torch.ones_like(values.float())
    return padded.view(1, 1, rows, cols), mask.view(1, 1, rows, cols), rows, cols


def _sota_local_mean(values, window=3):
    if values.numel() <= 1:
        return values.float()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    grid, mask, _rows, _cols = _sota_grid(values)
    pad = window // 2
    pooled = torch.nn.functional.avg_pool2d(grid * mask, kernel_size=window, stride=1, padding=pad)
    counts = torch.nn.functional.avg_pool2d(mask, kernel_size=window, stride=1, padding=pad).clamp_min(1e-6)
    return (pooled / counts).view(-1)[: values.numel()]


def _sota_grid_gradient(values):
    if values.numel() <= 1:
        return torch.zeros_like(values.float())
    grid, mask, _rows, _cols = _sota_grid(values)
    x = grid[0, 0]
    m = mask[0, 0]
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(x)
    if x.shape[1] > 1:
        dx[:, 1:] = (x[:, 1:] - x[:, :-1]).abs()
    if x.shape[0] > 1:
        dy[1:, :] = (x[1:, :] - x[:-1, :]).abs()
    return ((dx + dy) * m).view(-1)[: values.numel()]


def _sota_rowcol_bias(values, esp=1e-6):
    if values.numel() <= 1:
        return torch.zeros_like(values.float())
    grid, mask, _rows, _cols = _sota_grid(values.float())
    x = grid[0, 0]
    m = mask[0, 0]
    row_mean = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(esp)
    col_mean = (x * m).sum(dim=0, keepdim=True) / m.sum(dim=0, keepdim=True).clamp_min(esp)
    bias = 0.5 * row_mean + 0.5 * col_mean
    return _minmax((bias * m).view(-1)[: values.numel()], esp=esp)


def _bird_landmark_message(image_token, seed, landmark_indices, tau=0.07, esp=1e-6):
    if int(image_token.shape[0]) <= 0 or len(landmark_indices) == 0:
        return torch.zeros_like(seed.float())
    token = image_token.float()
    token = token / token.norm(dim=1, keepdim=True).clamp_min(esp)
    tau = max(float(tau), float(esp))
    message = torch.zeros_like(seed.float())
    weight_sum = torch.zeros_like(seed.float())
    for idx in landmark_indices.tolist():
        idx = int(idx)
        landmark = token[idx]
        sim = (token * landmark.unsqueeze(0)).sum(dim=1).clamp(-1.0, 1.0)
        weight = torch.exp((sim - 1.0) / tau).clamp_min(esp)
        message = message + weight * seed[idx]
        weight_sum = weight_sum + weight
    return _minmax(message / weight_sum.clamp_min(esp), esp=esp)


def _sota_anchor_indices(image_attention, score, keep, global_anchor_count=0, uniform_anchor_ratio=0.05):
    n = int(image_attention.numel())
    if keep <= 0 or n <= 0:
        return []
    if int(global_anchor_count or 0) > 0:
        global_count = int(global_anchor_count)
    else:
        global_count = int(math.sqrt(n))
    uniform_count = int(math.ceil(max(0.0, float(uniform_anchor_ratio)) * keep))
    total_anchor_cap = max(1, min(keep, keep // 2 if keep > 2 else keep))
    global_count = max(0, min(global_count, total_anchor_cap))
    uniform_count = max(0, min(uniform_count, total_anchor_cap - global_count))
    anchors = []
    if global_count > 0:
        combined = _minmax(image_attention.float(), esp=1e-6) + _minmax(score.float(), esp=1e-6)
        anchors.extend(int(idx) for idx in torch.topk(combined, k=min(global_count, n)).indices.tolist())
    if uniform_count > 0:
        if uniform_count == 1:
            anchors.append(n // 2)
        else:
            for i in range(uniform_count):
                anchors.append(int(round(i * (n - 1) / max(1, uniform_count - 1))))
    return _dedupe_preserve_order([idx for idx in anchors if 0 <= int(idx) < n])


def _sota_select_grid_nms(score, keep, image_attention, anchors, radius=1):
    n = int(score.numel())
    if keep <= 0 or n <= 0:
        return torch.empty(0, device=score.device, dtype=torch.long)
    radius = max(0, int(radius))
    selected = []
    seen = set()
    blocked = set()
    rows, cols = _sota_grid_shape(n)

    def block_neighborhood(idx):
        row = idx // cols
        col = idx % cols
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr = row + dr
                nc = col + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    pos = nr * cols + nc
                    if pos < n:
                        blocked.add(pos)

    for idx in anchors or []:
        idx = int(idx)
        if 0 <= idx < n and idx not in seen:
            selected.append(idx)
            seen.add(idx)
            block_neighborhood(idx)
        if len(selected) >= keep:
            break

    fill_score = score.float().clone()
    if not torch.isfinite(fill_score).all():
        fill_score = image_attention.float().clone()
    order = torch.argsort(fill_score, descending=True).tolist()
    for idx in order:
        idx = int(idx)
        if idx in seen or idx in blocked:
            continue
        selected.append(idx)
        seen.add(idx)
        block_neighborhood(idx)
        if len(selected) >= keep:
            break
    if len(selected) < keep:
        selected = _sota_select_fixed(score, keep, image_attention, selected).tolist()
    return torch.tensor(sorted(set(selected))[:keep], device=score.device, dtype=torch.long)


def _sota_select_fixed(score, keep, image_attention, anchors):
    n = int(score.numel())
    selected = []
    seen = set()
    for idx in anchors or []:
        idx = int(idx)
        if 0 <= idx < n and idx not in seen:
            selected.append(idx)
            seen.add(idx)
        if len(selected) >= keep:
            break
    fill_score = score.float().clone()
    if not torch.isfinite(fill_score).all():
        fill_score = image_attention.float().clone()
    for idx in seen:
        fill_score[idx] = float("-inf")
    need = keep - len(selected)
    finite = int(torch.isfinite(fill_score).sum().item())
    if need > 0 and finite > 0:
        selected.extend(int(idx) for idx in torch.topk(fill_score, k=min(need, finite)).indices.tolist())
    if len(set(selected)) < keep:
        repair = image_attention.float().clone()
        for idx in set(selected):
            repair[int(idx)] = float("-inf")
        need = keep - len(set(selected))
        finite = int(torch.isfinite(repair).sum().item())
        if need > 0 and finite > 0:
            selected.extend(int(idx) for idx in torch.topk(repair, k=min(need, finite)).indices.tolist())
    return torch.tensor(sorted(set(selected))[:keep], device=score.device, dtype=torch.long)


def _as_bool_like(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _sota_log(selector_mode, keep, selected, score, anchor_count, started, fallback):
    if score.numel() == 0:
        score = torch.zeros(1, device=selected.device if torch.is_tensor(selected) else "cpu")
    score = score.float()
    finite = score[torch.isfinite(score)]
    if finite.numel() == 0:
        finite = torch.zeros(1, device=score.device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    keep_rate = float(len(selected)) / max(1, int(score.numel()))
    print(
        "[SOTA-Pruner] "
        f"selector_mode={selector_mode} keep_tokens={int(keep)} final_tokens={int(len(selected))} "
        f"keep_rate={keep_rate:.6f} selector_ms={elapsed_ms:.3f} fallback={fallback or 'none'} "
        f"score_mean={float(finite.mean().item()):.6f} score_std={float(finite.std(unbiased=False).item()):.6f} "
        f"score_min={float(finite.min().item()):.6f} score_max={float(finite.max().item()):.6f} "
        f"anchor_count={int(anchor_count)} routing_available=true",
        flush=True,
    )


def _split_ranges(total, num_parts):
    num_parts = max(1, min(int(num_parts), int(total)))
    base = total // num_parts
    remainder = total % num_parts
    ranges = []
    start = 0
    for idx in range(num_parts):
        size = base + (1 if idx < remainder else 0)
        end = start + size
        if end > start:
            ranges.append((start, end))
        start = end
    return ranges


def _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=1e-6):
    device = image_token.device
    alpha = 0.09
    ranges = _split_ranges(image_token.shape[0], num_patches)
    patch_scores = []
    token_scores = torch.full((image_token.shape[0],), float("-inf"), device=device, dtype=torch.float32)

    for start, end in ranges:
        patch_tokens = image_token[start:end]
        patch_attn = image_attention[start:end].float()
        current_patch_size = len(patch_tokens)
        if current_patch_size <= 1:
            patch_score = patch_attn.mean() if len(patch_attn) > 0 else torch.tensor(0.0, device=device)
            if current_patch_size == 1:
                token_scores[start:end] = patch_attn
            patch_scores.append(patch_score.float())
            continue

        with torch.no_grad():
            features = patch_tokens.float()
            normalized = features / (features.norm(dim=1, keepdim=True) + esp)
            similarity = torch.mm(normalized, normalized.transpose(0, 1))
            eye_mask = 1 - torch.eye(current_patch_size, device=device)
            masked = similarity * eye_mask
            valid_entries = current_patch_size - 1
            mean_sim = masked.sum(dim=1) / valid_entries
            var_sim = ((masked - mean_sim.unsqueeze(1)) ** 2).sum(dim=1) / valid_entries
            patch_attn_scaled = patch_attn * 1e3
            var_scaling = torch.mean(torch.abs(patch_attn_scaled)) / (torch.mean(torch.abs(var_sim)) + esp)
            var_sim_scaled = var_sim * var_scaling
            scores = patch_attn_scaled + alpha * var_sim_scaled
            token_scores[start:end] = scores.float()
            patch_scores.append(scores.mean().float())

    patch_scores = torch.stack(patch_scores) if patch_scores else torch.zeros(0, device=device)
    allocated = _allocate_patch_budget(patch_scores, new_image_token_num, esp=esp)
    return ranges, patch_scores, allocated, token_scores


def _allocate_patch_budget(patch_scores, new_image_token_num, esp=1e-6):
    if len(patch_scores) == 0:
        return torch.zeros(0, device=patch_scores.device, dtype=torch.long)
    weights = patch_scores / (patch_scores.sum() + esp)
    allocated = (weights * new_image_token_num).floor().long()
    remaining = int(new_image_token_num - allocated.sum().item())
    if remaining > 0 and len(weights) > 0:
        _, indices = torch.topk(weights, k=min(remaining, len(weights)))
        for idx in indices[:remaining]:
            allocated[idx] += 1
    return allocated


def _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=1e-6):
    ranges, _, allocated, _ = _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
    selected = []
    for patch_idx, (start, end) in enumerate(ranges):
        alloc = int(allocated[patch_idx].item()) if patch_idx < len(allocated) else 0
        patch_size = end - start
        if alloc <= 0:
            continue
        if alloc >= patch_size:
            selected.extend(range(start, end))
            continue
        patch_attn = image_attention[start:end]
        _, top_indices = torch.topk(patch_attn, k=min(alloc, patch_size))
        selected.extend((top_indices + start).tolist())
    return torch.tensor(selected, device=image_token.device, dtype=torch.long)


def _sor_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    sor_variant=None,
    max_split_crops=0,
    tau_split=0.55,
    max_quota_shift=2,
    core_keep_ratio=0.60,
    ocr_safe=False,
):
    ranges, _, allocated, token_scores = _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
    if len(ranges) == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    max_split_crops = int(max(0, max_split_crops))
    if max_split_crops <= 0:
        return _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp)

    risks = _patch_risks(image_token, image_attention, ranges, ocr_safe=ocr_safe, esp=esp)
    split_candidates = torch.argsort(risks, descending=True).tolist()
    split_patches = set()
    for patch_idx in split_candidates:
        if len(split_patches) >= max_split_crops:
            break
        if float(risks[patch_idx].item()) >= float(tau_split):
            split_patches.add(patch_idx)

    selected = []
    protected = set()
    for patch_idx, (start, end) in enumerate(ranges):
        alloc = int(allocated[patch_idx].item()) if patch_idx < len(allocated) else 0
        patch_size = end - start
        if alloc <= 0:
            continue
        if patch_idx not in split_patches or patch_size <= 4:
            selected.extend(_topk_local_indices(image_attention[start:end], alloc, start))
            continue

        patch_attn = image_attention[start:end].float()
        patch_scores = token_scores[start:end]
        if not torch.isfinite(patch_scores).all():
            patch_scores = patch_attn
        core_count = min(alloc, max(1, int(round(alloc * float(core_keep_ratio)))))
        core = _topk_local_indices(patch_attn, core_count, start)
        selected.extend(core)
        protected.update(core)

        remaining = max(0, alloc - len(core))
        if remaining <= 0:
            continue
        child_ranges = _split_ranges(patch_size, min(4, patch_size))
        child_scores = []
        residual = _local_residual_norm(image_token[start:end], esp=esp)
        for child_start, child_end in child_ranges:
            child_attn = patch_attn[child_start:child_end].mean()
            child_detail = residual[child_start:child_end].mean()
            child_scores.append(child_attn + 0.05 * child_detail)
        child_scores = torch.stack(child_scores)
        child_alloc = _bounded_child_budget(child_scores, remaining, int(max_quota_shift))
        for (child_start, child_end), child_k in zip(child_ranges, child_alloc.tolist()):
            if child_k <= 0:
                continue
            local_candidates = torch.arange(child_start, child_end, device=image_token.device) + start
            local_candidates = [int(idx.item()) for idx in local_candidates if int(idx.item()) not in protected]
            if not local_candidates:
                continue
            candidate_scores = image_attention[torch.tensor(local_candidates, device=image_token.device)].float()
            top_local = _topk_from_candidates(local_candidates, candidate_scores, child_k, image_token.device)
            selected.extend(top_local)

    selected = _repair_selection(selected, image_attention, token_scores, new_image_token_num)
    return torch.tensor(selected, device=image_token.device, dtype=torch.long)


def _patch_risks(image_token, image_attention, ranges, ocr_safe=False, esp=1e-6):
    entropy_scores = []
    detail_scores = []
    for start, end in ranges:
        attn = image_attention[start:end].float()
        entropy_scores.append(_normalized_entropy(attn, esp=esp))
        detail_scores.append(_local_residual_norm(image_token[start:end], esp=esp).mean())
    entropy_scores = torch.stack(entropy_scores)
    detail_scores = torch.stack(detail_scores)
    detail_scores = _minmax(detail_scores, esp=esp)
    ocr_bonus = torch.ones_like(entropy_scores) if ocr_safe else torch.zeros_like(entropy_scores)
    return 0.50 * entropy_scores + 0.35 * detail_scores + 0.15 * ocr_bonus


def _tor_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    tor_variant=None,
    base_grid=4,
    min_leaf_size=8,
    max_leaf_count=16,
    core_keep_ratio=0.50,
    detail_weight=0.35,
    attention_weight=0.45,
    hetero_weight=0.20,
    query_weight=0.0,
    ocr_safe=False,
    virtual_merge=False,
    text_features=None,
):
    ranges, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
    if len(ranges) == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    variant = str(tor_variant or "").lower()
    if "query" not in variant:
        query_weight = 0.0
        text_features = None
    if "ocrsafe" in variant:
        ocr_safe = True
    if "virtualmerge" in variant:
        virtual_merge = True

    leaves, risk = _tor_tessellate_ranges(
        image_token,
        image_attention,
        base_grid=base_grid,
        min_leaf_size=min_leaf_size,
        max_leaf_count=max_leaf_count,
        detail_weight=detail_weight,
        attention_weight=attention_weight,
        hetero_weight=hetero_weight,
        query_weight=query_weight,
        ocr_safe=ocr_safe,
        text_features=text_features,
        esp=esp,
    )
    if not leaves:
        return _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp)

    holov_full = _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp).tolist()
    core_count = min(new_image_token_num, max(1, int(round(new_image_token_num * float(core_keep_ratio)))))
    core_scores = token_scores.clone()
    if not torch.isfinite(core_scores).all():
        core_scores = image_attention.float().clone()
    core_candidates = [idx for idx in holov_full if 0 <= int(idx) < len(core_scores)]
    if len(core_candidates) > core_count:
        candidate_tensor = torch.tensor(core_candidates, device=image_token.device, dtype=torch.long)
        _, order = torch.topk(core_scores[candidate_tensor], k=core_count)
        core = candidate_tensor[order].tolist()
    else:
        core = core_candidates[:core_count]

    selected = list(core)
    selected_set = {int(idx) for idx in selected}
    remaining = new_image_token_num - len(selected_set)
    if remaining <= 0:
        return torch.tensor(_repair_selection(selected, image_attention, token_scores, new_image_token_num), device=image_token.device, dtype=torch.long)

    leaf_scores = _tor_leaf_scores(leaves, risk, image_attention, text_features=text_features, esp=esp)
    leaf_budget = _allocate_patch_budget(leaf_scores, remaining, esp=esp)
    if virtual_merge:
        leaf_budget = _tor_virtual_merge_budget(leaf_budget, leaf_scores)

    for leaf_idx, ((start, end), quota) in enumerate(zip(leaves, leaf_budget.tolist())):
        if quota <= 0:
            continue
        candidates = [idx for idx in range(start, end) if idx not in selected_set]
        if not candidates:
            continue
        score = _tor_candidate_scores(image_token, image_attention, risk, candidates, token_scores, esp=esp)
        if ocr_safe and _tor_is_ocr_like_leaf(image_token, risk, start, end, esp=esp):
            chosen = _stripe_preserving_select(candidates, score, quota, image_token.device)
        else:
            chosen = _topk_from_candidates(candidates, score, quota, image_token.device)
        selected.extend(chosen)
        selected_set.update(int(idx) for idx in chosen)

    selected = _repair_selection(selected, image_attention, token_scores + risk, new_image_token_num)
    _tor_log_once(
        image_token=image_token,
        leaves=leaves,
        holov_full=holov_full,
        selected=selected,
        risk=risk,
        variant=tor_variant,
        ocr_safe=ocr_safe,
        virtual_merge=virtual_merge,
    )
    return torch.tensor(selected, device=image_token.device, dtype=torch.long)


def _slr_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    slr_variant=None,
    slr_backbone_tokens=None,
    slr_refine_tokens=16,
    slr_max_refine_parents=2,
    slr_query_weight=0.0,
    slr_ocr_safe=False,
    slr_evidence_floor=0.985,
    text_features=None,
):
    ranges, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
    if len(ranges) == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    variant = str(slr_variant or "").lower()
    if "query" not in variant:
        slr_query_weight = 0.0
        text_features = None
    if "ocr" in variant:
        slr_ocr_safe = True
    if "refine8" in variant and slr_refine_tokens == 16:
        slr_refine_tokens = 8

    holov_full = _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp).tolist()
    if len(holov_full) == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    score = _finite_holov_score(token_scores, image_attention)
    refine_budget = int(max(0, min(int(slr_refine_tokens), new_image_token_num)))
    if slr_backbone_tokens is None:
        backbone_target = max(0, new_image_token_num - refine_budget)
    else:
        backbone_target = int(max(0, min(int(slr_backbone_tokens), new_image_token_num)))
        refine_budget = min(refine_budget, max(0, new_image_token_num - backbone_target))

    holov_tensor = torch.tensor(holov_full, device=image_token.device, dtype=torch.long)
    holov_scores = score[holov_tensor].float()
    core_order = torch.argsort(holov_scores, descending=True).tolist()
    ordered_holov = [holov_full[int(i)] for i in core_order]
    backbone_target = min(backbone_target, len(ordered_holov))

    # Keep enough original HoloV evidence before admitting any refinement token.
    while refine_budget > 0:
        candidate_core = ordered_holov[: max(0, new_image_token_num - refine_budget)]
        retention = _slr_evidence_retention(candidate_core, holov_full, score, image_token.device, esp=esp)
        if retention >= float(slr_evidence_floor) and len(candidate_core) >= backbone_target:
            break
        refine_budget -= 1
    core_count = max(backbone_target, new_image_token_num - refine_budget)
    core = ordered_holov[:core_count]
    selected = list(core)
    selected_set = {int(idx) for idx in selected}

    remaining = new_image_token_num - len(selected_set)
    fallback_reason = ""
    if remaining > 0:
        parent_risk, query_relevance = _slr_parent_risk(
            image_token,
            image_attention,
            score,
            ranges,
            holov_full,
            slr_query_weight=float(slr_query_weight),
            ocr_safe=bool(slr_ocr_safe),
            text_features=text_features,
            esp=esp,
        )
        parent_order = torch.argsort(parent_risk, descending=True).tolist()
        refine_parents = parent_order[: max(1, min(int(slr_max_refine_parents), len(parent_order)))]
        parent_scores = parent_risk[torch.tensor(refine_parents, device=image_token.device)]
        parent_budget = _allocate_patch_budget(parent_scores, remaining, esp=esp).tolist()

        holov_set = {int(idx) for idx in holov_full}
        for parent_idx, quota in zip(refine_parents, parent_budget):
            if quota <= 0:
                continue
            start, end = ranges[int(parent_idx)]
            candidates = [idx for idx in range(start, end) if idx not in selected_set and idx not in holov_set]
            if not candidates:
                continue
            chosen = _slr_select_from_parent(
                image_token,
                image_attention,
                score,
                query_relevance,
                start,
                end,
                candidates,
                quota,
                ocr_safe=bool(slr_ocr_safe),
                esp=esp,
            )
            selected.extend(chosen)
            selected_set.update(int(idx) for idx in chosen)

    selected = _repair_selection(selected, image_attention, score, new_image_token_num)
    selected, fallback_reason = _slr_enforce_scaffold(
        selected,
        holov_full,
        score,
        image_attention,
        new_image_token_num,
        min_overlap=min(backbone_target, new_image_token_num),
        evidence_floor=float(slr_evidence_floor),
        esp=esp,
        fallback_reason=fallback_reason,
    )
    _slr_log_once(
        selected=selected,
        holov_full=holov_full,
        score=score,
        ranges=ranges,
        variant=slr_variant,
        backbone_target=backbone_target,
        refine_budget=refine_budget,
        max_refine_parents=slr_max_refine_parents,
        fallback_reason=fallback_reason,
        esp=esp,
    )
    return torch.tensor(selected, device=image_token.device, dtype=torch.long)


def _finite_holov_score(token_scores, image_attention):
    score = token_scores.float().clone()
    if not torch.isfinite(score).all():
        score = image_attention.float().clone()
    return score


def _slr_parent_risk(
    image_token,
    image_attention,
    score,
    ranges,
    holov_full,
    slr_query_weight=0.0,
    ocr_safe=False,
    text_features=None,
    esp=1e-6,
):
    holov_set = {int(idx) for idx in holov_full}
    detail_entropy = []
    ocr_proxy = []
    tail_gap = []
    query_rel = _query_relevance(image_token, text_features, esp=esp) if slr_query_weight > 0 else torch.zeros(image_token.shape[0], device=image_token.device)

    for start, end in ranges:
        local_detail = _local_residual_norm(image_token[start:end], esp=esp)
        detail_entropy.append(_normalized_entropy(local_detail, esp=esp))
        detail_norm = _minmax(local_detail, esp=esp)
        ocr_proxy.append((detail_norm.mean() + detail_norm.std(unbiased=False)).float())

        selected_local = [idx for idx in range(start, end) if idx in holov_set]
        unselected_local = [idx for idx in range(start, end) if idx not in holov_set]
        if selected_local and unselected_local:
            selected_score = score[torch.tensor(selected_local, device=image_token.device)].float()
            unselected_score = score[torch.tensor(unselected_local, device=image_token.device)].float()
            local_tail = selected_score.min()
            near_tail = unselected_score.topk(k=min(4, len(unselected_score))).values.mean()
            tail_gap.append(torch.sigmoid((near_tail - local_tail) / (local_tail.abs() + esp)))
        elif unselected_local:
            tail_gap.append(torch.tensor(0.5, device=image_token.device))
        else:
            tail_gap.append(torch.tensor(0.0, device=image_token.device))

    detail_entropy = _minmax(torch.stack(detail_entropy), esp=esp)
    ocr_proxy = _minmax(torch.stack(ocr_proxy), esp=esp) if ocr_safe else torch.zeros(len(ranges), device=image_token.device)
    tail_gap = _minmax(torch.stack(tail_gap), esp=esp)
    parent_query = []
    for start, end in ranges:
        parent_query.append(query_rel[start:end].max() if end > start else torch.tensor(0.0, device=image_token.device))
    parent_query = _minmax(torch.stack(parent_query), esp=esp)
    risk = 0.40 * detail_entropy + 0.30 * ocr_proxy + 0.20 * tail_gap + float(slr_query_weight) * parent_query
    return _minmax(risk, esp=esp), query_rel


def _slr_select_from_parent(
    image_token,
    image_attention,
    score,
    query_relevance,
    start,
    end,
    candidates,
    quota,
    ocr_safe=False,
    esp=1e-6,
):
    if quota <= 0 or not candidates:
        return []
    local_ranges = _split_ranges(end - start, min(4, max(1, end - start)))
    residual = _local_residual_norm(image_token[start:end], esp=esp)
    candidate_set = set(int(idx) for idx in candidates)
    leaf_scores = []
    leaf_candidates = []
    for child_start, child_end in local_ranges:
        absolute = [idx for idx in range(start + child_start, start + child_end) if idx in candidate_set]
        leaf_candidates.append(absolute)
        if not absolute:
            leaf_scores.append(torch.tensor(0.0, device=image_token.device))
            continue
        idx = torch.tensor(absolute, device=image_token.device)
        local_score = _minmax(score[idx].float(), esp=esp)
        local_detail = _minmax(residual[torch.tensor([i - start for i in absolute], device=image_token.device)].float(), esp=esp)
        local_query = query_relevance[idx].float()
        leaf_scores.append((0.70 * local_score + 0.20 * local_detail + 0.10 * local_query).mean())
    leaf_scores = torch.stack(leaf_scores)
    leaf_budget = _allocate_patch_budget(leaf_scores, min(int(quota), len(candidates)), esp=esp).tolist()
    selected = []
    selected_set = set()
    for absolute, child_quota in zip(leaf_candidates, leaf_budget):
        if child_quota <= 0 or not absolute:
            continue
        idx = torch.tensor(absolute, device=image_token.device)
        local_score = score[idx].float() + 0.05 * query_relevance[idx].float()
        if ocr_safe:
            chosen = _stripe_preserving_select(absolute, local_score, child_quota, image_token.device)
        else:
            chosen = _topk_from_candidates(absolute, local_score, child_quota, image_token.device)
        for item in chosen:
            if item not in selected_set:
                selected.append(item)
                selected_set.add(item)
    if len(selected) < quota:
        remaining = [idx for idx in candidates if idx not in selected_set]
        if remaining:
            idx = torch.tensor(remaining, device=image_token.device)
            selected.extend(_topk_from_candidates(remaining, score[idx].float(), int(quota) - len(selected), image_token.device))
    return selected[: int(quota)]


def _slr_enforce_scaffold(
    selected,
    holov_full,
    score,
    image_attention,
    new_image_token_num,
    min_overlap,
    evidence_floor=0.985,
    esp=1e-6,
    fallback_reason="",
):
    selected = _repair_selection(selected, image_attention, score, new_image_token_num)
    holov_set = {int(idx) for idx in holov_full}
    selected_set = {int(idx) for idx in selected}
    overlap = len(selected_set & holov_set)
    retention = _slr_evidence_retention(selected_set & holov_set, holov_full, score, score.device, esp=esp)
    if overlap >= min_overlap and retention >= evidence_floor:
        return selected, fallback_reason

    reason = fallback_reason or "scaffold_floor"
    holov_order = _ordered_holov_by_score(holov_full, score)
    for idx in holov_order:
        if len(selected_set & holov_set) >= min_overlap and _slr_evidence_retention(selected_set & holov_set, holov_full, score, score.device, esp=esp) >= evidence_floor:
            break
        if idx in selected_set:
            continue
        non_holov = [item for item in selected if item not in holov_set]
        if non_holov:
            victim = non_holov[-1]
            selected[selected.index(victim)] = idx
            selected_set.discard(victim)
            selected_set.add(idx)
        else:
            break
    selected = _repair_selection(selected, image_attention, score, new_image_token_num)
    return selected, reason


def _ordered_holov_by_score(holov_full, score):
    if not holov_full:
        return []
    idx = torch.tensor(holov_full, device=score.device, dtype=torch.long)
    order = torch.argsort(score[idx].float(), descending=True).tolist()
    return [holov_full[int(i)] for i in order]


def _slr_evidence_retention(selected_holov, holov_full, score, device, esp=1e-6):
    if not holov_full:
        return 1.0
    selected = list(selected_holov)
    total_idx = torch.tensor(holov_full, device=device, dtype=torch.long)
    total = score[total_idx].float().clamp_min(0).sum().clamp_min(esp)
    if not selected:
        return 0.0
    selected_idx = torch.tensor(selected, device=device, dtype=torch.long)
    kept = score[selected_idx].float().clamp_min(0).sum()
    return float((kept / total).item())


def _slr_log_once(
    selected,
    holov_full,
    score,
    ranges,
    variant=None,
    backbone_target=0,
    refine_budget=0,
    max_refine_parents=0,
    fallback_reason="",
    esp=1e-6,
):
    count = getattr(_slr_log_once, "_count", 0)
    if count >= 12:
        return
    selected_set = {int(idx) for idx in selected}
    holov_set = {int(idx) for idx in holov_full}
    overlap = len(selected_set & holov_set) / max(1, len(selected_set))
    retention = _slr_evidence_retention(selected_set & holov_set, holov_full, score, score.device, esp=esp)
    print(
        "[SLR] "
        f"variant={variant} keep={len(selected)} backbone_target={backbone_target} refine_budget={refine_budget} "
        f"max_refine_parents={max_refine_parents} parent_count={len(ranges)} overlap={overlap:.4f} "
        f"evidence_retention={retention:.4f} fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )
    _slr_log_once._count = count + 1


def _sgr_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    text_features=None,
    sgr_variant=None,
    sgr_rank=8,
    sgr_max_swaps=4,
    sgr_eps_rec=0.0,
    sgr_leverage_floor=0.995,
    sgr_holo_floor=0.990,
    sgr_top_p_holov=0.60,
    sgr_top_p_leverage=0.20,
    sgr_top_p_contribution=0.25,
    sgr_top_p_detail=0.15,
    sgr_crop_min_leverage_keep=1,
    sgr_crop_min_contribution_keep=1,
    sgr_eps_band=0.03,
    sgr_subres_candidate_threshold=0.90,
    sgr_detail_candidate_threshold=0.90,
    sgr_w_h=0.30,
    sgr_w_detail=0.30,
    sgr_w_subres=0.25,
    sgr_w_query=0.05,
    sgr_w_leverage=0.10,
):
    device = image_token.device
    variant = str(sgr_variant or "").lower()
    if "strict8" in variant:
        sgr_max_swaps = 8
    if "relaxed" in variant:
        sgr_max_swaps = 8
        sgr_eps_rec = 0.001
        sgr_leverage_floor = 0.993
        sgr_holo_floor = 0.988
    if "r16" in variant:
        sgr_rank = 16
    if "residual_only" in variant:
        sgr_w_h = 0.40
        sgr_w_detail = 0.20
        sgr_w_subres = 0.40
        sgr_w_query = 0.0
        sgr_w_leverage = 0.0
    if "querytie" in variant:
        sgr_w_query = max(float(sgr_w_query), 0.10)

    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    ranges = _split_ranges(image_token.shape[0], num_patches)
    _, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, target, esp=esp)
    score = _finite_holov_score(token_scores, image_attention)
    holov_raw = _holov_select_indices(image_token, image_attention, num_patches, target, esp=esp).tolist()
    holov_full = _repair_selection(holov_raw, image_attention, score, target)
    holov_full = sorted({int(idx) for idx in holov_full})[:target]
    if len(holov_full) != target:
        holov_full = sorted(_repair_selection(holov_full, image_attention, score, target))
    fallback = torch.tensor(holov_full, device=device, dtype=torch.long)

    fallback_reason = ""
    try:
        selected, stats = _sgr_try_swaps(
            image_token=image_token,
            image_attention=image_attention,
            score=score,
            ranges=ranges,
            holov_full=holov_full,
            target=target,
            esp=esp,
            pre_projector_tokens=pre_projector_tokens,
            text_features=text_features,
            rank=int(sgr_rank),
            max_swaps=int(sgr_max_swaps),
            eps_rec=float(sgr_eps_rec),
            leverage_floor=float(sgr_leverage_floor),
            holo_floor=float(sgr_holo_floor),
            top_p_holov=float(sgr_top_p_holov),
            top_p_leverage=float(sgr_top_p_leverage),
            top_p_contribution=float(sgr_top_p_contribution),
            top_p_detail=float(sgr_top_p_detail),
            crop_min_leverage_keep=int(sgr_crop_min_leverage_keep),
            crop_min_contribution_keep=int(sgr_crop_min_contribution_keep),
            eps_band=float(sgr_eps_band),
            subres_candidate_threshold=float(sgr_subres_candidate_threshold),
            detail_candidate_threshold=float(sgr_detail_candidate_threshold),
            w_h=float(sgr_w_h),
            w_detail=float(sgr_w_detail),
            w_subres=float(sgr_w_subres),
            w_query=float(sgr_w_query),
            w_leverage=float(sgr_w_leverage),
        )
    except Exception as exc:
        selected = holov_full
        stats = {
            "num_swaps": 0,
            "rec_loss_ratio": 1.0,
            "leverage_retention": 1.0,
            "holo_score_retention": 1.0,
            "feature_fallback": False,
            "protected": 0,
            "removable": 0,
            "candidates": 0,
        }
        fallback_reason = exc.__class__.__name__

    final = torch.tensor(selected, device=device, dtype=torch.long)
    if (
        len(final) != target
        or len(set(final.tolist())) != target
        or final.tolist() != sorted(final.tolist())
        or torch.isnan(image_token[final]).any()
    ):
        final = fallback
        fallback_reason = fallback_reason or "final_invariant"
        stats["num_swaps"] = 0
        stats["rec_loss_ratio"] = 1.0
        stats["leverage_retention"] = 1.0
        stats["holo_score_retention"] = 1.0
    _sgr_log(
        variant=sgr_variant,
        keep_tokens=target,
        rank=sgr_rank,
        max_swaps=sgr_max_swaps,
        swaps=int(stats.get("num_swaps", 0)),
        rec_loss_ratio=float(stats.get("rec_loss_ratio", 1.0)),
        leverage_retention=float(stats.get("leverage_retention", 1.0)),
        holo_score_retention=float(stats.get("holo_score_retention", 1.0)),
        protected=int(stats.get("protected", 0)),
        removable=int(stats.get("removable", 0)),
        candidates=int(stats.get("candidates", 0)),
        feature_fallback=bool(stats.get("feature_fallback", False)),
        fallback_reason=fallback_reason or ("none" if int(stats.get("num_swaps", 0)) > 0 else "no_accepted_swap"),
    )
    return final


def _sgr_try_swaps(
    image_token,
    image_attention,
    score,
    ranges,
    holov_full,
    target,
    esp,
    pre_projector_tokens=None,
    text_features=None,
    rank=8,
    max_swaps=4,
    eps_rec=0.0,
    leverage_floor=0.995,
    holo_floor=0.990,
    top_p_holov=0.60,
    top_p_leverage=0.20,
    top_p_contribution=0.25,
    top_p_detail=0.15,
    crop_min_leverage_keep=1,
    crop_min_contribution_keep=1,
    eps_band=0.03,
    subres_candidate_threshold=0.90,
    detail_candidate_threshold=0.90,
    w_h=0.30,
    w_detail=0.30,
    w_subres=0.25,
    w_query=0.05,
    w_leverage=0.10,
):
    z, feature_fallback = _sgr_feature_tokens(image_token, pre_projector_tokens, esp=esp)
    z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
    x_norm = image_token.float() / (image_token.float().norm(dim=1, keepdim=True) + esp)
    z_centered = z_norm - z_norm.mean(dim=0, keepdim=True)
    leverage, subres = _sgr_subspace_stats(z_centered, rank=rank, esp=esp)
    subres_rank = _sgr_crop_rank(subres, ranges)
    local_rank = _sgr_crop_rank(_sgr_grid_local_residual(z_norm, ranges, esp=esp), ranges)
    detail = 0.60 * subres_rank + 0.40 * local_rank
    leverage_rank_crop = _sgr_crop_rank(leverage, ranges)
    h_rank_crop = _sgr_crop_rank(score.float(), ranges)
    query_rank_crop = _sgr_crop_rank(_query_relevance(image_token, text_features, esp=esp), ranges)

    rec_loss_holov, contribution = _sgr_reconstruction(z_norm, holov_full)
    contribution_rank = _sgr_subset_rank(contribution, holov_full)
    h_rank_selected = _sgr_subset_rank(score.float(), holov_full)
    leverage_rank_selected = _sgr_subset_rank(leverage, holov_full)
    detail_rank_selected = _sgr_subset_rank(detail, holov_full)
    protected = _sgr_protected_set(
        holov_full,
        ranges,
        h_rank_selected,
        leverage_rank_selected,
        contribution_rank,
        detail_rank_selected,
        leverage,
        contribution,
        top_p_holov=top_p_holov,
        top_p_leverage=top_p_leverage,
        top_p_contribution=top_p_contribution,
        top_p_detail=top_p_detail,
        crop_min_leverage_keep=crop_min_leverage_keep,
        crop_min_contribution_keep=crop_min_contribution_keep,
    )
    removable = [idx for idx in holov_full if idx not in protected]
    removable_scores = _sgr_remove_scores(removable, holov_full, ranges, x_norm, h_rank_selected, leverage_rank_selected, contribution_rank)
    removable = [idx for idx, _score in sorted(removable_scores.items(), key=lambda item: item[1], reverse=True)]
    candidates, candidate_scores = _sgr_candidates(
        score=score.float(),
        ranges=ranges,
        holov_full=holov_full,
        subres_rank=subres_rank,
        detail=detail,
        leverage_rank_crop=leverage_rank_crop,
        h_rank_crop=h_rank_crop,
        query_rank_crop=query_rank_crop,
        eps_band=eps_band,
        subres_candidate_threshold=subres_candidate_threshold,
        detail_candidate_threshold=detail_candidate_threshold,
        w_h=w_h,
        w_detail=w_detail,
        w_subres=w_subres,
        w_query=w_query,
        w_leverage=w_leverage,
    )

    selected_set = set(holov_full)
    base_counts = _sgr_crop_counts(holov_full, ranges)
    h_pos = score.float() - score.float().min() + esp
    leverage_base = leverage[torch.tensor(holov_full, device=image_token.device)].sum().clamp_min(esp)
    h_base = h_pos[torch.tensor(holov_full, device=image_token.device)].sum().clamp_min(esp)
    num_swaps = 0

    for removed in removable:
        if num_swaps >= max_swaps:
            break
        if removed not in selected_set:
            continue
        removed_crop = _sgr_crop_id(removed, ranges)
        for inserted in candidates:
            inserted = int(inserted)
            if inserted in selected_set or _sgr_crop_id(inserted, ranges) != removed_crop:
                continue
            trial = set(selected_set)
            trial.remove(removed)
            trial.add(inserted)
            trial_sorted = sorted(trial)
            if len(trial_sorted) != target or _sgr_crop_counts(trial_sorted, ranges) != base_counts:
                continue
            rec_loss_trial, _ = _sgr_reconstruction(z_norm, trial_sorted)
            leverage_trial = leverage[torch.tensor(trial_sorted, device=image_token.device)].sum() / leverage_base
            h_trial = h_pos[torch.tensor(trial_sorted, device=image_token.device)].sum() / h_base
            rec_ok = rec_loss_trial <= rec_loss_holov * (1.0 + eps_rec) + esp
            leverage_ok = leverage_trial >= leverage_floor
            holo_ok = h_trial >= holo_floor
            if rec_ok and leverage_ok and holo_ok:
                selected_set = trial
                num_swaps += 1
                break

    selected = sorted(selected_set)
    rec_loss_final, _ = _sgr_reconstruction(z_norm, selected)
    leverage_final = leverage[torch.tensor(selected, device=image_token.device)].sum() / leverage_base
    h_final = h_pos[torch.tensor(selected, device=image_token.device)].sum() / h_base
    final_ok = (
        len(selected) == target
        and len(set(selected)) == target
        and _sgr_crop_counts(selected, ranges) == base_counts
        and rec_loss_final <= rec_loss_holov * (1.0 + eps_rec) + esp
        and leverage_final >= leverage_floor
        and h_final >= holo_floor
    )
    if not final_ok:
        selected = sorted(holov_full)
        num_swaps = 0
        rec_loss_final = rec_loss_holov
        leverage_final = torch.tensor(1.0, device=image_token.device)
        h_final = torch.tensor(1.0, device=image_token.device)

    stats = {
        "num_swaps": num_swaps,
        "rec_loss_ratio": float((rec_loss_final / rec_loss_holov.clamp_min(esp)).item()),
        "leverage_retention": float(leverage_final.item()),
        "holo_score_retention": float(h_final.item()),
        "feature_fallback": feature_fallback,
        "protected": len(protected),
        "removable": len(removable),
        "candidates": len(candidates),
    }
    return selected, stats


def _sgr_feature_tokens(image_token, pre_projector_tokens=None, esp=1e-6):
    if (
        torch.is_tensor(pre_projector_tokens)
        and pre_projector_tokens.ndim == 2
        and pre_projector_tokens.shape[0] == image_token.shape[0]
    ):
        return pre_projector_tokens.to(image_token.device).float(), False
    return image_token.float(), True


def _sgr_subspace_stats(z_centered, rank=8, esp=1e-6):
    if z_centered.shape[0] == 0:
        return torch.zeros(0, device=z_centered.device), torch.zeros(0, device=z_centered.device)
    max_rank = max(1, min(int(rank), min(z_centered.shape)))
    try:
        u, _s, vh = torch.linalg.svd(z_centered.float(), full_matrices=False)
        u_r = u[:, :max_rank]
        v_r = vh[:max_rank, :].transpose(0, 1)
        leverage = (u_r ** 2).sum(dim=1)
        projected = (z_centered.float() @ v_r) @ v_r.transpose(0, 1)
        residual = (z_centered.float() - projected).norm(dim=1)
    except RuntimeError:
        leverage = torch.ones(z_centered.shape[0], device=z_centered.device)
        residual = _local_residual_norm(z_centered, esp=esp)
    return leverage.float(), residual.float()


def _sgr_reconstruction(z_norm, selected):
    if not selected:
        zero = torch.tensor(0.0, device=z_norm.device)
        return zero, torch.zeros(z_norm.shape[0], device=z_norm.device)
    selected_tensor = torch.tensor(selected, device=z_norm.device, dtype=torch.long)
    dist = torch.cdist(z_norm.float(), z_norm[selected_tensor].float(), p=2) ** 2
    if dist.shape[1] == 1:
        nearest = dist[:, 0]
        second = nearest
        nearest_idx = torch.zeros_like(nearest, dtype=torch.long)
    else:
        values, indices = torch.topk(dist, k=2, largest=False, dim=1)
        nearest = values[:, 0]
        second = values[:, 1]
        nearest_idx = indices[:, 0]
    contribution = torch.zeros(z_norm.shape[0], device=z_norm.device)
    gains = (second - nearest).clamp_min(0)
    for local_idx, selected_idx in enumerate(selected):
        mask = nearest_idx == local_idx
        if mask.any():
            contribution[int(selected_idx)] = gains[mask].sum()
    return nearest.sum().clamp_min(1e-12), contribution


def _sgr_grid_local_residual(tokens, ranges, esp=1e-6):
    n = tokens.shape[0]
    side = int(n ** 0.5)
    if side * side != n:
        residual = torch.zeros(n, device=tokens.device)
        for start, end in ranges:
            residual[start:end] = _local_residual_norm(tokens[start:end], esp=esp)
        return residual
    grid = tokens.float().reshape(side, side, -1)
    residual = torch.zeros(n, device=tokens.device)
    for row in range(side):
        for col in range(side):
            neighbors = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = row + dr, col + dc
                    if 0 <= rr < side and 0 <= cc < side:
                        neighbors.append(grid[rr, cc])
            idx = row * side + col
            if neighbors:
                mean = torch.stack(neighbors, dim=0).mean(dim=0)
                residual[idx] = (grid[row, col] - mean).norm()
    return residual


def _sgr_crop_rank(values, ranges):
    out = torch.zeros_like(values.float())
    for start, end in ranges:
        out[start:end] = _sgr_rank_percentile(values[start:end])
    return out


def _sgr_subset_rank(values, indices):
    out = torch.zeros_like(values.float())
    if not indices:
        return out
    idx = torch.tensor(indices, device=values.device, dtype=torch.long)
    out[idx] = _sgr_rank_percentile(values[idx])
    return out


def _sgr_rank_percentile(values):
    values = values.float()
    if len(values) <= 1:
        return torch.ones_like(values)
    order = torch.argsort(values, descending=False)
    ranks = torch.zeros_like(values)
    denom = max(1, len(values) - 1)
    ranks[order] = torch.arange(len(values), device=values.device, dtype=values.dtype) / denom
    return ranks


def _sgr_protected_set(
    holov_full,
    ranges,
    h_rank,
    leverage_rank,
    contribution_rank,
    detail_rank,
    leverage,
    contribution,
    top_p_holov=0.60,
    top_p_leverage=0.20,
    top_p_contribution=0.25,
    top_p_detail=0.15,
    crop_min_leverage_keep=1,
    crop_min_contribution_keep=1,
):
    protected = set()
    for idx in holov_full:
        idx = int(idx)
        if h_rank[idx] >= 1.0 - top_p_holov:
            protected.add(idx)
        if leverage_rank[idx] >= 1.0 - top_p_leverage:
            protected.add(idx)
        if contribution_rank[idx] >= 1.0 - top_p_contribution:
            protected.add(idx)
        if detail_rank[idx] >= 1.0 - top_p_detail:
            protected.add(idx)
    holov_set = set(holov_full)
    for start, end in ranges:
        local = [idx for idx in holov_full if start <= idx < end and idx in holov_set]
        if not local:
            continue
        lev_order = sorted(local, key=lambda idx: float(leverage[idx].item()), reverse=True)
        con_order = sorted(local, key=lambda idx: float(contribution[idx].item()), reverse=True)
        protected.update(lev_order[: max(0, int(crop_min_leverage_keep))])
        protected.update(con_order[: max(0, int(crop_min_contribution_keep))])
    return protected


def _sgr_remove_scores(removable, holov_full, ranges, x_norm, h_rank, leverage_rank, contribution_rank):
    scores = {}
    holov_set = set(holov_full)
    for idx in removable:
        crop = _sgr_crop_id(idx, ranges)
        same_crop = [j for j in holov_full if j != idx and j in holov_set and _sgr_crop_id(j, ranges) == crop]
        if same_crop:
            local = torch.tensor(same_crop, device=x_norm.device, dtype=torch.long)
            redundancy = torch.mm(x_norm[idx : idx + 1], x_norm[local].transpose(0, 1)).max().clamp_min(0)
            red_value = float(redundancy.item())
        else:
            red_value = 0.0
        scores[int(idx)] = (
            0.35 * (1.0 - float(h_rank[idx].item()))
            + 0.25 * (1.0 - float(leverage_rank[idx].item()))
            + 0.25 * (1.0 - float(contribution_rank[idx].item()))
            + 0.15 * red_value
        )
    return scores


def _sgr_candidates(
    score,
    ranges,
    holov_full,
    subres_rank,
    detail,
    leverage_rank_crop,
    h_rank_crop,
    query_rank_crop,
    eps_band=0.03,
    subres_candidate_threshold=0.90,
    detail_candidate_threshold=0.90,
    w_h=0.30,
    w_detail=0.30,
    w_subres=0.25,
    w_query=0.05,
    w_leverage=0.10,
):
    holov_set = set(holov_full)
    candidates = []
    scores = {}
    for start, end in ranges:
        local_holov = [idx for idx in holov_full if start <= idx < end]
        if local_holov:
            cutoff = score[torch.tensor(local_holov, device=score.device)].min()
        else:
            cutoff = score[start:end].mean()
        local_score = score[start:end]
        if len(local_score) > 1:
            spread = torch.quantile(local_score.float(), 0.90) - torch.quantile(local_score.float(), 0.10)
        else:
            spread = torch.tensor(0.0, device=score.device)
        threshold = cutoff - float(eps_band) * (spread + 1e-6)
        for idx in range(start, end):
            if idx in holov_set:
                continue
            near_holov = score[idx] >= threshold
            high_res = subres_rank[idx] >= float(subres_candidate_threshold)
            high_detail = detail[idx] >= float(detail_candidate_threshold)
            if not bool(near_holov or high_res or high_detail):
                continue
            cand_score = (
                float(w_h) * h_rank_crop[idx]
                + float(w_detail) * detail[idx]
                + float(w_subres) * subres_rank[idx]
                + float(w_query) * query_rank_crop[idx]
                + float(w_leverage) * leverage_rank_crop[idx]
            )
            candidates.append(idx)
            scores[idx] = float(cand_score.item())
    candidates = sorted(candidates, key=lambda idx: scores[idx], reverse=True)
    return candidates, scores


def _sgr_crop_counts(indices, ranges):
    counts = []
    for start, end in ranges:
        counts.append(sum(start <= int(idx) < end for idx in indices))
    return counts


def _sgr_crop_id(index, ranges):
    for crop_id, (start, end) in enumerate(ranges):
        if start <= int(index) < end:
            return crop_id
    return -1


def _sgr_log(
    variant,
    keep_tokens,
    rank,
    max_swaps,
    swaps,
    rec_loss_ratio,
    leverage_retention,
    holo_score_retention,
    protected,
    removable,
    candidates,
    feature_fallback,
    fallback_reason,
):
    print(
        "[SGR] "
        f"mode=sgr_holov variant={variant or 'none'} keep_tokens={int(keep_tokens)} "
        f"rank={int(rank)} max_swaps={int(max_swaps)} swaps={int(swaps)} "
        f"rec_loss_ratio={float(rec_loss_ratio):.6f} leverage_retention={float(leverage_retention):.6f} "
        f"holov_score_retention={float(holo_score_retention):.6f} protected={int(protected)} "
        f"removable={int(removable)} candidates={int(candidates)} "
        f"feature_fallback_to_post_projector={str(bool(feature_fallback)).lower()} "
        f"fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )



def _argh_fast_log(
    selected,
    *,
    n_tokens,
    target,
    routing_available,
    topk_edges,
    flow_steps,
    edge_count,
    flow1_mean,
    flow2_mean,
    fallback_reason=None,
    mode_name="argh_fast",
    flow_norm_mode="plain",
    k_ref=128,
    k_scale_alpha=0.0,
    entropy_damping=False,
):
    try:
        keep = int(selected.numel()) if isinstance(selected, torch.Tensor) else len(selected)
    except Exception:
        keep = 0
    reason = fallback_reason or "none"
    print(
        "[ARGH-fast] "
        f"mode={mode_name} keep_tokens={keep}/{target} n_tokens={n_tokens} "
        f"routing_available={bool(routing_available)} topk_edges={int(topk_edges)} "
        f"flow_steps={int(flow_steps)} edge_count={int(edge_count)} "
        f"flow_norm_mode={flow_norm_mode} k_ref={int(k_ref)} "
        f"k_scale_alpha={float(k_scale_alpha):.3f} entropy_damping={str(bool(entropy_damping)).lower()} "
        f"flow1_mean={float(flow1_mean):.6f} flow2_mean={float(flow2_mean):.6f} "
        f"selector_fallback_reason={reason}",
        flush=True,
    )


def _argh_fast_build_sparse_graph(routing, route_topk=4, *, esp=1e-6):
    if routing is None or not isinstance(routing, torch.Tensor) or routing.dim() != 3:
        return None
    if routing.shape[-1] != routing.shape[-2] or routing.shape[-1] <= 1:
        return None
    routing = routing.float()
    if not torch.isfinite(routing).all():
        routing = torch.nan_to_num(routing, nan=0.0, posinf=0.0, neginf=0.0)
    layers, n, _ = routing.shape
    n = int(n)
    route = routing.clamp_min(0.0)
    route = route / route.sum(dim=-1, keepdim=True).clamp_min(esp)
    mean_route = route.mean(dim=0)
    consistency = 1.0 - _minmax(route.std(dim=0, unbiased=False)) if layers > 1 else torch.ones_like(mean_route)
    edge_score = (mean_route * consistency).clamp_min(0.0).clone()
    diag = torch.arange(n, device=edge_score.device)
    edge_score[diag, diag] = 0.0
    k = max(1, min(int(route_topk), n - 1))
    values, dst = torch.topk(edge_score, k=k, dim=1, largest=True, sorted=True)
    src = torch.arange(n, device=edge_score.device).repeat_interleave(k)
    dst = dst.reshape(-1)
    weight = values.reshape(-1).clamp_min(0.0)
    valid = (src != dst) & torch.isfinite(weight) & (weight > 0)
    src = src[valid]
    dst = dst[valid]
    weight = weight[valid]
    if src.numel() == 0:
        return None
    out_denom = torch.zeros(n, device=edge_score.device, dtype=edge_score.dtype)
    out_denom.index_add_(0, src, weight)
    weight = weight / out_denom[src].clamp_min(esp)
    consistency_node = torch.zeros(n, device=edge_score.device, dtype=edge_score.dtype)
    consistency_w = consistency[src, dst].clamp_min(0.0)
    consistency_node.index_add_(0, src, consistency_w)
    consistency_node.index_add_(0, dst, consistency_w)
    consistency_degree = torch.zeros(n, device=edge_score.device, dtype=edge_score.dtype)
    ones = torch.ones_like(consistency_w)
    consistency_degree.index_add_(0, src, ones)
    consistency_degree.index_add_(0, dst, ones)
    consistency_node = consistency_node / consistency_degree.clamp_min(esp)
    mean_safe = mean_route.clamp_min(esp)
    entropy = -(mean_safe * mean_safe.log()).sum(dim=-1).mean()
    return {
        "n": n,
        "src": src.long(),
        "dst": dst.long(),
        "weight": weight,
        "consistency_node": consistency_node,
        "edge_consistency_mean": float(consistency_w.mean().item()) if consistency_w.numel() else 0.0,
        "routing_entropy": float(entropy.item()) if torch.isfinite(entropy) else 0.0,
    }


def _argh_fast_flow_scores(
    graph,
    *,
    flow_steps=2,
    esp=1e-6,
    flow_norm_mode="plain",
    k_current=None,
    k_ref=128,
    k_scale_alpha=0.0,
    entropy_damping=False,
):
    n = int(graph["n"])
    src = graph["src"]
    dst = graph["dst"]
    weight = graph["weight"]
    device = weight.device
    dtype = weight.dtype
    out_flow = torch.zeros(n, device=device, dtype=dtype)
    in_flow = torch.zeros(n, device=device, dtype=dtype)
    out_flow.index_add_(0, src, weight)
    in_flow.index_add_(0, dst, weight)

    out_degree = torch.zeros(n, device=device, dtype=dtype)
    in_degree = torch.zeros(n, device=device, dtype=dtype)
    ones = torch.ones_like(weight)
    out_degree.index_add_(0, src, ones)
    in_degree.index_add_(0, dst, ones)
    degree = in_degree + out_degree

    norm_mode = str(flow_norm_mode or "plain").lower()
    renorm_enabled = norm_mode in {"renorm", "k_renorm", "scale_invariant"}
    degree_denom = torch.log1p(degree).clamp_min(esp)
    entropy = torch.zeros(n, device=device, dtype=dtype)
    safe_weight = weight.clamp_min(esp)
    entropy.index_add_(0, src, -(safe_weight * safe_weight.log()))
    entropy_gate = torch.exp(-entropy) if bool(entropy_damping) else torch.ones(n, device=device, dtype=dtype)

    flow1_raw = in_flow + out_flow
    if renorm_enabled:
        flow1_raw = (flow1_raw / degree_denom) * entropy_gate

    if int(flow_steps) >= 2:
        flow2_raw = torch.zeros(n, device=device, dtype=dtype)
        flow2_raw.index_add_(0, dst, weight * flow1_raw[src])
        flow2_raw.index_add_(0, src, weight * flow1_raw[dst])
        if renorm_enabled:
            flow2_raw = (flow2_raw / degree_denom) * entropy_gate
    else:
        flow2_raw = torch.zeros(n, device=device, dtype=dtype)

    k_scale = 1.0
    if renorm_enabled:
        try:
            current = float(k_current) if k_current is not None else float(k_ref)
            ref = float(k_ref)
            alpha = float(k_scale_alpha)
            if current > 0 and ref > 0 and alpha != 0.0:
                k_scale = float((ref / current) ** alpha)
        except Exception:
            k_scale = 1.0

    flow1_score = _dpg_score_term(_minmax(flow1_raw))
    flow2_score = _dpg_score_term(_minmax(flow2_raw)) if int(flow_steps) >= 2 else torch.zeros_like(flow1_score)
    if renorm_enabled:
        flow1_score = flow1_score * k_scale
        flow2_score = flow2_score * k_scale

    coverage_score = _dpg_score_term(_minmax(degree / degree.max().clamp_min(esp)))
    consistency_score = _dpg_score_term(_minmax(graph.get("consistency_node", torch.zeros(n, device=device, dtype=dtype))))
    route_profile = torch.stack([flow1_score, flow2_score, consistency_score], dim=1)
    route_profile = route_profile / route_profile.norm(dim=1, keepdim=True).clamp_min(esp)
    return {
        "flow1_raw": flow1_raw,
        "flow2_raw": flow2_raw,
        "flow1_score": flow1_score,
        "flow2_score": flow2_score,
        "coverage_score": coverage_score,
        "consistency_score": consistency_score,
        "route_profile": route_profile,
        "edge_count": int(src.numel()),
        "edge_consistency_mean": float(graph.get("edge_consistency_mean", 0.0)),
        "routing_entropy": float(graph.get("routing_entropy", 0.0)),
        "degree_mean": float(degree.mean().item()) if degree.numel() else 0.0,
        "local_entropy_mean": float(entropy.mean().item()) if entropy.numel() else 0.0,
        "k_scale": float(k_scale),
    }


_ARGH_FAST_CACHE_FLOW_CACHE = {}
_ARGH_FAST_CACHE_MAX_SIZE = 128


def _argh_fast_cache_log(
    selected,
    *,
    n_tokens,
    target,
    routing_available,
    topk_edges,
    steps,
    edge_count,
    cache_hit_rate,
    flow_diff_norm,
    flow_mean,
    fallback_reason=None,
):
    try:
        keep = int(selected.numel()) if isinstance(selected, torch.Tensor) else len(selected)
    except Exception:
        keep = 0
    print(
        "[ARGH-fast-cache] "
        f"keep_tokens={keep}/{int(target)} n_tokens={int(n_tokens)} "
        f"routing_available={bool(routing_available)} topk_edges={int(topk_edges)} "
        f"steps={int(steps)} edge_count={int(edge_count)} "
        f"cache_hit_rate={float(cache_hit_rate):.6f} "
        f"flow_diff_norm={float(flow_diff_norm):.6f} flow_mean={float(flow_mean):.6f} "
        f"selector_fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _argh_fast_cache_graph_signature(graph):
    src = graph["src"].detach().float()
    dst = graph["dst"].detach().float()
    weight = graph["weight"].detach().float()
    if weight.numel() == 0:
        return (int(graph["n"]), 0, 0.0, 0.0, 0.0)
    return (
        int(graph["n"]),
        int(weight.numel()),
        round(float(src.mean().item()), 4),
        round(float(dst.mean().item()), 4),
        round(float(weight.mean().item()), 6),
        round(float(weight.std(unbiased=False).item()), 6),
    )


def _argh_fast_cache_flow_scores(graph, *, steps=2, entropy_scale=1.0, cache=None, esp=1e-6):
    n = int(graph["n"])
    src = graph["src"]
    dst = graph["dst"]
    weight = graph["weight"]
    device = weight.device
    dtype = weight.dtype
    step_count = max(1, min(int(steps), 2))

    out_flow = torch.zeros(n, device=device, dtype=dtype)
    in_flow = torch.zeros(n, device=device, dtype=dtype)
    out_flow.index_add_(0, src, weight)
    in_flow.index_add_(0, dst, weight)

    out_degree = torch.zeros(n, device=device, dtype=dtype)
    in_degree = torch.zeros(n, device=device, dtype=dtype)
    ones = torch.ones_like(weight)
    out_degree.index_add_(0, src, ones)
    in_degree.index_add_(0, dst, ones)
    degree = in_degree + out_degree

    safe_weight = weight.clamp_min(esp)
    local_entropy = torch.zeros(n, device=device, dtype=dtype)
    local_entropy.index_add_(0, src, -(safe_weight * safe_weight.log()))
    entropy_gate = torch.exp(-float(entropy_scale) * local_entropy)
    degree_denom = torch.log1p(degree).clamp_min(esp)

    flow = ((in_flow + out_flow) / degree_denom) * entropy_gate
    signature = _argh_fast_cache_graph_signature(graph)
    hits = 0
    lookups = 0
    flow_diff_norm = 0.0

    for step_idx in range(1, step_count):
        key = (signature, int(step_idx), round(float(entropy_scale), 4))
        lookups += 1
        if cache is not None and key in cache:
            cached = cache[key].to(device=device, dtype=dtype)
            flow = cached.clone()
            hits += 1
            flow_diff_norm = 0.0
            continue
        propagated = torch.zeros(n, device=device, dtype=dtype)
        propagated.index_add_(0, dst, weight * flow[src])
        propagated.index_add_(0, src, weight * flow[dst])
        propagated = (propagated / degree_denom) * entropy_gate
        if cache is not None:
            if len(cache) >= _ARGH_FAST_CACHE_MAX_SIZE:
                try:
                    cache.pop(next(iter(cache)))
                except Exception:
                    cache.clear()
            cache[key] = propagated.detach().clone()
        flow = propagated

    flow_score = _dpg_score_term(_minmax(flow, esp=esp), enabled=True, esp=esp)
    return {
        "flow_raw": flow,
        "flow_score": flow_score,
        "edge_count": int(src.numel()),
        "cache_hit_rate": float(hits / max(lookups, 1)),
        "flow_diff_norm": float(flow_diff_norm),
        "flow_mean": float(flow.mean().item()) if flow.numel() else 0.0,
        "computed_steps": int(step_count),
        "degree_mean": float(degree.mean().item()) if degree.numel() else 0.0,
        "local_entropy_mean": float(local_entropy.mean().item()) if local_entropy.numel() else 0.0,
        "routing_entropy": float(graph.get("routing_entropy", 0.0)),
    }


def _argh_fast_cache_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    *,
    num_patches=None,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_attention_layers="-9:-5:-2",
    argh_fast_cache_topk_edges=4,
    argh_fast_cache_steps=2,
    argh_fast_cache_lambda=0.10,
    argh_fast_cache_entropy_scale=1.0,
    argh_dense_max_tokens=1024,
):
    del pre_projector_tokens
    device = image_token.device
    n = int(image_token.shape[0])
    target = max(1, min(int(new_image_token_num), n))
    patches = int(num_patches or max(1, round(math.sqrt(max(n, 1)))))
    if n <= target:
        selected_tensor = torch.arange(n, device=device, dtype=torch.long)
        _argh_fast_cache_log(
            selected_tensor,
            n_tokens=n,
            target=target,
            routing_available=False,
            topk_edges=argh_fast_cache_topk_edges,
            steps=argh_fast_cache_steps,
            edge_count=0,
            cache_hit_rate=0.0,
            flow_diff_norm=0.0,
            flow_mean=0.0,
            fallback_reason="no_pruning_needed",
        )
        return selected_tensor

    try:
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=n,
            dense_max_tokens=argh_dense_max_tokens,
        )
        if routing is None:
            selected_tensor = torch.sort(_holov_select_indices(image_token, image_attention, patches, target, esp=esp)).values
            _argh_fast_cache_log(
                selected_tensor,
                n_tokens=n,
                target=target,
                routing_available=False,
                topk_edges=argh_fast_cache_topk_edges,
                steps=argh_fast_cache_steps,
                edge_count=0,
                cache_hit_rate=0.0,
                flow_diff_norm=0.0,
                flow_mean=0.0,
                fallback_reason=route_fallback or "routing_unavailable",
            )
            return selected_tensor

        graph = _argh_fast_build_sparse_graph(routing, route_topk=argh_fast_cache_topk_edges, esp=esp)
        if graph is None:
            selected_tensor = torch.sort(_holov_select_indices(image_token, image_attention, patches, target, esp=esp)).values
            _argh_fast_cache_log(
                selected_tensor,
                n_tokens=n,
                target=target,
                routing_available=False,
                topk_edges=argh_fast_cache_topk_edges,
                steps=argh_fast_cache_steps,
                edge_count=0,
                cache_hit_rate=0.0,
                flow_diff_norm=0.0,
                flow_mean=0.0,
                fallback_reason="routing_malformed",
            )
            return selected_tensor

        ranges, _, allocated, _ = _holov_patch_state(image_token, image_attention, patches, target, esp=esp)
        holov_score = image_attention.float().clone()
        flow = _argh_fast_cache_flow_scores(
            graph,
            steps=argh_fast_cache_steps,
            entropy_scale=argh_fast_cache_entropy_scale,
            cache=_ARGH_FAST_CACHE_FLOW_CACHE,
            esp=esp,
        )
        flow_score = flow["flow_score"].to(device=device, dtype=holov_score.dtype)
        scaled_flow = torch.zeros_like(holov_score, dtype=holov_score.dtype)
        for start, end in ranges:
            if end <= start:
                continue
            patch_holov = holov_score[start:end]
            patch_span = (patch_holov.max() - patch_holov.min()).clamp_min(esp)
            scaled_flow[start:end] = flow_score[start:end] * patch_span
        final_score = holov_score.float() + float(argh_fast_cache_lambda) * scaled_flow.float()

        selected = []
        for patch_idx, (start, end) in enumerate(ranges):
            alloc = int(allocated[patch_idx].item()) if patch_idx < len(allocated) else 0
            patch_size = int(end - start)
            if alloc <= 0 or patch_size <= 0:
                continue
            if alloc >= patch_size:
                selected.extend(range(start, end))
                continue
            _, patch_top = torch.topk(final_score[start:end], k=min(alloc, patch_size), largest=True, sorted=True)
            selected.extend((patch_top + start).tolist())

        if len(selected) != target:
            selected = _repair_selection(selected, image_attention, final_score, target)
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            selected = _repair_selection(selected, image_attention, final_score, target)
        selected = sorted(int(idx) for idx in selected[:target])
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_fast_cache_log(
            selected_tensor,
            n_tokens=n,
            target=target,
            routing_available=True,
            topk_edges=argh_fast_cache_topk_edges,
            steps=argh_fast_cache_steps,
            edge_count=flow["edge_count"],
            cache_hit_rate=flow["cache_hit_rate"],
            flow_diff_norm=flow["flow_diff_norm"],
            flow_mean=flow["flow_mean"],
            fallback_reason="none",
        )
        metrics = {
            "routing_available": True,
            "route_fallback_reason": "none",
            "edge_consistency_mean": float(graph.get("edge_consistency_mean", 0.0)),
            "path_coverage": float(flow.get("degree_mean", 0.0)),
            "bridge_mean": 0.0,
            "routing_entropy": float(flow.get("routing_entropy", 0.0)),
            "harmful_route_redundancy": 0.0,
            "coverage_entropy": float(flow.get("local_entropy_mean", 0.0)),
            "cluster_coverage": 0.0,
            "feature_fallback": False,
        }
        _argh_log("argh_fast_cache", target, selected, metrics, fallback_reason="none", attention_layers=argh_attention_layers)
        return selected_tensor
    except Exception as exc:
        selected_tensor = torch.sort(_holov_select_indices(image_token, image_attention, patches, target, esp=esp)).values
        _argh_fast_cache_log(
            selected_tensor,
            n_tokens=n,
            target=target,
            routing_available=False,
            topk_edges=argh_fast_cache_topk_edges,
            steps=argh_fast_cache_steps,
            edge_count=0,
            cache_hit_rate=0.0,
            flow_diff_norm=0.0,
            flow_mean=0.0,
            fallback_reason=exc.__class__.__name__,
        )
        return selected_tensor


def _argh_fast_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    *,
    num_patches=None,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_attention_layers="-9:-5:-2",
    argh_fast_topk_edges=4,
    argh_fast_flow_steps=2,
    argh_fast_beta_edge=0.30,
    argh_fast_gamma_flow=0.25,
    argh_fast_rho_coverage=0.10,
    argh_fast_delta_redundancy=0.10,
    argh_fast_use_bridge=False,
    argh_fast_flow_norm_mode="plain",
    argh_fast_k_ref=128,
    argh_fast_k_scale_alpha=0.0,
    argh_fast_entropy_damping=False,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
):
    device = image_token.device
    n = int(image_token.shape[0])
    target = max(1, min(int(new_image_token_num), n))
    fallback_patches = int(num_patches or max(1, round(math.sqrt(max(n, 1)))))
    flow_norm_mode = str(argh_fast_flow_norm_mode or "plain").lower()
    mode_name = "argh_fast_renorm" if flow_norm_mode in {"renorm", "k_renorm", "scale_invariant"} else "argh_fast"
    if n <= target:
        selected = list(range(n))
        tensor = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_fast_log(tensor, n_tokens=n, target=target, routing_available=False, topk_edges=argh_fast_topk_edges, flow_steps=argh_fast_flow_steps, edge_count=0, flow1_mean=0.0, flow2_mean=0.0, fallback_reason="no_pruning_needed", mode_name=mode_name, flow_norm_mode=flow_norm_mode, k_ref=argh_fast_k_ref, k_scale_alpha=argh_fast_k_scale_alpha, entropy_damping=argh_fast_entropy_damping)
        return tensor

    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=n,
            dense_max_tokens=argh_dense_max_tokens,
        )
        if routing is None:
            selected_tensor = torch.sort(_holov_select_indices(image_token, image_attention, fallback_patches, target, esp=esp)).values
            _argh_fast_log(selected_tensor, n_tokens=n, target=target, routing_available=False, topk_edges=argh_fast_topk_edges, flow_steps=argh_fast_flow_steps, edge_count=0, flow1_mean=0.0, flow2_mean=0.0, fallback_reason=route_fallback or "routing_unavailable", mode_name=mode_name, flow_norm_mode=flow_norm_mode, k_ref=argh_fast_k_ref, k_scale_alpha=argh_fast_k_scale_alpha, entropy_damping=argh_fast_entropy_damping)
            return selected_tensor

        graph = _argh_fast_build_sparse_graph(routing, route_topk=argh_fast_topk_edges, esp=esp)
        if graph is None:
            selected_tensor = torch.sort(_holov_select_indices(image_token, image_attention, fallback_patches, target, esp=esp)).values
            _argh_fast_log(selected_tensor, n_tokens=n, target=target, routing_available=False, topk_edges=argh_fast_topk_edges, flow_steps=argh_fast_flow_steps, edge_count=0, flow1_mean=0.0, flow2_mean=0.0, fallback_reason="routing_malformed", mode_name=mode_name, flow_norm_mode=flow_norm_mode, k_ref=argh_fast_k_ref, k_scale_alpha=argh_fast_k_scale_alpha, entropy_damping=argh_fast_entropy_damping)
            return selected_tensor

        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=argh_num_clusters, esp=esp)
        flow = _argh_fast_flow_scores(
            graph,
            flow_steps=argh_fast_flow_steps,
            esp=esp,
            flow_norm_mode=flow_norm_mode,
            k_current=target,
            k_ref=argh_fast_k_ref,
            k_scale_alpha=argh_fast_k_scale_alpha,
            entropy_damping=argh_fast_entropy_damping,
        )
        edge_score = flow["flow1_score"].to(device)
        path_score = flow["flow2_score"].to(device)
        bridge_score = flow["coverage_score"].to(device) if bool(argh_fast_use_bridge) else torch.zeros_like(edge_score)
        consistency_node = flow["consistency_score"].to(device)
        route_profile = flow["route_profile"].to(device)
        base_score = (
            importance
            + float(argh_fast_beta_edge) * edge_score
            + float(argh_fast_gamma_flow) * path_score
            + (0.05 if bool(argh_fast_use_bridge) else 0.0) * bridge_score
        )
        seed = int(torch.argmax(base_score + 0.10 * consistency_node).item())
        selected = _argh_greedy_select(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=1.0,
            beta=float(argh_fast_beta_edge),
            gamma=float(argh_fast_gamma_flow),
            eta=0.0,
            rho=float(argh_fast_rho_coverage),
            delta=float(argh_fast_delta_redundancy),
            base_score=base_score,
            esp=esp,
        )
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            selected = _repair_selection(selected, image_attention, base_score + 0.05 * importance, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _argh_metrics(
            selected=selected,
            route_profile=route_profile,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            graph=flow,
            routing_available=True,
            feature_fallback=feature_fallback,
            route_fallback_reason="none",
            esp=esp,
        )
        metrics["flow_steps"] = int(argh_fast_flow_steps)
        metrics["edge_count"] = int(flow["edge_count"])
        metrics["flow_norm_mode"] = flow_norm_mode
        metrics["k_scale"] = float(flow.get("k_scale", 1.0))
        metrics["degree_mean"] = float(flow.get("degree_mean", 0.0))
        metrics["local_entropy_mean"] = float(flow.get("local_entropy_mean", 0.0))
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_fast_log(selected_tensor, n_tokens=n, target=target, routing_available=True, topk_edges=argh_fast_topk_edges, flow_steps=argh_fast_flow_steps, edge_count=flow["edge_count"], flow1_mean=float(flow["flow1_raw"].mean().item()), flow2_mean=float(flow["flow2_raw"].mean().item()), fallback_reason="none", mode_name=mode_name, flow_norm_mode=flow_norm_mode, k_ref=argh_fast_k_ref, k_scale_alpha=argh_fast_k_scale_alpha, entropy_damping=argh_fast_entropy_damping)
        _argh_log("argh_fast", target, selected, metrics, fallback_reason="none", attention_layers=argh_attention_layers)
        return selected_tensor
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        selected_tensor = torch.tensor(sorted(selected), device=device, dtype=torch.long)
        _argh_fast_log(selected_tensor, n_tokens=n, target=target, routing_available=False, topk_edges=argh_fast_topk_edges, flow_steps=argh_fast_flow_steps, edge_count=0, flow1_mean=0.0, flow2_mean=0.0, fallback_reason=exc.__class__.__name__, mode_name=mode_name, flow_norm_mode=flow_norm_mode, k_ref=argh_fast_k_ref, k_scale_alpha=argh_fast_k_scale_alpha, entropy_damping=argh_fast_entropy_damping)
        return selected_tensor

def _argh_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_variant="argh_balanced",
    argh_attention_layers="-9:-5:-2",
    argh_route_topk=16,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
    argh_alpha_importance=0.20,
    argh_beta_edge=0.30,
    argh_gamma_path=0.25,
    argh_eta_bridge=0.15,
    argh_rho_coverage=0.10,
    argh_delta_route_redundancy=0.10,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    variant = str(argh_variant or "argh_balanced").lower()
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        metrics = {
            "routing_available": False,
            "edge_consistency_mean": 0.0,
            "path_coverage": 0.0,
            "bridge_mean": 0.0,
            "routing_entropy": 0.0,
            "harmful_route_redundancy": 0.0,
            "cluster_coverage": 1.0,
        }
        _argh_log(variant, target, selected, metrics, fallback_reason="target_ge_total", attention_layers=argh_attention_layers)
        return torch.tensor(selected, device=device, dtype=torch.long)

    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=image_token.shape[0],
            dense_max_tokens=argh_dense_max_tokens,
        )
        graph = _argh_build_graph(
            routing,
            route_topk=argh_route_topk,
            use_edge_consistency=("no_edge_consistency" not in variant and "node_only" not in variant),
            esp=esp,
        )
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=argh_num_clusters, esp=esp)
        alpha, beta, gamma, eta, rho, delta = _argh_variant_weights(
            variant,
            argh_alpha_importance,
            argh_beta_edge,
            argh_gamma_path,
            argh_eta_bridge,
            argh_rho_coverage,
            argh_delta_route_redundancy,
        )
        if graph is None:
            edge_score = torch.zeros_like(importance)
            path_score = torch.zeros_like(importance)
            bridge_score = torch.zeros_like(importance)
            consistency_node = torch.zeros_like(importance)
            route_profile = z_norm
            routing_available = False
            fallback_reason = route_fallback or "routing_unavailable"
        else:
            edge_score = graph["edge_score"]
            path_score = graph["path_score"]
            bridge_score = graph["bridge_score"]
            consistency_node = graph["consistency_node"]
            route_profile = graph["route_profile"]
            routing_available = True
            fallback_reason = "none"
        base_score = (
            float(alpha) * importance
            + float(beta) * edge_score
            + float(gamma) * path_score
            + float(eta) * bridge_score
        )
        if "node_only" in variant:
            seed_score = importance
        else:
            seed_score = base_score + 0.10 * consistency_node
        seed = int(torch.argmax(seed_score).item())
        selected = _argh_greedy_select(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            rho=rho,
            delta=delta,
            base_score=base_score,
            esp=esp,
        )
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            repair_score = base_score + 0.05 * importance
            selected = _repair_selection(selected, image_attention, repair_score, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _argh_metrics(
            selected=selected,
            route_profile=route_profile,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            graph=graph,
            routing_available=routing_available,
            feature_fallback=feature_fallback,
            route_fallback_reason=fallback_reason,
            esp=esp,
        )
        _argh_log(variant, target, selected, metrics, fallback_reason=fallback_reason, attention_layers=argh_attention_layers)
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        metrics = {"routing_available": False, "route_fallback_reason": exc.__class__.__name__}
        _argh_log(
            variant,
            target,
            selected,
            metrics,
            fallback_reason=exc.__class__.__name__,
            attention_layers=argh_attention_layers,
        )
        return torch.tensor(sorted(selected), device=device, dtype=torch.long)

def _argh_build_graph_fast_exact(routing, route_topk=16, use_edge_consistency=True, esp=1e-6, cache=None, enable_cache=True):
    if not enable_cache or cache is None or not torch.is_tensor(routing):
        return _argh_build_graph(routing, route_topk=route_topk, use_edge_consistency=use_edge_consistency, esp=esp)
    key = (
        int(routing.data_ptr()),
        tuple(int(dim) for dim in routing.shape),
        str(routing.device),
        str(routing.dtype),
        int(route_topk),
        bool(use_edge_consistency),
        float(esp),
    )
    if key not in cache:
        cache[key] = _argh_build_graph(routing, route_topk=route_topk, use_edge_consistency=use_edge_consistency, esp=esp)
    return cache[key]


def _argh_greedy_select_fast_exact(
    seed,
    target,
    route_profile,
    importance,
    edge_score,
    path_score,
    bridge_score,
    consistency_node,
    cluster_ids,
    cluster_count,
    alpha,
    beta,
    gamma,
    eta,
    rho,
    delta,
    base_score,
    esp=1e-6,
):
    seed = int(seed)
    selected = [seed]
    selected_mask = torch.zeros(route_profile.shape[0], device=route_profile.device, dtype=torch.bool)
    selected_mask[seed] = True
    while len(selected) < target:
        rem_tensor = (~selected_mask).nonzero(as_tuple=False).flatten()
        if rem_tensor.numel() == 0:
            break
        sel_tensor = torch.tensor(selected, device=route_profile.device, dtype=torch.long)
        max_sim = torch.mm(route_profile[rem_tensor].float(), route_profile[sel_tensor].float().transpose(0, 1)).max(dim=1).values
        harmful = _argh_harmful_route_redundancy(
            max_sim,
            bridge_score[rem_tensor],
            path_score[rem_tensor],
            consistency_node[rem_tensor],
        )
        cluster_bonus = _stg_cluster_bonus(cluster_ids, cluster_count, rem_tensor, sel_tensor)
        gain = (
            float(alpha) * importance[rem_tensor]
            + float(beta) * edge_score[rem_tensor]
            + float(gamma) * path_score[rem_tensor]
            + float(eta) * bridge_score[rem_tensor]
            + float(rho) * cluster_bonus
            - float(delta) * harmful
        )
        if not torch.isfinite(gain).all():
            gain = base_score[rem_tensor]
        choice_pos = int(torch.argmax(gain).item())
        choice = int(rem_tensor[choice_pos].item())
        selected.append(choice)
        selected_mask[choice] = True
    return selected


def _argh_fast_exact_log(selected_tensor, target, variant, fallback_reason="none", verify_equivalence=False, equivalence_match=None, strict=True):
    selected_count = int(selected_tensor.numel()) if torch.is_tensor(selected_tensor) else len(selected_tensor)
    match_text = "na" if equivalence_match is None else str(bool(equivalence_match))
    print(
        "[ARGH-V1-Fast] "
        f"variant={variant} keep_tokens={target} final_tokens={selected_count} "
        f"verify_equivalence={bool(verify_equivalence)} equivalence_match={match_text} "
        f"strict={bool(strict)} selector_fallback_reason={fallback_reason}",
        flush=True,
    )


def _argh_select_indices_fast_exact(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_variant="argh_balanced",
    argh_attention_layers="-9:-5:-2",
    argh_route_topk=16,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
    argh_alpha_importance=0.20,
    argh_beta_edge=0.30,
    argh_gamma_path=0.25,
    argh_eta_bridge=0.15,
    argh_rho_coverage=0.10,
    argh_delta_route_redundancy=0.10,
    argh_v1_fast_enable_cache=True,
    argh_v1_fast_verify_equivalence=False,
    argh_v1_fast_strict=True,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    variant = str(argh_variant or "argh_balanced").lower()
    verify_equivalence = bool(argh_v1_fast_verify_equivalence)
    strict = bool(argh_v1_fast_strict)
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        metrics = {
            "routing_available": False,
            "edge_consistency_mean": 0.0,
            "path_coverage": 0.0,
            "bridge_mean": 0.0,
            "routing_entropy": 0.0,
            "harmful_route_redundancy": 0.0,
            "cluster_coverage": 1.0,
        }
        _argh_log(variant, target, selected, metrics, fallback_reason="target_ge_total", attention_layers=argh_attention_layers)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_fast_exact_log(selected_tensor, target, variant, fallback_reason="target_ge_total", verify_equivalence=verify_equivalence, equivalence_match=True if verify_equivalence else None, strict=strict)
        return selected_tensor

    fallback_reason = "none"
    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=image_token.shape[0],
            dense_max_tokens=argh_dense_max_tokens,
        )
        graph_cache = {} if argh_v1_fast_enable_cache else None
        graph = _argh_build_graph_fast_exact(
            routing,
            route_topk=argh_route_topk,
            use_edge_consistency=("no_edge_consistency" not in variant and "node_only" not in variant),
            esp=esp,
            cache=graph_cache,
            enable_cache=bool(argh_v1_fast_enable_cache),
        )
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=argh_num_clusters, esp=esp)
        alpha, beta, gamma, eta, rho, delta = _argh_variant_weights(
            variant,
            argh_alpha_importance,
            argh_beta_edge,
            argh_gamma_path,
            argh_eta_bridge,
            argh_rho_coverage,
            argh_delta_route_redundancy,
        )
        if graph is None:
            edge_score = torch.zeros_like(importance)
            path_score = torch.zeros_like(importance)
            bridge_score = torch.zeros_like(importance)
            consistency_node = torch.zeros_like(importance)
            route_profile = z_norm
            routing_available = False
            fallback_reason = route_fallback or "routing_unavailable"
        else:
            edge_score = graph["edge_score"]
            path_score = graph["path_score"]
            bridge_score = graph["bridge_score"]
            consistency_node = graph["consistency_node"]
            route_profile = graph["route_profile"]
            routing_available = True
            fallback_reason = "none"
        base_score = (
            float(alpha) * importance
            + float(beta) * edge_score
            + float(gamma) * path_score
            + float(eta) * bridge_score
        )
        if "node_only" in variant:
            seed_score = importance
        else:
            seed_score = base_score + 0.10 * consistency_node
        seed = int(torch.argmax(seed_score).item())
        selected = _argh_greedy_select_fast_exact(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            rho=rho,
            delta=delta,
            base_score=base_score,
            esp=esp,
        )
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            repair_score = base_score + 0.05 * importance
            selected = _repair_selection(selected, image_attention, repair_score, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _argh_metrics(
            selected=selected,
            route_profile=route_profile,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            graph=graph,
            routing_available=routing_available,
            feature_fallback=feature_fallback,
            route_fallback_reason=fallback_reason,
            esp=esp,
        )
        _argh_log(variant, target, selected, metrics, fallback_reason=fallback_reason, attention_layers=argh_attention_layers)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        metrics = {"routing_available": False, "route_fallback_reason": exc.__class__.__name__}
        fallback_reason = exc.__class__.__name__
        _argh_log(
            variant,
            target,
            selected,
            metrics,
            fallback_reason=fallback_reason,
            attention_layers=argh_attention_layers,
        )
        selected_tensor = torch.tensor(sorted(selected), device=device, dtype=torch.long)

    equivalence_match = None
    if verify_equivalence:
        reference_tensor = _argh_select_indices(
            image_token,
            image_attention,
            new_image_token_num,
            esp=esp,
            pre_projector_tokens=pre_projector_tokens,
            argh_routing_attentions=argh_routing_attentions,
            argh_variant=argh_variant,
            argh_attention_layers=argh_attention_layers,
            argh_route_topk=argh_route_topk,
            argh_num_clusters=argh_num_clusters,
            argh_dense_max_tokens=argh_dense_max_tokens,
            argh_alpha_importance=argh_alpha_importance,
            argh_beta_edge=argh_beta_edge,
            argh_gamma_path=argh_gamma_path,
            argh_eta_bridge=argh_eta_bridge,
            argh_rho_coverage=argh_rho_coverage,
            argh_delta_route_redundancy=argh_delta_route_redundancy,
        )
        equivalence_match = selected_tensor.tolist() == reference_tensor.tolist()
        if not equivalence_match:
            _argh_fast_exact_log(selected_tensor, target, variant, fallback_reason=fallback_reason, verify_equivalence=True, equivalence_match=False, strict=strict)
            if strict:
                raise AssertionError(
                    "ARGH-V1-Fast exact mismatch: "
                    f"fast={selected_tensor.tolist()} reference={reference_tensor.tolist()}"
                )
            return reference_tensor
    _argh_fast_exact_log(selected_tensor, target, variant, fallback_reason=fallback_reason, verify_equivalence=verify_equivalence, equivalence_match=equivalence_match, strict=strict)
    return selected_tensor


def _argh_greedy_select_fast_extreme_exact(
    seed,
    target,
    route_profile,
    importance,
    edge_score,
    path_score,
    bridge_score,
    consistency_node,
    cluster_ids,
    cluster_count,
    alpha,
    beta,
    gamma,
    eta,
    rho,
    delta,
    base_score,
    esp=1e-6,
    enable_route_sim_cache=True,
):
    if not enable_route_sim_cache:
        return _argh_greedy_select_fast_exact(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            rho=rho,
            delta=delta,
            base_score=base_score,
            esp=esp,
        )
    seed = int(seed)
    selected = [seed]
    selected_mask = torch.zeros(route_profile.shape[0], device=route_profile.device, dtype=torch.bool)
    selected_mask[seed] = True
    route_sim = torch.mm(route_profile.float(), route_profile.float().transpose(0, 1))
    max_sim_all = route_sim[:, seed].clone()
    while len(selected) < target:
        rem_tensor = (~selected_mask).nonzero(as_tuple=False).flatten()
        if rem_tensor.numel() == 0:
            break
        sel_tensor = torch.tensor(selected, device=route_profile.device, dtype=torch.long)
        max_sim = max_sim_all[rem_tensor]
        harmful = _argh_harmful_route_redundancy(
            max_sim,
            bridge_score[rem_tensor],
            path_score[rem_tensor],
            consistency_node[rem_tensor],
        )
        cluster_bonus = _stg_cluster_bonus(cluster_ids, cluster_count, rem_tensor, sel_tensor)
        gain = (
            float(alpha) * importance[rem_tensor]
            + float(beta) * edge_score[rem_tensor]
            + float(gamma) * path_score[rem_tensor]
            + float(eta) * bridge_score[rem_tensor]
            + float(rho) * cluster_bonus
            - float(delta) * harmful
        )
        if not torch.isfinite(gain).all():
            gain = base_score[rem_tensor]
        choice_pos = int(torch.argmax(gain).item())
        choice = int(rem_tensor[choice_pos].item())
        selected.append(choice)
        selected_mask[choice] = True
        max_sim_all = torch.maximum(max_sim_all, route_sim[:, choice])
    return selected


def _argh_fast_extreme_log(
    selected_tensor,
    target,
    variant,
    fallback_reason="none",
    verify_equivalence=False,
    equivalence_match=None,
    strict=True,
    route_sim_cache=True,
):
    selected_count = int(selected_tensor.numel()) if torch.is_tensor(selected_tensor) else len(selected_tensor)
    match_text = "na" if equivalence_match is None else str(bool(equivalence_match))
    print(
        "[ARGH-V1-Fast-Extreme] "
        f"variant={variant} keep_tokens={target} final_tokens={selected_count} "
        f"verify_equivalence={bool(verify_equivalence)} equivalence_match={match_text} "
        f"strict={bool(strict)} route_sim_cache={bool(route_sim_cache)} "
        f"selector_fallback_reason={fallback_reason}",
        flush=True,
    )


def _argh_select_indices_fast_extreme_exact(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_variant="argh_balanced",
    argh_attention_layers="-9:-5:-2",
    argh_route_topk=16,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
    argh_alpha_importance=0.20,
    argh_beta_edge=0.30,
    argh_gamma_path=0.25,
    argh_eta_bridge=0.15,
    argh_rho_coverage=0.10,
    argh_delta_route_redundancy=0.10,
    argh_v1_fast_extreme_enable_route_sim_cache=True,
    argh_v1_fast_extreme_verify_equivalence=False,
    argh_v1_fast_extreme_strict=True,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    variant = str(argh_variant or "argh_balanced").lower()
    verify_equivalence = bool(argh_v1_fast_extreme_verify_equivalence)
    strict = bool(argh_v1_fast_extreme_strict)
    route_sim_cache = bool(argh_v1_fast_extreme_enable_route_sim_cache)
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        metrics = {
            "routing_available": False,
            "edge_consistency_mean": 0.0,
            "path_coverage": 0.0,
            "bridge_mean": 0.0,
            "routing_entropy": 0.0,
            "harmful_route_redundancy": 0.0,
            "cluster_coverage": 1.0,
        }
        _argh_log(variant, target, selected, metrics, fallback_reason="target_ge_total", attention_layers=argh_attention_layers)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_fast_extreme_log(
            selected_tensor,
            target,
            variant,
            fallback_reason="target_ge_total",
            verify_equivalence=verify_equivalence,
            equivalence_match=True if verify_equivalence else None,
            strict=strict,
            route_sim_cache=route_sim_cache,
        )
        return selected_tensor

    fallback_reason = "none"
    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=image_token.shape[0],
            dense_max_tokens=argh_dense_max_tokens,
        )
        graph = _argh_build_graph(
            routing,
            route_topk=argh_route_topk,
            use_edge_consistency=("no_edge_consistency" not in variant and "node_only" not in variant),
            esp=esp,
        )
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=argh_num_clusters, esp=esp)
        alpha, beta, gamma, eta, rho, delta = _argh_variant_weights(
            variant,
            argh_alpha_importance,
            argh_beta_edge,
            argh_gamma_path,
            argh_eta_bridge,
            argh_rho_coverage,
            argh_delta_route_redundancy,
        )
        if graph is None:
            edge_score = torch.zeros_like(importance)
            path_score = torch.zeros_like(importance)
            bridge_score = torch.zeros_like(importance)
            consistency_node = torch.zeros_like(importance)
            route_profile = z_norm
            routing_available = False
            fallback_reason = route_fallback or "routing_unavailable"
        else:
            edge_score = graph["edge_score"]
            path_score = graph["path_score"]
            bridge_score = graph["bridge_score"]
            consistency_node = graph["consistency_node"]
            route_profile = graph["route_profile"]
            routing_available = True
            fallback_reason = "none"
        base_score = (
            float(alpha) * importance
            + float(beta) * edge_score
            + float(gamma) * path_score
            + float(eta) * bridge_score
        )
        if "node_only" in variant:
            seed_score = importance
        else:
            seed_score = base_score + 0.10 * consistency_node
        seed = int(torch.argmax(seed_score).item())
        selected = _argh_greedy_select_fast_extreme_exact(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            rho=rho,
            delta=delta,
            base_score=base_score,
            esp=esp,
            enable_route_sim_cache=route_sim_cache,
        )
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            repair_score = base_score + 0.05 * importance
            selected = _repair_selection(selected, image_attention, repair_score, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _argh_metrics(
            selected=selected,
            route_profile=route_profile,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            graph=graph,
            routing_available=routing_available,
            feature_fallback=feature_fallback,
            route_fallback_reason=fallback_reason,
            esp=esp,
        )
        _argh_log(variant, target, selected, metrics, fallback_reason=fallback_reason, attention_layers=argh_attention_layers)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        metrics = {"routing_available": False, "route_fallback_reason": exc.__class__.__name__}
        fallback_reason = exc.__class__.__name__
        _argh_log(
            variant,
            target,
            selected,
            metrics,
            fallback_reason=fallback_reason,
            attention_layers=argh_attention_layers,
        )
        selected_tensor = torch.tensor(sorted(selected), device=device, dtype=torch.long)

    equivalence_match = None
    if verify_equivalence:
        reference_tensor = _argh_select_indices(
            image_token,
            image_attention,
            new_image_token_num,
            esp=esp,
            pre_projector_tokens=pre_projector_tokens,
            argh_routing_attentions=argh_routing_attentions,
            argh_variant=argh_variant,
            argh_attention_layers=argh_attention_layers,
            argh_route_topk=argh_route_topk,
            argh_num_clusters=argh_num_clusters,
            argh_dense_max_tokens=argh_dense_max_tokens,
            argh_alpha_importance=argh_alpha_importance,
            argh_beta_edge=argh_beta_edge,
            argh_gamma_path=argh_gamma_path,
            argh_eta_bridge=argh_eta_bridge,
            argh_rho_coverage=argh_rho_coverage,
            argh_delta_route_redundancy=argh_delta_route_redundancy,
        )
        equivalence_match = selected_tensor.tolist() == reference_tensor.tolist()
        if not equivalence_match:
            _argh_fast_extreme_log(
                selected_tensor,
                target,
                variant,
                fallback_reason=fallback_reason,
                verify_equivalence=True,
                equivalence_match=False,
                strict=strict,
                route_sim_cache=route_sim_cache,
            )
            if strict:
                raise AssertionError(
                    "ARGH-V1-Fast-Extreme exact mismatch: "
                    f"fast_extreme={selected_tensor.tolist()} reference={reference_tensor.tolist()}"
                )
            return reference_tensor
    _argh_fast_extreme_log(
        selected_tensor,
        target,
        variant,
        fallback_reason=fallback_reason,
        verify_equivalence=verify_equivalence,
        equivalence_match=equivalence_match,
        strict=strict,
        route_sim_cache=route_sim_cache,
    )
    return selected_tensor


def _argh_sparse_v1_log(
    selected_tensor,
    target,
    variant,
    *,
    routing_available=False,
    k_edges=8,
    hops=2,
    block_count=0,
    block_mode="none",
    block_size_mean=0.0,
    edge_count=0,
    density=0.0,
    remove_repair=True,
    v1_exact_match=None,
    v1_overlap=None,
    v1_jaccard=None,
    fallback_reason="none",
):
    selected_count = int(selected_tensor.numel()) if torch.is_tensor(selected_tensor) else len(selected_tensor)
    exact_text = "na" if v1_exact_match is None else str(bool(v1_exact_match))
    overlap_text = "na" if v1_overlap is None else f"{float(v1_overlap):.6f}"
    jaccard_text = "na" if v1_jaccard is None else f"{float(v1_jaccard):.6f}"
    print(
        "[ARGH-sparse-v1] "
        f"variant={variant} keep_tokens={int(target)} final_tokens={selected_count} "
        f"routing_available={str(bool(routing_available)).lower()} "
        f"k_edges={int(k_edges)} hops={int(hops)} "
        f"block_count={int(block_count)} block_mode={block_mode or 'none'} "
        f"block_size_mean={float(block_size_mean):.6f} edge_count={int(edge_count)} "
        f"density={float(density):.6f} remove_repair={str(bool(remove_repair)).lower()} "
        f"v1_exact_match={exact_text} v1_overlap={overlap_text} v1_jaccard={jaccard_text} "
        f"selector_fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _argh_sparse_v1_minimal_fill(selected, score, target):
    selected = sorted({int(idx) for idx in selected})
    target = int(target)
    if len(selected) == target:
        return selected
    order = torch.argsort(score.float(), descending=True).tolist()
    seen = set(selected)
    for idx in order:
        idx = int(idx)
        if idx not in seen:
            selected.append(idx)
            seen.add(idx)
        if len(selected) >= target:
            break
    if len(selected) > target:
        selected = sorted(selected, key=lambda idx: (-float(score[int(idx)].item()), int(idx)))[:target]
    return sorted({int(idx) for idx in selected})[:target]


def _argh_select_indices_sparse_v1(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_variant="argh_balanced",
    argh_attention_layers="-9:-5:-2",
    argh_route_topk=16,
    argh_num_clusters=24,
    argh_dense_max_tokens=1024,
    argh_alpha_importance=0.20,
    argh_beta_edge=0.30,
    argh_gamma_path=0.25,
    argh_eta_bridge=0.15,
    argh_rho_coverage=0.10,
    argh_delta_route_redundancy=0.10,
    argh_sparse_v1_k_edges=8,
    argh_sparse_v1_hops=2,
    argh_sparse_v1_symmetric=True,
    argh_sparse_v1_remove_repair=True,
    argh_sparse_v1_verify_against_v1=False,
    argh_sparse_v1_strict=False,
    argh_sparse_v1_block_count=0,
    argh_sparse_v1_block_mode="none",
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    variant = str(argh_variant or "argh_balanced").lower()
    k_edges = max(1, int(argh_sparse_v1_k_edges))
    hops = min(2, max(1, int(argh_sparse_v1_hops)))
    symmetric = bool(argh_sparse_v1_symmetric)
    remove_repair = bool(argh_sparse_v1_remove_repair)
    verify = bool(argh_sparse_v1_verify_against_v1)
    strict = bool(argh_sparse_v1_strict)
    block_count = max(0, int(argh_sparse_v1_block_count))
    block_mode = str(argh_sparse_v1_block_mode or "none").strip().lower()
    if block_count <= 1 or block_mode not in {"contiguous"}:
        block_count = 0
        block_mode = "none"

    if image_token.shape[0] <= target:
        selected_tensor = torch.arange(image_token.shape[0], device=device, dtype=torch.long)
        _argh_sparse_v1_log(
            selected_tensor,
            target,
            variant,
            routing_available=False,
            k_edges=k_edges,
            hops=hops,
            block_count=block_count,
            block_mode=block_mode,
            block_size_mean=float(image_token.shape[0]),
            remove_repair=remove_repair,
            v1_exact_match=True if verify else None,
            v1_overlap=1.0 if verify else None,
            v1_jaccard=1.0 if verify else None,
            fallback_reason="target_ge_total",
        )
        return selected_tensor

    graph = None
    routing_available = False
    fallback_reason = "none"
    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        routing, route_fallback = _argh_route_stack(
            argh_routing_attentions,
            expected_tokens=image_token.shape[0],
            dense_max_tokens=argh_dense_max_tokens,
        )
        graph = _argh_build_graph_sparse_v1(
            routing,
            sparse_k_edges=k_edges,
            sparse_hops=hops,
            sparse_symmetric=symmetric,
            sparse_block_count=block_count,
            sparse_block_mode=block_mode,
            use_edge_consistency=("no_edge_consistency" not in variant and "node_only" not in variant),
            esp=esp,
        )
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=argh_num_clusters, esp=esp)
        alpha, beta, gamma, eta, rho, delta = _argh_variant_weights(
            variant,
            argh_alpha_importance,
            argh_beta_edge,
            argh_gamma_path,
            argh_eta_bridge,
            argh_rho_coverage,
            argh_delta_route_redundancy,
        )
        if graph is None:
            edge_score = torch.zeros_like(importance)
            path_score = torch.zeros_like(importance)
            bridge_score = torch.zeros_like(importance)
            consistency_node = torch.zeros_like(importance)
            route_profile = z_norm
            routing_available = False
            fallback_reason = route_fallback or "routing_unavailable"
        else:
            edge_score = graph["edge_score"]
            path_score = graph["path_score"]
            bridge_score = graph["bridge_score"]
            consistency_node = graph["consistency_node"]
            route_profile = graph["route_profile"]
            routing_available = True
            fallback_reason = "none"
        base_score = (
            float(alpha) * importance
            + float(beta) * edge_score
            + float(gamma) * path_score
            + float(eta) * bridge_score
        )
        if "node_only" in variant:
            seed_score = importance
        else:
            seed_score = base_score + 0.10 * consistency_node
        seed = int(torch.argmax(seed_score).item())
        selected = _argh_greedy_select_fast_extreme_exact(
            seed=seed,
            target=target,
            route_profile=route_profile,
            importance=importance,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            rho=rho,
            delta=delta,
            base_score=base_score,
            esp=esp,
            enable_route_sim_cache=True,
        )
        selected = sorted({int(idx) for idx in selected})
        if len(selected) != target:
            fill_score = base_score + 0.05 * importance
            if remove_repair:
                selected = _argh_sparse_v1_minimal_fill(selected, fill_score, target)
            else:
                selected = _repair_selection(selected, image_attention, fill_score, target)
        selected = sorted({int(idx) for idx in selected})[:target]
        if len(selected) != target:
            selected = _argh_sparse_v1_minimal_fill(selected, base_score + 0.05 * importance, target)
        metrics = _argh_metrics(
            selected=selected,
            route_profile=route_profile,
            edge_score=edge_score,
            path_score=path_score,
            bridge_score=bridge_score,
            consistency_node=consistency_node,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            graph=graph,
            routing_available=routing_available,
            feature_fallback=feature_fallback,
            route_fallback_reason=fallback_reason,
            esp=esp,
        )
        _argh_log(variant, target, selected, metrics, fallback_reason=fallback_reason, attention_layers=argh_attention_layers)
        selected_tensor = torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        fallback_reason = exc.__class__.__name__
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        selected_tensor = torch.tensor(sorted(selected), device=device, dtype=torch.long)
        routing_available = False
        graph = None
        _argh_log(
            variant,
            target,
            selected_tensor.tolist(),
            {"routing_available": False, "route_fallback_reason": fallback_reason},
            fallback_reason=fallback_reason,
            attention_layers=argh_attention_layers,
        )

    log_edge_count = int(graph.get("edge_count", 0)) if isinstance(graph, dict) else 0
    log_density = float(graph.get("density", 0.0)) if isinstance(graph, dict) else 0.0
    log_block_count = int(graph.get("block_count", 0)) if isinstance(graph, dict) else 0
    log_block_mode = str(graph.get("block_mode", "none")) if isinstance(graph, dict) else "none"
    log_block_size_mean = float(graph.get("block_size_mean", 0.0)) if isinstance(graph, dict) else 0.0

    v1_exact_match = None
    v1_overlap = None
    v1_jaccard = None
    if verify:
        reference_tensor = _argh_select_indices(
            image_token,
            image_attention,
            new_image_token_num,
            esp=esp,
            pre_projector_tokens=pre_projector_tokens,
            argh_routing_attentions=argh_routing_attentions,
            argh_variant=argh_variant,
            argh_attention_layers=argh_attention_layers,
            argh_route_topk=argh_route_topk,
            argh_num_clusters=argh_num_clusters,
            argh_dense_max_tokens=argh_dense_max_tokens,
            argh_alpha_importance=argh_alpha_importance,
            argh_beta_edge=argh_beta_edge,
            argh_gamma_path=argh_gamma_path,
            argh_eta_bridge=argh_eta_bridge,
            argh_rho_coverage=argh_rho_coverage,
            argh_delta_route_redundancy=argh_delta_route_redundancy,
        )
        current = selected_tensor.tolist()
        reference = reference_tensor.tolist()
        current_set = set(int(idx) for idx in current)
        reference_set = set(int(idx) for idx in reference)
        overlap_count = len(current_set & reference_set)
        v1_overlap = overlap_count / max(1, len(reference_set))
        v1_jaccard = overlap_count / max(1, len(current_set | reference_set))
        v1_exact_match = current == reference
        if strict and not v1_exact_match:
            _argh_sparse_v1_log(
                selected_tensor,
                target,
                variant,
                routing_available=routing_available,
                k_edges=k_edges,
                hops=hops,
                block_count=log_block_count,
                block_mode=log_block_mode,
                block_size_mean=log_block_size_mean,
                edge_count=log_edge_count,
                density=log_density,
                remove_repair=remove_repair,
                v1_exact_match=v1_exact_match,
                v1_overlap=v1_overlap,
                v1_jaccard=v1_jaccard,
                fallback_reason=fallback_reason,
            )
            raise AssertionError(
                "ARGH-sparse-v1 mismatch against ARGH-V1: "
                f"sparse={current} reference={reference}"
            )
    _argh_sparse_v1_log(
        selected_tensor,
        target,
        variant,
        routing_available=routing_available,
        k_edges=k_edges,
        hops=hops,
        block_count=log_block_count,
        block_mode=log_block_mode,
        block_size_mean=log_block_size_mean,
        edge_count=log_edge_count,
        density=log_density,
        remove_repair=remove_repair,
        v1_exact_match=v1_exact_match,
        v1_overlap=v1_overlap,
        v1_jaccard=v1_jaccard,
        fallback_reason=fallback_reason,
    )
    return selected_tensor


def _argh_build_graph_sparse_v1(
    routing,
    sparse_k_edges=8,
    sparse_hops=2,
    sparse_symmetric=True,
    sparse_block_count=0,
    sparse_block_mode="none",
    use_edge_consistency=True,
    esp=1e-6,
):
    if not torch.is_tensor(routing) or routing.ndim != 3:
        return None
    layers, n, _ = routing.shape
    if n <= 1:
        return None
    mean_route = routing.mean(dim=0)
    if layers > 1 and use_edge_consistency:
        edge_std = routing.std(dim=0, unbiased=False)
        edge_consistency = 1.0 - _minmax(edge_std, esp=esp)
    else:
        edge_consistency = torch.ones_like(mean_route)
    basis = (mean_route * edge_consistency).clamp_min(0.0)
    basis.fill_diagonal_(0.0)
    w = torch.zeros_like(basis)
    k = max(1, int(sparse_k_edges))
    block_count_requested = max(0, int(sparse_block_count))
    block_mode = str(sparse_block_mode or "none").strip().lower()
    use_blocks = block_mode == "contiguous" and block_count_requested > 1
    block_ranges = []
    if use_blocks:
        block_count_actual = min(block_count_requested, n)
        for block_idx in range(block_count_actual):
            start = (block_idx * n) // block_count_actual
            end = ((block_idx + 1) * n) // block_count_actual
            if end <= start:
                continue
            block_ranges.append((start, end))
            block_n = end - start
            if block_n <= 1:
                continue
            block_basis = basis[start:end, start:end]
            block_k = max(1, min(k, block_n - 1))
            top_values, top_indices = torch.topk(block_basis, k=block_k, dim=1)
            block_w = torch.zeros_like(block_basis)
            block_w.scatter_(1, top_indices, top_values)
            w[start:end, start:end] = block_w
    else:
        block_mode = "none"
        top_k = max(1, min(k, n - 1))
        top_values, top_indices = torch.topk(basis, k=top_k, dim=1)
        w.scatter_(1, top_indices, top_values)
    if bool(sparse_symmetric):
        w = torch.maximum(w, w.transpose(0, 1))
    w.fill_diagonal_(0.0)
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(esp)
    hops = min(2, max(1, int(sparse_hops)))
    if hops >= 2:
        path = torch.mm(w, w).clamp_min(0.0)
        path.fill_diagonal_(0.0)
    else:
        path = torch.zeros_like(w)
    in_degree = w.sum(dim=0)
    out_degree = w.sum(dim=1)
    edge_raw = in_degree + out_degree
    path_raw = path.sum(dim=0) + path.sum(dim=1)
    bridge_raw = torch.sqrt((in_degree * out_degree).clamp_min(0.0) + esp) + 0.25 * path_raw
    consistency_node = (edge_consistency * mean_route).sum(dim=0) + (edge_consistency * mean_route).sum(dim=1)
    route_profile = torch.cat([w, w.transpose(0, 1), path, path.transpose(0, 1)], dim=1)
    route_profile = route_profile / route_profile.norm(dim=1, keepdim=True).clamp_min(esp)
    edge_count = int((w > 0).sum().item())
    density = float(edge_count / max(1, n * (n - 1)))
    if block_ranges:
        block_count = len(block_ranges)
        block_size_mean = float(sum(end - start for start, end in block_ranges) / max(1, block_count))
    else:
        block_count = 0
        block_size_mean = float(n)
    return {
        "w": w,
        "path": path,
        "edge_consistency": edge_consistency,
        "edge_score": _dpg_score_term(_minmax(edge_raw, esp=esp), enabled=True, esp=esp),
        "path_score": _dpg_score_term(_minmax(path_raw, esp=esp), enabled=True, esp=esp),
        "bridge_score": _dpg_score_term(_minmax(bridge_raw, esp=esp), enabled=True, esp=esp),
        "consistency_node": _dpg_score_term(_minmax(consistency_node, esp=esp), enabled=True, esp=esp),
        "route_profile": route_profile,
        "routing_entropy": float(_normalized_entropy(w.sum(dim=0), esp=esp).item()),
        "edge_consistency_mean": float(edge_consistency.mean().item()),
        "edge_count": edge_count,
        "density": density,
        "block_count": block_count,
        "block_mode": block_mode if block_count > 0 else "none",
        "block_size_mean": block_size_mean,
    }


def _argh_route_stack(route_signal, expected_tokens, dense_max_tokens=1024):
    if not torch.is_tensor(route_signal):
        return None, "routing_missing"
    route = route_signal.float()
    if route.ndim == 2:
        route = route.unsqueeze(0)
    if route.ndim == 4 and route.shape[0] == 1:
        route = route[0]
    if route.ndim != 3:
        return None, "routing_bad_rank"
    if route.shape[-1] != int(expected_tokens) or route.shape[-2] != int(expected_tokens):
        return None, "routing_token_mismatch"
    if int(expected_tokens) > int(dense_max_tokens):
        return None, "routing_dense_limit"
    route = route.clamp_min(0.0)
    route = route / route.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return route, "none"


def _argh_build_graph(routing, route_topk=16, use_edge_consistency=True, esp=1e-6):
    if not torch.is_tensor(routing) or routing.ndim != 3:
        return None
    layers, n, _ = routing.shape
    if n <= 1:
        return None
    mean_route = routing.mean(dim=0)
    if layers > 1 and use_edge_consistency:
        edge_std = routing.std(dim=0, unbiased=False)
        edge_consistency = 1.0 - _minmax(edge_std, esp=esp)
    else:
        edge_consistency = torch.ones_like(mean_route)
    w = (mean_route * edge_consistency).clamp_min(0.0)
    w = 0.5 * (w + w.transpose(0, 1))
    w.fill_diagonal_(0.0)
    k = max(1, min(int(route_topk), n - 1))
    if k < n - 1:
        top_values, top_indices = torch.topk(w, k=k, dim=1)
        sparse = torch.zeros_like(w)
        sparse.scatter_(1, top_indices, top_values)
        w = torch.maximum(sparse, sparse.transpose(0, 1))
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(esp)
    path = torch.mm(w, w).clamp_min(0.0)
    path.fill_diagonal_(0.0)
    in_degree = w.sum(dim=0)
    out_degree = w.sum(dim=1)
    edge_raw = in_degree + out_degree
    path_raw = path.sum(dim=0) + path.sum(dim=1)
    bridge_raw = torch.sqrt((in_degree * out_degree).clamp_min(0.0) + esp) + 0.25 * path_raw
    consistency_node = (edge_consistency * mean_route).sum(dim=0) + (edge_consistency * mean_route).sum(dim=1)
    route_profile = torch.cat([w, w.transpose(0, 1), path, path.transpose(0, 1)], dim=1)
    route_profile = route_profile / route_profile.norm(dim=1, keepdim=True).clamp_min(esp)
    return {
        "w": w,
        "path": path,
        "edge_consistency": edge_consistency,
        "edge_score": _dpg_score_term(_minmax(edge_raw, esp=esp), enabled=True, esp=esp),
        "path_score": _dpg_score_term(_minmax(path_raw, esp=esp), enabled=True, esp=esp),
        "bridge_score": _dpg_score_term(_minmax(bridge_raw, esp=esp), enabled=True, esp=esp),
        "consistency_node": _dpg_score_term(_minmax(consistency_node, esp=esp), enabled=True, esp=esp),
        "route_profile": route_profile,
        "routing_entropy": float(_normalized_entropy(w.sum(dim=0), esp=esp).item()),
        "edge_consistency_mean": float(edge_consistency.mean().item()),
    }


def _argh_variant_weights(variant, alpha, beta, gamma, eta, rho, delta):
    variant = str(variant or "").lower()
    alpha, beta, gamma, eta, rho, delta = map(float, (alpha, beta, gamma, eta, rho, delta))
    if "no_multihop" in variant:
        gamma = 0.0
    if "no_bridge" in variant:
        eta = 0.0
    if "no_route_redundancy" in variant:
        delta = 0.0
    if "node_only" in variant:
        alpha = max(alpha, 0.70)
        beta = 0.0
        gamma = 0.0
        eta = 0.0
        rho = max(rho, 0.20)
        delta = 0.0
    if "strong_path" in variant:
        alpha = 0.15
        beta = 0.25
        gamma = 0.45
        eta = max(eta, 0.15)
        rho = max(rho, 0.10)
    total = max(alpha + beta + gamma + eta, 1e-6)
    scale = min(1.0, total)
    return alpha / total * scale, beta / total * scale, gamma / total * scale, eta / total * scale, rho, delta


def _argh_harmful_route_redundancy(max_sim, bridge_score, path_score, consistency_score):
    return (
        max_sim.float().clamp(0.0, 1.0)
        * (1.0 - bridge_score.float()).clamp(0.0, 1.0)
        * (1.0 - path_score.float()).clamp(0.0, 1.0)
        * (1.0 - consistency_score.float()).clamp(0.0, 1.0)
    )


def _argh_greedy_select(
    seed,
    target,
    route_profile,
    importance,
    edge_score,
    path_score,
    bridge_score,
    consistency_node,
    cluster_ids,
    cluster_count,
    alpha,
    beta,
    gamma,
    eta,
    rho,
    delta,
    base_score,
    esp=1e-6,
):
    selected = [int(seed)]
    all_indices = list(range(route_profile.shape[0]))
    while len(selected) < target:
        remaining = [idx for idx in all_indices if idx not in selected]
        if not remaining:
            break
        rem_tensor = torch.tensor(remaining, device=route_profile.device, dtype=torch.long)
        sel_tensor = torch.tensor(selected, device=route_profile.device, dtype=torch.long)
        max_sim = torch.mm(route_profile[rem_tensor].float(), route_profile[sel_tensor].float().transpose(0, 1)).max(dim=1).values
        harmful = _argh_harmful_route_redundancy(
            max_sim,
            bridge_score[rem_tensor],
            path_score[rem_tensor],
            consistency_node[rem_tensor],
        )
        cluster_bonus = _stg_cluster_bonus(cluster_ids, cluster_count, rem_tensor, sel_tensor)
        gain = (
            float(alpha) * importance[rem_tensor]
            + float(beta) * edge_score[rem_tensor]
            + float(gamma) * path_score[rem_tensor]
            + float(eta) * bridge_score[rem_tensor]
            + float(rho) * cluster_bonus
            - float(delta) * harmful
        )
        if not torch.isfinite(gain).all():
            gain = base_score[rem_tensor]
        choice_pos = int(torch.argmax(gain).item())
        selected.append(int(remaining[choice_pos]))
    return selected


def _argh_metrics(
    selected,
    route_profile,
    edge_score,
    path_score,
    bridge_score,
    consistency_node,
    cluster_ids,
    cluster_count,
    graph=None,
    routing_available=False,
    feature_fallback=False,
    route_fallback_reason="none",
    esp=1e-6,
):
    if not selected:
        return {
            "routing_available": bool(routing_available),
            "route_fallback_reason": route_fallback_reason,
            "feature_fallback": bool(feature_fallback),
        }
    idx = torch.tensor(selected, device=route_profile.device, dtype=torch.long)
    chosen = route_profile[idx].float()
    if len(selected) > 1:
        sim = torch.mm(chosen, chosen.transpose(0, 1)).clamp(0.0, 1.0)
        mask = torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)
        pair_sim = sim[mask]
        bridge_pair = torch.minimum(bridge_score[idx].unsqueeze(0), bridge_score[idx].unsqueeze(1))[mask]
        path_pair = torch.minimum(path_score[idx].unsqueeze(0), path_score[idx].unsqueeze(1))[mask]
        consistency_pair = torch.minimum(consistency_node[idx].unsqueeze(0), consistency_node[idx].unsqueeze(1))[mask]
        harmful = _argh_harmful_route_redundancy(pair_sim, bridge_pair, path_pair, consistency_pair)
        harmful_mean = float(harmful.mean().item())
    else:
        harmful_mean = 0.0
    if torch.is_tensor(cluster_ids):
        selected_clusters = cluster_ids[idx]
        hist = torch.bincount(selected_clusters, minlength=int(cluster_count)).float()
        coverage_entropy = float(_normalized_entropy(hist, esp=esp).item())
        cluster_coverage = float((hist > 0).sum().item() / max(1, int(cluster_count)))
    else:
        coverage_entropy = 0.0
        cluster_coverage = 0.0
    return {
        "routing_available": bool(routing_available),
        "route_fallback_reason": route_fallback_reason,
        "edge_consistency_mean": float(graph.get("edge_consistency_mean", 0.0)) if isinstance(graph, dict) else 0.0,
        "path_coverage": float(path_score[idx].float().mean().item()),
        "bridge_mean": float(bridge_score[idx].float().mean().item()),
        "routing_entropy": float(graph.get("routing_entropy", 0.0)) if isinstance(graph, dict) else 0.0,
        "harmful_route_redundancy": harmful_mean,
        "coverage_entropy": coverage_entropy,
        "cluster_coverage": cluster_coverage,
        "feature_fallback": bool(feature_fallback),
    }


def _argh_log(variant, keep_tokens, selected, metrics, fallback_reason, attention_layers):
    route_reason = metrics.get("route_fallback_reason", fallback_reason or "none")
    print(
        "[ARGH] "
        f"mode=argh_holov variant={variant or 'argh_balanced'} keep_tokens={int(keep_tokens)} "
        f"final_tokens={int(len(selected))} "
        f"routing_available={str(bool(metrics.get('routing_available', False))).lower()} "
        f"route_fallback_reason={route_reason or 'none'} "
        f"edge_consistency_mean={float(metrics.get('edge_consistency_mean', 0.0)):.6f} "
        f"path_coverage={float(metrics.get('path_coverage', 0.0)):.6f} "
        f"bridge_mean={float(metrics.get('bridge_mean', 0.0)):.6f} "
        f"routing_entropy={float(metrics.get('routing_entropy', 0.0)):.6f} "
        f"harmful_route_redundancy={float(metrics.get('harmful_route_redundancy', 0.0)):.6f} "
        f"cluster_coverage={float(metrics.get('cluster_coverage', 0.0)):.6f} "
        f"coverage_entropy={float(metrics.get('coverage_entropy', 0.0)):.6f} "
        f"feature_fallback_to_post_projector={str(bool(metrics.get('feature_fallback', False))).lower()} "
        f"attention_layers={attention_layers} fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )



def _argh_lite2_candidate_pool(image_token, image_attention, num_patches, target, candidate_multiplier=2, esp=1e-6):
    device = image_token.device
    ranges, _, allocated, token_scores = _holov_patch_state(image_token, image_attention, num_patches, target, esp=esp)
    holov_selected = _holov_select_indices(image_token, image_attention, num_patches, target, esp=esp)
    if holov_selected.numel() == 0:
        holov_selected = torch.topk(image_attention.float(), k=min(target, image_attention.numel())).indices
    mult = max(1.0, float(candidate_multiplier or 1.0))
    finite_scores = _finite_holov_score(token_scores, image_attention)
    pool_parts = []
    for patch_idx, (start, end) in enumerate(ranges):
        patch_size = int(end - start)
        if patch_size <= 0:
            continue
        alloc = int(allocated[patch_idx].item()) if patch_idx < len(allocated) else 0
        quota = min(patch_size, max(alloc, int(math.ceil(mult * max(alloc, 1)))))
        if quota >= patch_size:
            pool_parts.append(torch.arange(start, end, device=device, dtype=torch.long))
        elif quota > 0:
            _, top_local = torch.topk(finite_scores[start:end], k=quota)
            pool_parts.append(top_local + start)
    if pool_parts:
        candidate_pool = torch.cat(pool_parts + [holov_selected.long().to(device)])
    else:
        candidate_pool = holov_selected.long().to(device)
    return torch.unique(candidate_pool.long(), sorted=True), torch.unique(holov_selected.long().to(device), sorted=True), finite_scores


def _argh_lite2_local_diversity(image_token, candidate_pool, esp=1e-6):
    if not torch.is_tensor(candidate_pool) or candidate_pool.numel() == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.float32)
    cand = image_token[candidate_pool].float()
    if cand.shape[0] <= 1:
        return torch.zeros(cand.shape[0], device=image_token.device, dtype=torch.float32)
    cand_norm = cand / (cand.norm(dim=1, keepdim=True) + esp)
    centroid = cand_norm.mean(dim=0, keepdim=True)
    centroid = centroid / (centroid.norm(dim=1, keepdim=True) + esp)
    novelty = 1.0 - (cand_norm * centroid).sum(dim=1).clamp(-1.0, 1.0)
    return _minmax(novelty, esp=esp)


def _argh_lite2_log(keep_tokens, selected, holov_selected, candidate_pool, lambda_route, mu_diversity, core_ratio, candidate_multiplier, route_flow, fallback_reason="none"):
    try:
        selected_set = {int(x) for x in selected}
        holov_set = {int(x) for x in holov_selected.tolist()} if torch.is_tensor(holov_selected) else set()
        overlap = len(selected_set & holov_set) / max(1, len(holov_set))
        route_mean = float(route_flow.float().mean().item()) if torch.is_tensor(route_flow) and route_flow.numel() else 0.0
        print(
            "[ARGH-Lite2] "
            f"mode=argh_lite2 keep_tokens={int(keep_tokens)} final_tokens={int(len(selected))} "
            f"core_ratio={float(core_ratio):.3f} candidate_multiplier={float(candidate_multiplier):.3f} "
            f"candidate_pool_size={int(candidate_pool.numel()) if torch.is_tensor(candidate_pool) else 0} "
            f"overlap_with_holov={overlap:.6f} lambda_route={float(lambda_route):.6f} "
            f"mu_diversity={float(mu_diversity):.6f} route_source=attention_local_avg_pool1d "
            f"route_flow_mean={route_mean:.6f} selector_fallback_reason={fallback_reason or 'none'}",
            flush=True,
        )
    except Exception:
        pass

def _argh_lite3_default_replace_budget(target, replace_budget):
    try:
        budget = int(replace_budget)
    except Exception:
        budget = -1
    if budget >= 0:
        return min(int(target), budget)
    if int(target) <= 64:
        return 1
    if int(target) <= 128:
        return 2
    return 4


def _argh_lite3_log(keep_tokens, selected, holov_selected, candidate_pool, lambda_flow, replace_budget, candidate_multiplier, route_flow, flow_clip, fallback_reason="none"):
    try:
        selected_set = {int(x) for x in selected}
        holov_set = {int(x) for x in holov_selected.tolist()} if torch.is_tensor(holov_selected) else set()
        overlap = len(selected_set & holov_set) / max(1, len(holov_set))
        replaced = len(selected_set - holov_set)
        route_mean = float(route_flow.float().mean().item()) if torch.is_tensor(route_flow) and route_flow.numel() else 0.0
        print(
            "[ARGH-Lite3] "
            f"mode=argh_lite3 keep_tokens={int(keep_tokens)} final_tokens={int(len(selected))} "
            f"replace_budget={int(replace_budget)} replaced_tokens={int(replaced)} "
            f"candidate_multiplier={float(candidate_multiplier):.3f} "
            f"candidate_pool_size={int(candidate_pool.numel()) if torch.is_tensor(candidate_pool) else 0} "
            f"overlap_with_holov={overlap:.6f} lambda_flow={float(lambda_flow):.6f} "
            f"flow_clip={float(flow_clip):.6f} route_source=attention_local_degree_norm "
            f"route_flow_mean={route_mean:.6f} selector_fallback_reason={fallback_reason or 'none'}",
            flush=True,
        )
    except Exception:
        pass


def _argh_lite3_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=1e-6, argh_lite3_lambda_flow=0.01, argh_lite3_replace_budget=-1, argh_lite3_candidate_multiplier=2, argh_lite3_window_size=16, argh_lite3_flow_clip=0.05):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        result = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_lite3_log(target, selected, result, result, argh_lite3_lambda_flow, 0, argh_lite3_candidate_multiplier, image_attention.float(), argh_lite3_flow_clip, "no_prune_needed")
        return result
    try:
        candidate_pool, holov_selected, holov_score = _argh_lite2_candidate_pool(
            image_token,
            image_attention,
            num_patches,
            target,
            candidate_multiplier=argh_lite3_candidate_multiplier,
            esp=esp,
        )
        holov_selected = _repair_selection(holov_selected.tolist(), image_attention, holov_score, target)
        holov_selected = torch.tensor(sorted({int(idx) for idx in holov_selected})[:target], device=device, dtype=torch.long)
        if holov_selected.numel() < target:
            repaired = _repair_selection(holov_selected.tolist(), image_attention, holov_score, target)
            holov_selected = torch.tensor(sorted({int(idx) for idx in repaired})[:target], device=device, dtype=torch.long)
        candidate_pool = torch.unique(torch.cat([candidate_pool.to(device), holov_selected.to(device)]), sorted=True)
        replace_budget = _argh_lite3_default_replace_budget(target, argh_lite3_replace_budget)
        replace_budget = min(replace_budget, target)
        route_flow, _ = _argh_lite_fast_route_flow(image_attention.float(), window_size=argh_lite3_window_size, esp=esp)
        if replace_budget <= 0:
            selected = sorted(holov_selected.tolist())[:target]
            _argh_lite3_log(target, selected, holov_selected, candidate_pool, argh_lite3_lambda_flow, 0, argh_lite3_candidate_multiplier, route_flow, argh_lite3_flow_clip, "replace_budget_zero")
            return torch.tensor(selected, device=device, dtype=torch.long)

        base = _minmax(holov_score.float(), esp=esp)
        flow = _minmax(route_flow.float(), esp=esp)
        if float(argh_lite3_flow_clip or 0.0) > 0.0:
            flow = flow.clamp(max=float(argh_lite3_flow_clip))
        score = base * (1.0 + float(argh_lite3_lambda_flow) * flow)
        if not torch.isfinite(score).all():
            score = base

        core_count = max(0, min(target, target - replace_budget))
        if core_count > 0:
            core_order = torch.topk(base[holov_selected].float(), k=min(core_count, holov_selected.numel())).indices
            core = torch.unique(holov_selected[core_order].long(), sorted=True)
        else:
            core = torch.zeros(0, device=device, dtype=torch.long)
        core_set = {int(idx) for idx in core.tolist()}
        boundary = [int(idx) for idx in candidate_pool.tolist() if int(idx) not in core_set]
        selected = list(core_set)
        remaining = target - len(selected)
        if remaining > 0 and boundary:
            boundary_tensor = torch.tensor(boundary, device=device, dtype=torch.long)
            _, order = torch.topk(score[boundary_tensor], k=min(remaining, boundary_tensor.numel()))
            selected.extend(boundary_tensor[order].tolist())
        if len(set(selected)) < target:
            for idx in holov_selected.tolist():
                if int(idx) not in selected:
                    selected.append(int(idx))
                if len(set(selected)) >= target:
                    break
        selected = sorted({int(idx) for idx in selected})[:target]
        if len(selected) < target:
            selected = _repair_selection(selected, image_attention, score, target)
            selected = sorted({int(idx) for idx in selected})[:target]
        selected_set = set(selected)
        holov_set = {int(idx) for idx in holov_selected.tolist()}
        if len(selected_set - holov_set) > replace_budget:
            selected = sorted(holov_selected.tolist())[:target]
            _argh_lite3_log(target, selected, holov_selected, candidate_pool, argh_lite3_lambda_flow, replace_budget, argh_lite3_candidate_multiplier, route_flow, argh_lite3_flow_clip, "replace_budget_guard")
            return torch.tensor(selected, device=device, dtype=torch.long)
        _argh_lite3_log(target, selected, holov_selected, candidate_pool, argh_lite3_lambda_flow, replace_budget, argh_lite3_candidate_multiplier, route_flow, argh_lite3_flow_clip, "none")
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        _, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, target, esp=esp)
        holov_selected = _holov_select_indices(image_token, image_attention, num_patches, target, esp=esp)
        selected = _repair_selection(holov_selected.tolist(), image_attention, _finite_holov_score(token_scores, image_attention), target)
        selected = sorted({int(idx) for idx in selected})[:target]
        _argh_lite3_log(target, selected, holov_selected, holov_selected, argh_lite3_lambda_flow, 0, argh_lite3_candidate_multiplier, image_attention.float(), argh_lite3_flow_clip, exc.__class__.__name__)
        return torch.tensor(selected, device=device, dtype=torch.long)


def _argh_lite2_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=1e-6, argh_lite2_lambda_route=0.05, argh_lite2_mu_diversity=0.0, argh_lite2_core_ratio=0.80, argh_lite2_candidate_multiplier=2, argh_lite2_window_size=16, argh_lite2_seed=0):
    del argh_lite2_seed
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        result = torch.tensor(selected, device=device, dtype=torch.long)
        _argh_lite2_log(target, selected, result, result, argh_lite2_lambda_route, argh_lite2_mu_diversity, argh_lite2_core_ratio, argh_lite2_candidate_multiplier, image_attention.float(), "no_prune_needed")
        return result
    try:
        candidate_pool, holov_selected, holov_score = _argh_lite2_candidate_pool(image_token, image_attention, num_patches, target, candidate_multiplier=argh_lite2_candidate_multiplier, esp=esp)
        holov_selected = _repair_selection(holov_selected.tolist(), image_attention, holov_score, target)
        holov_selected = torch.tensor(sorted({int(idx) for idx in holov_selected})[:target], device=device, dtype=torch.long)
        if holov_selected.numel() < target:
            repaired = _repair_selection(holov_selected.tolist(), image_attention, holov_score, target)
            holov_selected = torch.tensor(sorted({int(idx) for idx in repaired})[:target], device=device, dtype=torch.long)
        candidate_pool = torch.unique(torch.cat([candidate_pool.to(device), holov_selected.to(device)]), sorted=True)
        ratio = max(0.0, min(1.0, float(argh_lite2_core_ratio or 0.0)))
        core_count = min(target, int(math.ceil(target * ratio)))
        if core_count > 0:
            core_rank = torch.topk(image_attention[holov_selected].float(), k=min(core_count, holov_selected.numel())).indices
            core = torch.unique(holov_selected[core_rank].long(), sorted=True)
        else:
            core = torch.zeros(0, device=device, dtype=torch.long)
        route_flow, _ = _argh_lite_fast_route_flow(image_attention.float(), window_size=argh_lite2_window_size, esp=esp)
        if core.numel() >= target:
            selected = sorted(core[:target].tolist())
            _argh_lite2_log(target, selected, holov_selected, candidate_pool, argh_lite2_lambda_route, argh_lite2_mu_diversity, ratio, argh_lite2_candidate_multiplier, route_flow, "core_ratio_full")
            return torch.tensor(selected, device=device, dtype=torch.long)
        route_term = _minmax(route_flow.float(), esp=esp)
        diversity = torch.zeros_like(route_term)
        if float(argh_lite2_mu_diversity or 0.0) != 0.0 and candidate_pool.numel() > 0:
            diversity[candidate_pool] = _argh_lite2_local_diversity(image_token, candidate_pool, esp=esp)
        base = _minmax(holov_score.float(), esp=esp)
        score = base + float(argh_lite2_lambda_route) * route_term + float(argh_lite2_mu_diversity) * diversity
        if not torch.isfinite(score).all():
            score = base
        core_set = {int(idx) for idx in core.tolist()}
        fill_candidates = [int(idx) for idx in candidate_pool.tolist() if int(idx) not in core_set]
        selected = list(core_set)
        remaining = target - len(selected)
        if remaining > 0 and fill_candidates:
            fill_tensor = torch.tensor(fill_candidates, device=device, dtype=torch.long)
            _, fill_order = torch.topk(score[fill_tensor], k=min(remaining, fill_tensor.numel()))
            selected.extend(fill_tensor[fill_order].tolist())
        if len(set(selected)) < target:
            selected = _repair_selection(selected, image_attention, score, target)
        selected = sorted({int(idx) for idx in selected})
        if len(selected) < target:
            selected = _repair_selection(selected, image_attention, score, target)
            selected = sorted({int(idx) for idx in selected})
        selected = selected[:target]
        _argh_lite2_log(target, selected, holov_selected, candidate_pool, argh_lite2_lambda_route, argh_lite2_mu_diversity, ratio, argh_lite2_candidate_multiplier, route_flow, "none")
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        _, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, target, esp=esp)
        holov_selected = _holov_select_indices(image_token, image_attention, num_patches, target, esp=esp)
        selected = _repair_selection(holov_selected.tolist(), image_attention, _finite_holov_score(token_scores, image_attention), target)
        selected = sorted({int(idx) for idx in selected})[:target]
        _argh_lite2_log(target, selected, holov_selected, holov_selected, argh_lite2_lambda_route, argh_lite2_mu_diversity, argh_lite2_core_ratio, argh_lite2_candidate_multiplier, image_attention.float(), exc.__class__.__name__)
        return torch.tensor(selected, device=device, dtype=torch.long)

def _argh_lite_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    argh_routing_attentions=None,
    argh_lite_k_edges=2,
    argh_lite_window_size=16,
    argh_lite_sampling_mode="topk",
    argh_lite_alpha_diversity=0.10,
    argh_lite_core_ratio=0.0,
    argh_lite_candidate_pool=0,
    argh_lite_seed=0,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        _argh_lite_log(
            target,
            selected,
            {
                "routing_available": False,
                "route_fallback_reason": "target_ge_total",
                "route_flow_mean": 0.0,
                "local_diversity_mean": 0.0,
                "routing_entropy": 0.0,
                "coverage_entropy": 1.0,
                "cluster_coverage": 1.0,
            },
            fallback_reason="target_ge_total",
        )
        return torch.tensor(selected, device=device, dtype=torch.long)

    try:
        full_importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True, esp=esp)
        candidate_pool = int(max(0, int(argh_lite_candidate_pool)))
        pool_indices = None
        work_image_token = image_token
        work_attention = image_attention.float()
        work_pre_projector = pre_projector_tokens
        work_route_signal = argh_routing_attentions
        if candidate_pool > 0 and candidate_pool < image_token.shape[0]:
            pool_size = max(target, candidate_pool)
            pool_indices = torch.sort(torch.topk(full_importance, k=pool_size).indices).values
            work_image_token = image_token[pool_indices]
            work_attention = image_attention.float()[pool_indices]
            if torch.is_tensor(pre_projector_tokens) and pre_projector_tokens.shape[0] == image_token.shape[0]:
                work_pre_projector = pre_projector_tokens[pool_indices]
            work_route_signal = _argh_lite_slice_route_signal(argh_routing_attentions, pool_indices)

        fast_lite = int(argh_lite_k_edges) <= 0 or str(argh_lite_sampling_mode or "").lower() in {"fast", "conv", "window"}
        if fast_lite:
            importance = _dpg_score_term(_minmax(work_attention.float(), esp=esp), enabled=True, esp=esp)
            route_flow, routing_entropy = _argh_lite_fast_route_flow(
                work_attention.float(),
                window_size=argh_lite_window_size,
                esp=esp,
            )
            route_flow = _dpg_score_term(_minmax(route_flow, esp=esp), enabled=True, esp=esp)
            alpha_diversity = float(argh_lite_alpha_diversity)
            route_weight = 0.25 if alpha_diversity <= 0 else alpha_diversity
            local_diversity = torch.zeros_like(importance)
            score = importance + route_weight * route_flow
            if not torch.isfinite(score).all():
                score = importance
            selected_work = _argh_lite_select_with_core(score, importance, target, argh_lite_core_ratio)
            if len(selected_work) != target:
                selected_work = _repair_selection(selected_work, work_attention, score, target)
            selected_work = sorted(int(idx) for idx in selected_work[:target])
            if pool_indices is not None:
                selected = sorted(int(pool_indices[idx].item()) for idx in selected_work)
            else:
                selected = selected_work
            metrics = _argh_lite_metrics(
                selected=selected_work,
                route_flow=route_flow,
                local_diversity=local_diversity,
                cluster_ids=None,
                cluster_count=0,
                routing_available=True,
                route_fallback_reason="fast_local_propagation",
                feature_fallback=False,
                routing_entropy=routing_entropy,
                esp=esp,
            )
            _argh_lite_log(target, selected, metrics, fallback_reason="fast_local_propagation")
            return torch.tensor(selected, device=device, dtype=torch.long)

        z, feature_fallback = _dpg_feature_tokens(
            image_token=work_image_token,
            pre_projector_tokens=work_pre_projector,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        route_flow, routing_available, route_reason, routing_entropy = _argh_lite_route_flow(
            z_norm=z_norm,
            image_attention=work_attention.float(),
            route_signal=work_route_signal,
            k_edges=argh_lite_k_edges,
            window_size=argh_lite_window_size,
            sampling_mode=argh_lite_sampling_mode,
            seed=argh_lite_seed,
            esp=esp,
        )
        cluster_ids, cluster_count, novelty = _dpg_clusters(z_norm, num_clusters=max(2, min(24, work_image_token.shape[0])), esp=esp)
        importance = _dpg_score_term(_minmax(work_attention.float(), esp=esp), enabled=True, esp=esp)
        local_diversity = _dpg_score_term(_minmax(novelty, esp=esp), enabled=True, esp=esp)
        route_flow = _dpg_score_term(_minmax(route_flow, esp=esp), enabled=True, esp=esp)
        score = importance + 0.25 * route_flow + float(argh_lite_alpha_diversity) * local_diversity
        if not torch.isfinite(score).all():
            score = importance
        selected_work = _argh_lite_select_with_core(score, importance, target, argh_lite_core_ratio)
        if len(selected_work) != target:
            selected_work = _repair_selection(selected_work, work_attention, score, target)
        selected_work = sorted(int(idx) for idx in selected_work[:target])
        if pool_indices is not None:
            selected = sorted(int(pool_indices[idx].item()) for idx in selected_work)
        else:
            selected = selected_work
        metrics = _argh_lite_metrics(
            selected=selected_work,
            route_flow=route_flow,
            local_diversity=local_diversity,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            routing_available=routing_available,
            route_fallback_reason=route_reason,
            feature_fallback=feature_fallback,
            routing_entropy=routing_entropy,
            esp=esp,
        )
        _argh_lite_log(target, selected, metrics, fallback_reason=route_reason)
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        metrics = {
            "routing_available": False,
            "route_fallback_reason": exc.__class__.__name__,
            "feature_fallback": True,
        }
        _argh_lite_log(target, selected, metrics, fallback_reason=exc.__class__.__name__)
        return torch.tensor(sorted(selected), device=device, dtype=torch.long)


def _argh_lite_select_with_core(score, importance, target, core_ratio=0.0):
    keep = int(target)
    ratio = max(0.0, min(1.0, float(core_ratio or 0.0)))
    core_k = int(round(keep * ratio))
    core_k = max(0, min(keep, core_k))
    selected = []
    if core_k > 0:
        core = torch.topk(importance.float(), k=core_k).indices.tolist()
        selected.extend(int(idx) for idx in core)
    fill_score = score.float().clone()
    if not torch.isfinite(fill_score).all():
        fill_score = importance.float().clone()
    for idx in set(selected):
        fill_score[int(idx)] = float("-inf")
    need = keep - len(set(selected))
    if need > 0:
        fill = torch.topk(fill_score, k=min(need, int(torch.isfinite(fill_score).sum().item()))).indices.tolist()
        selected.extend(int(idx) for idx in fill)
    return sorted(set(selected))


def _argh_lite_fast_route_flow(image_attention, window_size=8, esp=1e-6):
    attn = image_attention.float().clamp_min(0.0)
    if attn.numel() <= 1:
        return attn, 0.0
    window = max(1, int(window_size))
    kernel = min(attn.numel(), 2 * window + 1)
    pad = kernel // 2
    x = attn.view(1, 1, -1)
    smoothed = torch.nn.functional.avg_pool1d(x, kernel_size=kernel, stride=1, padding=pad).view(-1)
    if smoothed.numel() > attn.numel():
        smoothed = smoothed[: attn.numel()]
    elif smoothed.numel() < attn.numel():
        smoothed = torch.nn.functional.pad(smoothed, (0, attn.numel() - smoothed.numel()))
    flow = attn + smoothed
    routing_entropy = float(_normalized_entropy(flow.float().clamp_min(0.0), esp=esp).item())
    return flow, routing_entropy


def _argh_lite_slice_route_signal(route_signal, indices):
    if not torch.is_tensor(route_signal):
        return route_signal
    if not torch.is_tensor(indices) or indices.numel() == 0:
        return route_signal
    idx = indices.to(device=route_signal.device, dtype=torch.long)
    if route_signal.ndim >= 2 and route_signal.shape[-1] >= int(idx.max().item()) + 1 and route_signal.shape[-2] >= int(idx.max().item()) + 1:
        return route_signal.index_select(-2, idx).index_select(-1, idx)
    return route_signal


def _argh_lite_route_flow(
    z_norm,
    image_attention,
    route_signal=None,
    k_edges=2,
    window_size=16,
    sampling_mode="topk",
    seed=0,
    esp=1e-6,
):
    n = int(z_norm.shape[0])
    device = z_norm.device
    offsets = torch.arange(-int(window_size), int(window_size) + 1, device=device)
    offsets = offsets[offsets != 0]
    if offsets.numel() == 0:
        offsets = torch.tensor([-1, 1], device=device)
    centers = torch.arange(n, device=device).unsqueeze(1)
    neighbors = centers + offsets.unsqueeze(0)
    valid = (neighbors >= 0) & (neighbors < n)
    neighbors = neighbors.clamp(0, max(0, n - 1))

    route, route_reason = _argh_route_stack(route_signal, expected_tokens=n, dense_max_tokens=max(n, 1))
    routing_available = route is not None
    if routing_available:
        mean_route = route.mean(dim=0).to(device=device)
        values = mean_route.gather(1, neighbors)
    else:
        neighbor_features = z_norm[neighbors]
        values = (neighbor_features * z_norm.unsqueeze(1)).sum(dim=-1).clamp_min(0.0)
        values = values * image_attention[neighbors].float().clamp_min(0.0)
        route_reason = route_reason or "routing_missing"
    values = values.masked_fill(~valid, float("-inf"))

    mode = str(sampling_mode or "topk").lower()
    edge_scores = values
    if mode in {"random", "hybrid"}:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        noise = torch.rand(values.shape, generator=generator, dtype=torch.float32).to(device=device, dtype=values.dtype)
        edge_scores = noise if mode == "random" else values + 0.01 * noise
        edge_scores = edge_scores.masked_fill(~valid, float("-inf"))
    k = max(1, min(int(k_edges), int(valid.sum(dim=1).max().item()) if valid.any() else 1, values.shape[1]))
    top_pos = torch.topk(edge_scores, k=k, dim=1).indices
    top_neighbors = neighbors.gather(1, top_pos)
    top_values = values.gather(1, top_pos).masked_fill(~torch.isfinite(values.gather(1, top_pos)), 0.0)
    outgoing = top_values.sum(dim=1)
    incoming = torch.zeros(n, device=device, dtype=top_values.dtype)
    incoming.scatter_add_(0, top_neighbors.reshape(-1), top_values.reshape(-1))
    flow = incoming + outgoing
    routing_entropy = float(_normalized_entropy(flow.float().clamp_min(0.0), esp=esp).item())
    return flow, routing_available, route_reason or "none", routing_entropy


def _argh_lite_metrics(
    selected,
    route_flow,
    local_diversity,
    cluster_ids,
    cluster_count,
    routing_available=False,
    route_fallback_reason="none",
    feature_fallback=False,
    routing_entropy=0.0,
    esp=1e-6,
):
    idx = torch.tensor(selected, device=route_flow.device, dtype=torch.long)
    if torch.is_tensor(cluster_ids) and len(selected) > 0:
        selected_clusters = cluster_ids[idx]
        hist = torch.bincount(selected_clusters, minlength=int(cluster_count)).float()
        coverage_entropy = float(_normalized_entropy(hist, esp=esp).item())
        cluster_coverage = float((hist > 0).sum().item() / max(1, int(cluster_count)))
    else:
        coverage_entropy = 0.0
        cluster_coverage = 0.0
    return {
        "routing_available": bool(routing_available),
        "route_fallback_reason": route_fallback_reason or "none",
        "route_flow_mean": float(route_flow[idx].float().mean().item()) if len(selected) else 0.0,
        "local_diversity_mean": float(local_diversity[idx].float().mean().item()) if len(selected) else 0.0,
        "routing_entropy": float(routing_entropy),
        "coverage_entropy": coverage_entropy,
        "cluster_coverage": cluster_coverage,
        "feature_fallback": bool(feature_fallback),
    }


def _argh_lite_log(keep_tokens, selected, metrics, fallback_reason):
    print(
        "[ARGH-Lite] "
        f"mode=argh_lite keep_tokens={int(keep_tokens)} final_tokens={int(len(selected))} "
        f"routing_available={str(bool(metrics.get('routing_available', False))).lower()} "
        f"route_fallback_reason={metrics.get('route_fallback_reason', fallback_reason or 'none')} "
        f"route_flow_mean={float(metrics.get('route_flow_mean', 0.0)):.6f} "
        f"local_diversity_mean={float(metrics.get('local_diversity_mean', 0.0)):.6f} "
        f"routing_entropy={float(metrics.get('routing_entropy', 0.0)):.6f} "
        f"coverage_entropy={float(metrics.get('coverage_entropy', 0.0)):.6f} "
        f"cluster_coverage={float(metrics.get('cluster_coverage', 0.0)):.6f} "
        f"feature_fallback_to_post_projector={str(bool(metrics.get('feature_fallback', False))).lower()} "
        f"fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _stg_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    stg_multi_attentions=None,
    stg_variant="stg_balanced",
    stg_attention_layers="-9:-5:-2",
    stg_knn=8,
    stg_num_clusters=24,
    stg_alpha_importance=0.35,
    stg_beta_stability=0.25,
    stg_gamma_backbone=0.25,
    stg_eta_coverage=0.10,
    stg_delta_harmful_redundancy=0.25,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    variant = str(stg_variant or "stg_balanced").lower()
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        metrics = {
            "stability_mean": 1.0,
            "backbone_mean": 1.0,
            "harmful_redundancy_rate": 0.0,
            "functional_redundancy_rate": 0.0,
            "coverage_entropy": 1.0,
            "cluster_coverage": 1.0,
            "feature_fallback": False,
            "multilayer_available": False,
        }
        _stg_log(variant, target, selected, metrics, fallback_reason="target_ge_total", attention_layers=stg_attention_layers)
        return torch.tensor(selected, device=device, dtype=torch.long)

    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source="preproj_or_postproj",
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        multi_attn, multilayer_available = _stg_attention_stack(image_attention, stg_multi_attentions)
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True)
        stability, routing = _stg_stability_scores(multi_attn, esp=esp)
        backbone = _stg_backbone_score(z_norm, stability, routing, knn=stg_knn, esp=esp)
        cluster_ids, cluster_count, _novelty = _dpg_clusters(z_norm, num_clusters=stg_num_clusters, esp=esp)

        alpha, beta, gamma, eta, delta = _stg_variant_weights(
            variant,
            stg_alpha_importance,
            stg_beta_stability,
            stg_gamma_backbone,
            stg_eta_coverage,
            stg_delta_harmful_redundancy,
        )
        base_score = alpha * importance + beta * stability + gamma * backbone
        seed_score = importance * (0.5 + stability) * (0.5 + backbone)
        seed = int(torch.argmax(seed_score).item())
        selected = _stg_greedy_select(
            seed=seed,
            target=target,
            z_norm=z_norm,
            importance=importance,
            stability=stability,
            backbone=backbone,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            eta=eta,
            delta=delta,
            base_score=base_score,
            esp=esp,
        )
        selected = sorted(set(int(idx) for idx in selected))
        if len(selected) != target:
            selected = _repair_selection(selected, image_attention, base_score, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _stg_metrics(
            z_norm=z_norm,
            selected=selected,
            stability=stability,
            backbone=backbone,
            cluster_ids=cluster_ids,
            cluster_count=cluster_count,
            feature_fallback=feature_fallback,
            multilayer_available=multilayer_available,
            esp=esp,
        )
        _stg_log(variant, target, selected, metrics, fallback_reason="none", attention_layers=stg_attention_layers)
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        _stg_log(
            variant,
            target,
            selected,
            metrics={},
            fallback_reason=exc.__class__.__name__,
            attention_layers=stg_attention_layers,
        )
        return torch.tensor(sorted(selected), device=device, dtype=torch.long)


def _stg_attention_stack(image_attention, stg_multi_attentions=None):
    if torch.is_tensor(stg_multi_attentions):
        if stg_multi_attentions.ndim == 2 and stg_multi_attentions.shape[-1] == image_attention.shape[0]:
            return stg_multi_attentions.to(image_attention.device).float(), stg_multi_attentions.shape[0] > 1
    return image_attention.float().unsqueeze(0), False


def _stg_stability_scores(multi_attn, esp=1e-6):
    multi_attn = multi_attn.float()
    if multi_attn.shape[0] <= 1:
        stability = torch.full((multi_attn.shape[1],), 0.5, device=multi_attn.device)
        routing = _dpg_score_term(_minmax(multi_attn[0], esp=esp), enabled=True, esp=esp)
        return stability, routing
    mean = multi_attn.mean(dim=0)
    std = multi_attn.std(dim=0, unbiased=False)
    stability = _dpg_score_term(1.0 - _minmax(std, esp=esp), enabled=True, esp=esp)
    routing_raw = mean / (std + mean.abs().mean().clamp_min(esp))
    routing = _dpg_score_term(_minmax(routing_raw, esp=esp), enabled=True, esp=esp)
    return stability.float(), routing.float()


def _stg_backbone_score(z_norm, stability, routing, knn=8, esp=1e-6):
    n = z_norm.shape[0]
    if n <= 1:
        return torch.ones(n, device=z_norm.device)
    sim = torch.mm(z_norm.float(), z_norm.float().transpose(0, 1)).clamp_min(0.0)
    sim.fill_diagonal_(0.0)
    k = max(1, min(int(knn), n - 1))
    top_values, top_indices = torch.topk(sim, k=k, dim=1)
    neighbor_stability = stability[top_indices]
    edge_consistency = 1.0 - torch.abs(stability.unsqueeze(1) - neighbor_stability).clamp(0.0, 1.0)
    degree = (top_values * edge_consistency).sum(dim=1)
    degree = _dpg_score_term(_minmax(degree, esp=esp), enabled=True, esp=esp)
    bridge = 1.0 - torch.abs(degree - degree.median()).clamp(0.0, 1.0)
    backbone = 0.45 * degree + 0.35 * routing.float() + 0.20 * bridge.float()
    return _dpg_score_term(_minmax(backbone, esp=esp), enabled=True, esp=esp)


def _stg_variant_weights(variant, alpha, beta, gamma, eta, delta):
    variant = str(variant or "").lower()
    alpha, beta, gamma, eta, delta = map(float, (alpha, beta, gamma, eta, delta))
    if "no_stability" in variant:
        beta = 0.0
    if "no_backbone" in variant:
        gamma = 0.0
    if "no_harmful_redundancy" in variant:
        delta = 0.0
    if "strong_stability" in variant:
        beta *= 1.8
        alpha *= 0.85
    if "strong_backbone" in variant:
        gamma *= 1.8
        alpha *= 0.85
    if "dpg_like" in variant:
        beta = 0.0
        gamma = 0.0
        eta = max(eta, 0.20)
        delta = max(delta, 0.35)
    total = max(alpha + beta + gamma, 1e-6)
    scale = min(1.0, total)
    return alpha / total * scale, beta / total * scale, gamma / total * scale, eta, delta


def _stg_harmful_redundancy(max_sim, stability, backbone):
    return max_sim.float().clamp(0.0, 1.0) * (1.0 - stability.float()).clamp(0.0, 1.0) * (1.0 - backbone.float()).clamp(0.0, 1.0)


def _stg_greedy_select(
    seed,
    target,
    z_norm,
    importance,
    stability,
    backbone,
    cluster_ids,
    cluster_count,
    alpha,
    beta,
    gamma,
    eta,
    delta,
    base_score,
    esp=1e-6,
):
    selected = [int(seed)]
    all_indices = list(range(z_norm.shape[0]))
    while len(selected) < target:
        remaining = [idx for idx in all_indices if idx not in selected]
        if not remaining:
            break
        rem_tensor = torch.tensor(remaining, device=z_norm.device, dtype=torch.long)
        sel_tensor = torch.tensor(selected, device=z_norm.device, dtype=torch.long)
        max_sim = torch.mm(z_norm[rem_tensor].float(), z_norm[sel_tensor].float().transpose(0, 1)).max(dim=1).values
        harmful = _stg_harmful_redundancy(max_sim, stability[rem_tensor], backbone[rem_tensor])
        cluster_bonus = _stg_cluster_bonus(cluster_ids, cluster_count, rem_tensor, sel_tensor)
        gain = (
            float(alpha) * importance[rem_tensor]
            + float(beta) * stability[rem_tensor]
            + float(gamma) * backbone[rem_tensor]
            + float(eta) * cluster_bonus
            - float(delta) * harmful
        )
        if not torch.isfinite(gain).all():
            gain = base_score[rem_tensor]
        choice_pos = int(torch.argmax(gain).item())
        selected.append(int(remaining[choice_pos]))
    return selected


def _stg_cluster_bonus(cluster_ids, cluster_count, rem_tensor, sel_tensor):
    if not torch.is_tensor(cluster_ids) or cluster_ids.numel() == 0:
        return torch.ones(rem_tensor.shape[0], device=rem_tensor.device)
    selected_clusters = cluster_ids[sel_tensor]
    counts = torch.bincount(selected_clusters, minlength=int(cluster_count)).float().to(rem_tensor.device)
    bonus = 1.0 / (1.0 + counts[cluster_ids[rem_tensor]].clamp_min(0.0))
    return 0.50 + 0.50 * bonus


def _stg_metrics(
    z_norm,
    selected,
    stability,
    backbone,
    cluster_ids,
    cluster_count,
    feature_fallback=False,
    multilayer_available=False,
    esp=1e-6,
):
    if not selected:
        return {
            "stability_mean": 0.0,
            "backbone_mean": 0.0,
            "harmful_redundancy_rate": 0.0,
            "functional_redundancy_rate": 0.0,
            "coverage_entropy": 0.0,
            "cluster_coverage": 0.0,
            "feature_fallback": bool(feature_fallback),
            "multilayer_available": bool(multilayer_available),
        }
    idx = torch.tensor(selected, device=z_norm.device, dtype=torch.long)
    chosen = z_norm[idx].float()
    stability_sel = stability[idx].float()
    backbone_sel = backbone[idx].float()
    if len(selected) > 1:
        sim = torch.mm(chosen, chosen.transpose(0, 1))
        mask = torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)
        pair_sim = ((sim[mask] + 1.0) * 0.5).clamp(0.0, 1.0)
        stability_pair = torch.minimum(stability_sel.unsqueeze(0), stability_sel.unsqueeze(1))[mask]
        backbone_pair = torch.minimum(backbone_sel.unsqueeze(0), backbone_sel.unsqueeze(1))[mask]
        harmful = _stg_harmful_redundancy(pair_sim, stability_pair, backbone_pair)
        functional = pair_sim * stability_pair * backbone_pair
        harmful_rate = float(harmful.mean().item())
        functional_rate = float(functional.mean().item())
        token_diversity = float((1.0 - pair_sim).mean().item())
    else:
        harmful_rate = 0.0
        functional_rate = 0.0
        token_diversity = 0.0
    if torch.is_tensor(cluster_ids):
        selected_clusters = cluster_ids[idx]
        hist = torch.bincount(selected_clusters, minlength=int(cluster_count)).float()
        coverage_entropy = float(_normalized_entropy(hist, esp=esp).item())
        cluster_coverage = float((hist > 0).sum().item() / max(1, int(cluster_count)))
    else:
        coverage_entropy = 0.0
        cluster_coverage = 0.0
    return {
        "stability_mean": float(stability_sel.mean().item()),
        "backbone_mean": float(backbone_sel.mean().item()),
        "harmful_redundancy_rate": harmful_rate,
        "functional_redundancy_rate": functional_rate,
        "coverage_entropy": coverage_entropy,
        "cluster_coverage": cluster_coverage,
        "token_diversity": token_diversity,
        "feature_fallback": bool(feature_fallback),
        "multilayer_available": bool(multilayer_available),
    }


def _stg_log(variant, keep_tokens, selected, metrics, fallback_reason, attention_layers):
    print(
        "[STG] "
        f"mode=stg_holov variant={variant or 'stg_balanced'} keep_tokens={int(keep_tokens)} "
        f"final_tokens={int(len(selected))} "
        f"stability_mean={float(metrics.get('stability_mean', 0.0)):.6f} "
        f"backbone_mean={float(metrics.get('backbone_mean', 0.0)):.6f} "
        f"harmful_redundancy_rate={float(metrics.get('harmful_redundancy_rate', 0.0)):.6f} "
        f"functional_redundancy_rate={float(metrics.get('functional_redundancy_rate', 0.0)):.6f} "
        f"coverage_entropy={float(metrics.get('coverage_entropy', 0.0)):.6f} "
        f"cluster_coverage={float(metrics.get('cluster_coverage', 0.0)):.6f} "
        f"token_diversity={float(metrics.get('token_diversity', 0.0)):.6f} "
        f"multilayer_available={str(bool(metrics.get('multilayer_available', False))).lower()} "
        f"feature_fallback_to_post_projector={str(bool(metrics.get('feature_fallback', False))).lower()} "
        f"attention_layers={attention_layers} fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


_D2PRUNER_BIAS_CACHE = {}


def _d2pruner_variant_from_mode(mode, configured_variant="d2"):
    mode = str(mode or "").lower()
    if "di_sd" in mode or mode.endswith("_d2") or "graph" in mode:
        return "d2"
    if mode.endswith("_di") or "_di_" in mode:
        return "di"
    return str(configured_variant or "d2").lower()


def _d2pruner_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    d2_variant="d2",
    d2_bias_path=None,
    d2_similarity_threshold=0.8,
    d2_pivot_ratio=0.7,
    d2_spatial_weight=0.5,
    d2_l1_weight=0.0,
    d2_div_weight=0.0,
    d2_bias_eps=1e-7,
    d2_grid_size=0,
):
    start = time.time()
    device = image_token.device
    n = int(image_token.shape[0])
    target = int(max(1, min(int(new_image_token_num), n)))
    variant = str(d2_variant or "d2").lower()
    fallback_reason = "none"
    bias_available = False
    if n <= target:
        selected = torch.arange(n, device=device, dtype=torch.long)
        _d2pruner_log(
            variant=variant,
            keep_tokens=target,
            selected=selected,
            bias_available=True,
            fallback_reason="target_ge_total",
            selector_ms=(time.time() - start) * 1000.0,
            metrics={},
        )
        return selected
    try:
        bias, bias_available, bias_reason = _d2pruner_load_bias_prior(
            d2_bias_path,
            n,
            device=device,
            dtype=image_attention.dtype,
            esp=max(float(d2_bias_eps), float(esp)),
        )
        if not bias_available:
            fallback_reason = bias_reason
        score = image_attention.float() / bias.float().clamp_min(float(d2_bias_eps))
        score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        if variant in {"di", "relative", "debias", "d2_di"}:
            _, order = torch.topk(score, k=target)
            selected = torch.sort(order.long())[0]
        else:
            selected = _d2pruner_select_diverse_tokens_with_pivots(
                image_token.float(),
                target,
                score,
                similarity_threshold=float(d2_similarity_threshold),
                pivot_ratio=float(d2_pivot_ratio),
                spatial_weight=float(d2_spatial_weight),
                l1_weight=float(d2_l1_weight),
                div_weight=float(d2_div_weight),
                grid_size=int(d2_grid_size),
                esp=esp,
            )
        if int(selected.numel()) != target:
            selected = torch.tensor(
                _repair_selection(selected.detach().cpu().tolist(), image_attention, score, target),
                device=device,
                dtype=torch.long,
            )
        selected = torch.sort(selected.long().to(device))[0][:target]
        _d2pruner_log(
            variant=variant,
            keep_tokens=target,
            selected=selected,
            bias_available=bias_available,
            fallback_reason=fallback_reason,
            selector_ms=(time.time() - start) * 1000.0,
            metrics=_d2pruner_metrics(score, selected, image_token.float(), esp=esp),
        )
        return selected
    except Exception as exc:
        selected = torch.tensor(
            _repair_selection([], image_attention, image_attention.float(), target),
            device=device,
            dtype=torch.long,
        )
        selected = torch.sort(selected.long())[0][:target]
        _d2pruner_log(
            variant=variant,
            keep_tokens=target,
            selected=selected,
            bias_available=bias_available,
            fallback_reason=exc.__class__.__name__,
            selector_ms=(time.time() - start) * 1000.0,
            metrics={},
        )
        return selected


def _d2pruner_find_bias_file(path):
    if not path:
        return None
    path = os.path.expanduser(str(path))
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        return None
    candidates = [
        os.path.join(path, "B_generic.pt"),
        os.path.join(path, "bias.pt"),
        os.path.join(path, "avg_attn.pt"),
        os.path.join(path, "tensors", "B_generic.pt"),
        os.path.join(path, "tensors", "bias.pt"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    layer_files = []
    for name in os.listdir(path):
        if name.startswith("layer_") and name.endswith(".pt"):
            layer_files.append(os.path.join(path, name))
    if layer_files:
        return sorted(layer_files)[0]
    pt_files = [os.path.join(path, name) for name in os.listdir(path) if name.endswith(".pt")]
    return sorted(pt_files)[0] if pt_files else None


def _d2pruner_load_bias_prior(path, n, device, dtype, esp=1e-7):
    bias_file = _d2pruner_find_bias_file(path)
    if not bias_file:
        return torch.ones(n, device=device, dtype=dtype), False, "missing_bias_path"
    cache_key = (os.path.abspath(bias_file), int(n), str(device), str(dtype))
    if cache_key in _D2PRUNER_BIAS_CACHE:
        return _D2PRUNER_BIAS_CACHE[cache_key].clone(), True, "none"
    try:
        payload = torch.load(bias_file, map_location=device)
        tensor = _d2pruner_tensor_from_payload(payload)
        if tensor is None:
            return torch.ones(n, device=device, dtype=dtype), False, "invalid_bias_payload"
        bias = _d2pruner_extract_bias_vector(tensor.to(device=device).float(), n)
        if bias is None or int(bias.numel()) != int(n):
            return torch.ones(n, device=device, dtype=dtype), False, "invalid_bias_shape"
        bias = torch.nan_to_num(bias.float(), nan=0.0, posinf=0.0, neginf=0.0)
        bias = bias.clamp_min(float(esp)).to(dtype=dtype)
        _D2PRUNER_BIAS_CACHE[cache_key] = bias.detach().clone()
        return bias, True, "none"
    except Exception as exc:
        return torch.ones(n, device=device, dtype=dtype), False, exc.__class__.__name__


def _d2pruner_tensor_from_payload(payload):
    if torch.is_tensor(payload):
        return payload
    if isinstance(payload, dict):
        for key in ("bias", "B_generic", "generic", "attention", "avg_attn", "tensor", "data"):
            value = payload.get(key)
            if torch.is_tensor(value):
                return value
        for value in payload.values():
            if torch.is_tensor(value):
                return value
    return None


def _d2pruner_extract_bias_vector(tensor, n):
    tensor = tensor.detach()
    if int(tensor.numel()) == int(n):
        return tensor.reshape(-1).float()
    if tensor.ndim == 0:
        return None
    if tensor.shape[-1] >= n:
        view = tensor.reshape(-1, tensor.shape[-1]).float().mean(dim=0)
        return view[-n:]
    if tensor.shape[0] == n:
        return tensor.reshape(n, -1).float().mean(dim=1)
    return None


def _d2pruner_select_diverse_tokens_with_pivots(
    tokens,
    target,
    attention_scores,
    similarity_threshold=0.8,
    pivot_ratio=0.7,
    spatial_weight=0.5,
    l1_weight=0.0,
    div_weight=0.0,
    grid_size=0,
    esp=1e-6,
):
    n = int(tokens.shape[0])
    target = int(max(1, min(int(target), n)))
    norm_tokens = torch.nn.functional.normalize(tokens.float(), p=2, dim=1)
    sim_matrix = torch.mm(norm_tokens, norm_tokens.t())
    spatial_adj = _d2pruner_spatial_adjacency(n, tokens.device, grid_size=grid_size)
    spatial_weight = float(max(0.0, min(1.0, spatial_weight)))
    sim_matrix = (1.0 - spatial_weight) * sim_matrix + spatial_weight * spatial_adj
    adj_matrix = sim_matrix > float(similarity_threshold)
    adj_matrix.fill_diagonal_(False)

    l1_weight = float(max(0.0, min(1.0, l1_weight)))
    div_weight = float(max(0.0, min(1.0 - l1_weight, div_weight)))
    l1_norms = torch.norm(tokens.float(), p=1, dim=1)
    similarity_sums = sim_matrix.sum(dim=1)
    composite_scores = (
        l1_weight * _d2pruner_minmax(l1_norms)
        + (1.0 - l1_weight - div_weight) * _d2pruner_minmax(attention_scores.float())
        + div_weight * (1.0 - _d2pruner_minmax(similarity_sums.float()))
    )

    num_pivots = max(1, min(target, int(target * float(pivot_ratio))))
    _, pivot_tensor = torch.topk(composite_scores, k=num_pivots)
    selected = []
    selected_mask = torch.zeros(n, device=tokens.device, dtype=torch.bool)
    for idx in pivot_tensor.detach().cpu().tolist():
        idx = int(idx)
        if not selected_mask[idx]:
            selected.append(idx)
            selected_mask[idx] = True

    candidate_scores = composite_scores.clone()
    min_val = torch.finfo(candidate_scores.dtype).min
    candidate_scores[pivot_tensor] = min_val
    if len(selected) > 0:
        pivot_neighbors_mask = torch.any(adj_matrix[pivot_tensor], dim=0)
        candidate_scores[pivot_neighbors_mask] = min_val

    while len(selected) < target:
        node = int(torch.argmax(candidate_scores).item())
        if candidate_scores[node] <= min_val + 1:
            break
        selected.append(node)
        selected_mask[node] = True
        candidate_scores[node] = min_val
        candidate_scores[adj_matrix[node]] = min_val

    if len(selected) < target:
        for idx in torch.argsort(composite_scores.float(), descending=True).detach().cpu().tolist():
            idx = int(idx)
            if not selected_mask[idx]:
                selected.append(idx)
                selected_mask[idx] = True
            if len(selected) >= target:
                break

    return torch.sort(torch.tensor(selected[:target], device=tokens.device, dtype=torch.long))[0]


def _d2pruner_minmax(values):
    return (values - values.min()) / (values.max() - values.min() + 1e-7)


def _d2pruner_spatial_adjacency(n, device, grid_size=0):
    grid = int(grid_size) if int(grid_size or 0) > 0 else int(round(math.sqrt(int(n))))
    if grid <= 0 or grid * grid != int(n):
        return torch.zeros((n, n), device=device)
    adj = torch.zeros((n, n), device=device)
    for idx in range(n):
        row, col = divmod(idx, grid)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr = row + dr
                cc = col + dc
                if 0 <= rr < grid and 0 <= cc < grid:
                    adj[idx, rr * grid + cc] = 1.0
    return adj


def _d2pruner_metrics(score, selected, image_token, esp=1e-6):
    if selected is None or int(selected.numel()) == 0:
        return {
            "selected_score_mass": 0.0,
            "mean_selected_score": 0.0,
            "redundancy_rate": 0.0,
        }
    idx = selected.long().to(score.device)
    score = score.float()
    total = float(score.clamp_min(0).sum().item())
    selected_mass = float(score[idx].clamp_min(0).sum().item() / (total + esp))
    mean_selected_score = float(score[idx].float().mean().item())
    if int(idx.numel()) > 1:
        z = image_token.float()
        z = z / (z.norm(dim=1, keepdim=True) + esp)
        sim = torch.mm(z[idx], z[idx].t())
        mask = torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)
        pair = sim[mask]
        redundancy_rate = float(((pair + 1.0) * 0.5).mean().item()) if int(pair.numel()) else 0.0
    else:
        redundancy_rate = 0.0
    return {
        "selected_score_mass": selected_mass,
        "mean_selected_score": mean_selected_score,
        "redundancy_rate": redundancy_rate,
    }


def _d2pruner_log(variant, keep_tokens, selected, bias_available, fallback_reason, selector_ms, metrics):
    print(
        "[D2Pruner] "
        f"mode=d2pruner variant={variant or 'd2'} keep_tokens={int(keep_tokens)} "
        f"final_tokens={int(len(selected))} "
        f"bias_available={str(bool(bias_available)).lower()} "
        f"selected_score_mass={float(metrics.get('selected_score_mass', 0.0)):.6f} "
        f"mean_selected_score={float(metrics.get('mean_selected_score', 0.0)):.6f} "
        f"redundancy_rate={float(metrics.get('redundancy_rate', 0.0)):.6f} "
        f"selector_ms={float(selector_ms):.3f} "
        f"fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _dpg_select_indices(
    image_token,
    image_attention,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    dpg_variant="product",
    dpg_feature_source="preproj_or_postproj",
    dpg_num_clusters=24,
    dpg_candidate_pool=0,
    dpg_use_global=True,
    dpg_use_uniqueness=True,
    dpg_use_redundancy=True,
    dpg_beam_size=1,
):
    device = image_token.device
    target = int(max(1, min(int(new_image_token_num), image_token.shape[0])))
    if image_token.shape[0] <= target:
        selected = list(range(image_token.shape[0]))
        _dpg_log(
            variant=dpg_variant,
            keep_tokens=target,
            selected=selected,
            metrics=_dpg_metrics(image_token.float(), selected, None, torch.ones(image_token.shape[0], device=device)),
            fallback_reason="target_ge_total",
        )
        return torch.tensor(selected, device=device, dtype=torch.long)

    variant = str(dpg_variant or "product").lower()
    try:
        z, feature_fallback = _dpg_feature_tokens(
            image_token=image_token,
            pre_projector_tokens=pre_projector_tokens,
            feature_source=dpg_feature_source,
            esp=esp,
        )
        z_norm = z.float() / (z.float().norm(dim=1, keepdim=True) + esp)
        cluster_ids, cluster_count, novelty_raw = _dpg_clusters(
            z_norm,
            num_clusters=dpg_num_clusters,
            esp=esp,
        )
        importance = _dpg_score_term(_minmax(image_attention.float(), esp=esp), enabled=True)
        global_score = _dpg_global_score(z_norm, enabled=_dpg_as_bool(dpg_use_global), esp=esp)
        uniqueness = _dpg_uniqueness_score(
            novelty_raw,
            cluster_ids,
            cluster_count,
            enabled=_dpg_as_bool(dpg_use_uniqueness),
            esp=esp,
        )

        base = importance * global_score * uniqueness
        candidate_pool = int(max(0, int(dpg_candidate_pool)))
        if candidate_pool > 0:
            _, pool_order = torch.topk(base, k=min(candidate_pool, image_token.shape[0]))
            candidates = sorted(int(idx.item()) for idx in pool_order)
        else:
            candidates = list(range(image_token.shape[0]))
        if len(candidates) < target:
            candidates = list(range(image_token.shape[0]))

        seed_count = max(1, min(int(dpg_beam_size), len(candidates)))
        candidate_tensor = torch.tensor(candidates, device=device, dtype=torch.long)
        _, seed_order = torch.topk(base[candidate_tensor], k=seed_count)
        seed_indices = [candidates[int(pos.item())] for pos in seed_order]

        best_selected = None
        best_objective = None
        for seed in seed_indices:
            selected, objective = _dpg_greedy_select(
                seed=seed,
                candidates=candidates,
                target=target,
                z_norm=z_norm,
                base=base,
                importance=importance,
                global_score=global_score,
                uniqueness=uniqueness,
                cluster_ids=cluster_ids,
                use_redundancy=_dpg_as_bool(dpg_use_redundancy),
                variant=variant,
                esp=esp,
            )
            if best_objective is None or objective > best_objective:
                best_selected = selected
                best_objective = objective

        selected = sorted(set(best_selected or []))
        if len(selected) != target:
            selected = _repair_selection(selected, image_attention, base, target)
        selected = sorted(int(idx) for idx in selected[:target])
        metrics = _dpg_metrics(
            z_norm,
            selected,
            cluster_ids,
            global_score,
            feature_fallback=feature_fallback,
        )
        _dpg_log(
            variant=variant,
            keep_tokens=target,
            selected=selected,
            metrics=metrics,
            fallback_reason="none",
        )
        return torch.tensor(selected, device=device, dtype=torch.long)
    except Exception as exc:
        selected = _repair_selection([], image_attention, image_attention.float(), target)
        _dpg_log(
            variant=variant,
            keep_tokens=target,
            selected=selected,
            metrics={},
            fallback_reason=exc.__class__.__name__,
        )
        return torch.tensor(sorted(selected), device=device, dtype=torch.long)


def _dpg_feature_tokens(image_token, pre_projector_tokens=None, feature_source="preproj_or_postproj", esp=1e-6):
    source = str(feature_source or "preproj_or_postproj").lower()
    if (
        "post" not in source
        and torch.is_tensor(pre_projector_tokens)
        and pre_projector_tokens.ndim == 2
        and pre_projector_tokens.shape[0] == image_token.shape[0]
    ):
        return pre_projector_tokens.to(image_token.device).float(), False
    return image_token.float(), True


def _dpg_clusters(z_norm, num_clusters=24, esp=1e-6):
    n = z_norm.shape[0]
    k = int(max(1, min(int(num_clusters), n)))
    if k == 1:
        ids = torch.zeros(n, device=z_norm.device, dtype=torch.long)
        return ids, 1, torch.zeros(n, device=z_norm.device)

    center = z_norm.mean(dim=0, keepdim=True)
    distances = torch.cdist(z_norm.float(), center.float(), p=2).squeeze(1)
    seeds = [int(torch.argmax(distances).item())]
    while len(seeds) < k:
        seed_tensor = torch.tensor(seeds, device=z_norm.device, dtype=torch.long)
        dist_to_seeds = torch.cdist(z_norm.float(), z_norm[seed_tensor].float(), p=2)
        min_dist = dist_to_seeds.min(dim=1).values
        min_dist[seed_tensor] = -1.0
        seeds.append(int(torch.argmax(min_dist).item()))

    seed_tensor = torch.tensor(seeds, device=z_norm.device, dtype=torch.long)
    dist = torch.cdist(z_norm.float(), z_norm[seed_tensor].float(), p=2)
    cluster_ids = torch.argmin(dist, dim=1).long()
    novelty = dist.gather(1, cluster_ids.view(-1, 1)).squeeze(1)
    return cluster_ids, k, novelty


def _dpg_score_term(values, enabled=True, esp=1e-6):
    if not enabled:
        return torch.ones_like(values.float())
    values = values.float()
    if len(values) == 0:
        return values
    return 0.05 + 0.95 * _minmax(values, esp=esp)


def _dpg_global_score(z_norm, enabled=True, esp=1e-6):
    if not enabled:
        return torch.ones(z_norm.shape[0], device=z_norm.device)
    summary = z_norm.float().mean(dim=0, keepdim=True)
    summary = summary / (summary.norm(dim=1, keepdim=True) + esp)
    score = torch.mm(z_norm.float(), summary.transpose(0, 1)).squeeze(1)
    score = ((score + 1.0) * 0.5).clamp(0.0, 1.0)
    return _dpg_score_term(score, enabled=True, esp=esp)


def _dpg_uniqueness_score(novelty, cluster_ids, cluster_count, enabled=True, esp=1e-6):
    if not enabled:
        return torch.ones_like(novelty.float())
    counts = torch.bincount(cluster_ids, minlength=int(cluster_count)).float().to(novelty.device)
    rarity = 1.0 / counts[cluster_ids].clamp_min(1.0)
    score = 0.45 * _minmax(novelty.float(), esp=esp) + 0.55 * _minmax(rarity, esp=esp)
    return _dpg_score_term(score, enabled=True, esp=esp)


def _dpg_greedy_select(
    seed,
    candidates,
    target,
    z_norm,
    base,
    importance,
    global_score,
    uniqueness,
    cluster_ids,
    use_redundancy=True,
    variant="product",
    esp=1e-6,
):
    selected = [int(seed)]
    candidate_set = set(int(idx) for idx in candidates)
    objective = float(base[int(seed)].item())
    while len(selected) < target:
        remaining = [idx for idx in candidates if idx not in selected]
        if not remaining:
            break
        rem_tensor = torch.tensor(remaining, device=z_norm.device, dtype=torch.long)
        if use_redundancy and selected:
            sel_tensor = torch.tensor(selected, device=z_norm.device, dtype=torch.long)
            max_sim = torch.mm(z_norm[rem_tensor].float(), z_norm[sel_tensor].float().transpose(0, 1)).max(dim=1).values
            red_factor = 1.0 - max_sim.clamp_min(0.0).clamp_max(1.0)
            red_factor = red_factor.clamp_min(0.01)
        else:
            red_factor = torch.ones(len(remaining), device=z_norm.device)

        cluster_factor = torch.ones(len(remaining), device=z_norm.device)
        if len(selected) > 0:
            selected_clusters = cluster_ids[torch.tensor(selected, device=z_norm.device, dtype=torch.long)]
            selected_counts = torch.bincount(selected_clusters, minlength=int(cluster_ids.max().item()) + 1).float()
            selected_counts = selected_counts.to(z_norm.device)
            cluster_factor = 1.0 / (1.0 + selected_counts[cluster_ids[rem_tensor]])
            cluster_factor = 0.50 + 0.50 * cluster_factor

        gain = importance[rem_tensor] * global_score[rem_tensor] * uniqueness[rem_tensor] * red_factor * cluster_factor
        if "log" in str(variant):
            gain = (
                torch.log(importance[rem_tensor].clamp_min(esp))
                + torch.log(global_score[rem_tensor].clamp_min(esp))
                + torch.log(uniqueness[rem_tensor].clamp_min(esp))
                + torch.log(red_factor.clamp_min(esp))
                + torch.log(cluster_factor.clamp_min(esp))
            )
        if not torch.isfinite(gain).all() or float(gain.max().item()) <= esp:
            gain = base[rem_tensor]
        choice_pos = int(torch.argmax(gain).item())
        choice = int(remaining[choice_pos])
        if choice not in candidate_set:
            break
        selected.append(choice)
        objective += float(gain[choice_pos].item())
    return selected, objective


def _dpg_metrics(z_norm, selected, cluster_ids, global_score, feature_fallback=False):
    if not selected:
        return {
            "redundancy_rate": 0.0,
            "coverage_entropy": 0.0,
            "token_diversity": 0.0,
            "cluster_coverage": 0.0,
            "global_alignment_mean": 0.0,
            "feature_fallback": bool(feature_fallback),
        }
    idx = torch.tensor(selected, device=z_norm.device, dtype=torch.long)
    chosen = z_norm[idx].float()
    if len(selected) > 1:
        sim = torch.mm(chosen, chosen.transpose(0, 1))
        mask = torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)
        pair = sim[mask]
        redundancy_rate = float(((pair + 1.0) * 0.5).mean().item())
        token_diversity = float((1.0 - pair).mean().item())
    else:
        redundancy_rate = 0.0
        token_diversity = 0.0
    if torch.is_tensor(cluster_ids):
        selected_clusters = cluster_ids[idx]
        cluster_count = int(cluster_ids.max().item()) + 1 if len(cluster_ids) else 1
        hist = torch.bincount(selected_clusters, minlength=cluster_count).float()
        coverage_entropy = float(_normalized_entropy(hist, esp=1e-6).item())
        cluster_coverage = float((hist > 0).sum().item() / max(1, cluster_count))
    else:
        coverage_entropy = 0.0
        cluster_coverage = 0.0
    if torch.is_tensor(global_score) and len(global_score) >= int(idx.max().item()) + 1:
        global_alignment_mean = float(global_score[idx].float().mean().item())
    else:
        global_alignment_mean = 0.0
    return {
        "redundancy_rate": redundancy_rate,
        "coverage_entropy": coverage_entropy,
        "token_diversity": token_diversity,
        "cluster_coverage": cluster_coverage,
        "global_alignment_mean": global_alignment_mean,
        "feature_fallback": bool(feature_fallback),
    }


def _dpg_log(variant, keep_tokens, selected, metrics, fallback_reason):
    print(
        "[DPG] "
        f"mode=dpg_holov variant={variant or 'product'} keep_tokens={int(keep_tokens)} "
        f"final_tokens={int(len(selected))} "
        f"redundancy_rate={float(metrics.get('redundancy_rate', 0.0)):.6f} "
        f"coverage_entropy={float(metrics.get('coverage_entropy', 0.0)):.6f} "
        f"token_diversity={float(metrics.get('token_diversity', 0.0)):.6f} "
        f"cluster_coverage={float(metrics.get('cluster_coverage', 0.0)):.6f} "
        f"global_alignment_mean={float(metrics.get('global_alignment_mean', 0.0)):.6f} "
        f"feature_fallback_to_post_projector={str(bool(metrics.get('feature_fallback', False))).lower()} "
        f"fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _dpg_as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _batch_marc_signal(signal, batch_idx, batch_size):
    if signal is None:
        return None
    if isinstance(signal, (list, tuple)):
        if len(signal) == batch_size:
            return signal[batch_idx]
        if len(signal) == 1:
            return signal[0]
        return None
    if torch.is_tensor(signal):
        if signal.ndim >= 3 and signal.shape[0] == batch_size:
            return signal[batch_idx]
        return signal
    return None


def _marc_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    pre_projector_tokens=None,
    marc_multi_attentions=None,
    marc_multi_features=None,
    marc_variant=None,
    marc_attention_layers="-9,-5,-2",
    marc_rho_anchor=0.15,
    marc_rho_register=0.20,
    marc_rho_buffer=0.20,
    marc_anchor_position_weight=0.45,
    marc_anchor_stability_weight=0.45,
    marc_register_persistence_weight=0.55,
    marc_register_low_drift_weight=0.45,
    marc_buffer_detail_weight=0.35,
    marc_buffer_subres_weight=0.35,
    marc_buffer_holov_weight=0.20,
):
    ranges, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, new_image_token_num, esp=esp)
    if len(ranges) == 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    holov_full = _holov_select_indices(image_token, image_attention, num_patches, new_image_token_num, esp=esp).tolist()
    score = _finite_holov_score(token_scores, image_attention)
    holov_full = _repair_selection(holov_full, image_attention, score, int(new_image_token_num))
    base_counts = _sgr_crop_counts(holov_full, ranges)

    z, feature_fallback = _sgr_feature_tokens(image_token, pre_projector_tokens, esp=esp)
    multi_attn, multilayer_available = _marc_attention_stack(
        image_attention=image_attention,
        marc_multi_attentions=marc_multi_attentions,
        variant=marc_variant,
    )
    multi_feat, feature_layers_available = _marc_feature_stack(z, marc_multi_features)
    if not feature_layers_available:
        multilayer_available = False

    core_score = _sgr_crop_rank(score, ranges)
    position_score = _marc_spatial_anchor_prior(image_token.shape[0], ranges, image_token.device)
    persistence = _sgr_crop_rank(multi_attn.float().mean(dim=0), ranges)
    stability = _sgr_crop_rank(1.0 - _minmax(multi_attn.float().std(dim=0, unbiased=False), esp=esp), ranges)
    drift = _marc_feature_drift(multi_feat, esp=esp)
    low_drift = _sgr_crop_rank(1.0 - _minmax(drift, esp=esp), ranges)

    z_centered = z.float() - z.float().mean(dim=0, keepdim=True)
    _, subres = _sgr_subspace_stats(z_centered, rank=8, esp=esp)
    subres_rank = _sgr_crop_rank(subres, ranges)
    detail = _sgr_crop_rank(_sgr_grid_local_residual(z, ranges, esp=esp), ranges)

    anchor_score = (
        float(marc_anchor_position_weight) * position_score
        + float(marc_anchor_stability_weight) * stability
        + 0.10 * persistence
    )
    register_score = (
        float(marc_register_persistence_weight) * persistence
        + float(marc_register_low_drift_weight) * low_drift
    )
    buffer_score = (
        float(marc_buffer_detail_weight) * detail
        + float(marc_buffer_subres_weight) * subres_rank
        + float(marc_buffer_holov_weight) * core_score
    )

    selected = []
    role_totals = {"anchor": 0, "register": 0, "buffer": 0, "core": 0}
    role_score_sums = {"anchor": 0.0, "register": 0.0, "buffer": 0.0, "core": 0.0}
    variant = str(marc_variant or "marc_balanced").lower()
    for crop_idx, (start, end) in enumerate(ranges):
        quota = int(base_counts[crop_idx]) if crop_idx < len(base_counts) else 0
        if quota <= 0:
            continue
        if quota >= end - start:
            chosen = list(range(start, end))
            selected.extend(chosen)
            role_totals["core"] += len(chosen)
            role_score_sums["core"] += float(core_score[start:end].sum().item())
            continue

        role_counts = _marc_allocate_role_counts(
            quota,
            marc_variant=variant,
            rho_anchor=marc_rho_anchor,
            rho_register=marc_rho_register,
            rho_buffer=marc_rho_buffer,
        )
        crop_selected = []
        crop_seen = set()
        local_candidates = list(range(start, end))
        role_specs = [
            ("anchor", role_counts["anchor"], anchor_score),
            ("register", role_counts["register"], register_score),
            ("buffer", role_counts["buffer"], buffer_score),
            ("core", role_counts["core"], core_score),
        ]
        for role, count, role_score in role_specs:
            chosen = _marc_pick_role(local_candidates, crop_seen, role_score, count, image_token.device)
            crop_selected.extend(chosen)
            crop_seen.update(chosen)
            role_totals[role] += len(chosen)
            if chosen:
                idx = torch.tensor(chosen, device=image_token.device, dtype=torch.long)
                role_score_sums[role] += float(role_score[idx].sum().item())

        if len(crop_selected) < quota:
            fill = _marc_pick_role(local_candidates, crop_seen, core_score, quota - len(crop_selected), image_token.device)
            crop_selected.extend(fill)
            crop_seen.update(fill)
            role_totals["core"] += len(fill)
            if fill:
                idx = torch.tensor(fill, device=image_token.device, dtype=torch.long)
                role_score_sums["core"] += float(core_score[idx].sum().item())
        if len(crop_selected) > quota:
            crop_selected = crop_selected[:quota]
        selected.extend(crop_selected)

    selected = sorted(set(int(idx) for idx in selected))
    if len(selected) != int(new_image_token_num) or _sgr_crop_counts(selected, ranges) != base_counts:
        selected = sorted(holov_full)
        fallback_reason = "quota_or_count_mismatch"
    else:
        fallback_reason = "none"

    quota_match = len(selected) == int(new_image_token_num) and _sgr_crop_counts(selected, ranges) == base_counts
    _marc_log(
        variant=variant,
        keep_tokens=new_image_token_num,
        num_patches=num_patches,
        role_totals=role_totals,
        role_score_sums=role_score_sums,
        quota_match=quota_match,
        multilayer_available=multilayer_available,
        feature_fallback=feature_fallback,
        fallback_reason=fallback_reason,
        attention_layers=marc_attention_layers,
    )
    return torch.tensor(selected, device=image_token.device, dtype=torch.long)


def _marc_allocate_role_counts(
    quota,
    marc_variant=None,
    rho_anchor=0.15,
    rho_register=0.20,
    rho_buffer=0.20,
):
    quota = int(max(0, quota))
    if quota <= 0:
        return {"anchor": 0, "register": 0, "buffer": 0, "core": 0}
    if quota == 1:
        return {"anchor": 0, "register": 0, "buffer": 0, "core": 1}

    variant = str(marc_variant or "").lower()
    if "anchor_heavy" in variant:
        rho_anchor, rho_register, rho_buffer = 0.25, 0.25, 0.10
    elif "buffer_heavy" in variant:
        rho_anchor, rho_register, rho_buffer = 0.10, 0.15, 0.35
    elif "core_heavy" in variant:
        rho_anchor, rho_register, rho_buffer = 0.10, 0.10, 0.10
    elif "no_register" in variant:
        rho_anchor, rho_register, rho_buffer = 0.20, 0.00, 0.20

    anchor = max(1, int(torch.ceil(torch.tensor(float(quota) * float(rho_anchor))).item()))
    register = int(torch.ceil(torch.tensor(float(quota) * float(rho_register))).item())
    buffer = int(torch.ceil(torch.tensor(float(quota) * float(rho_buffer))).item())
    if "no_register" in variant:
        register = 0
    core = max(1, quota - anchor - register - buffer)
    counts = {"anchor": anchor, "register": register, "buffer": buffer, "core": core}

    while sum(counts.values()) > quota:
        for role in ["buffer", "register", "anchor", "core"]:
            minimum = 0 if role in {"buffer", "register"} else 1
            if counts[role] > minimum and sum(counts.values()) > quota:
                counts[role] -= 1
    while sum(counts.values()) < quota:
        counts["core"] += 1
    return counts


def _marc_pick_role(candidates, selected_set, score, count, device):
    available = [idx for idx in candidates if idx not in selected_set]
    if count <= 0 or not available:
        return []
    idx = torch.tensor(available, device=device, dtype=torch.long)
    values = score[idx].float()
    _, order = torch.topk(values, k=min(int(count), len(available)))
    return [available[int(pos.item())] for pos in order]


def _marc_attention_stack(image_attention, marc_multi_attentions=None, variant=None):
    if "single_layer" not in str(variant or "").lower() and torch.is_tensor(marc_multi_attentions):
        if marc_multi_attentions.ndim == 2 and marc_multi_attentions.shape[-1] == image_attention.shape[0]:
            return marc_multi_attentions.to(image_attention.device).float(), marc_multi_attentions.shape[0] > 1
    return image_attention.float().unsqueeze(0), False


def _marc_feature_stack(score_tokens, marc_multi_features=None):
    if torch.is_tensor(marc_multi_features):
        if marc_multi_features.ndim == 3 and marc_multi_features.shape[1] == score_tokens.shape[0]:
            return marc_multi_features.to(score_tokens.device).float(), marc_multi_features.shape[0] > 1
    return score_tokens.float().unsqueeze(0), False


def _marc_feature_drift(multi_features, esp=1e-6):
    if multi_features.shape[0] <= 1:
        return torch.zeros(multi_features.shape[1], device=multi_features.device)
    centered = multi_features.float() - multi_features.float().mean(dim=0, keepdim=True)
    drift = centered.norm(dim=-1).mean(dim=0)
    return drift / (drift.mean() + esp)


def _marc_spatial_anchor_prior(total, ranges, device):
    total = int(total)
    prior = torch.zeros(total, device=device)
    side = int(total ** 0.5)
    if side * side == total:
        rows = torch.arange(total, device=device) // side
        cols = torch.arange(total, device=device) % side
        denom = max(1, side - 1)
        r = rows.float() / denom
        c = cols.float() / denom
        edge = 1.0 - torch.minimum(torch.minimum(r, 1.0 - r), torch.minimum(c, 1.0 - c)) * 2.0
        center = 1.0 - torch.sqrt((r - 0.5) ** 2 + (c - 0.5) ** 2) / 0.7072
        corner = torch.maximum(torch.abs(r - 0.5), torch.abs(c - 0.5)) * 2.0
        prior = torch.maximum(edge, torch.maximum(0.7 * center, 0.8 * corner)).clamp(0.0, 1.0)
    else:
        for start, end in ranges:
            length = max(1, end - start)
            local = torch.arange(length, device=device).float()
            if length == 1:
                prior[start:end] = 1.0
            else:
                pos = local / (length - 1)
                prior[start:end] = torch.maximum(1.0 - torch.abs(pos - 0.5) * 2.0, torch.maximum(pos, 1.0 - pos))
    return prior.float()


def _marc_log(
    variant,
    keep_tokens,
    num_patches,
    role_totals,
    role_score_sums,
    quota_match,
    multilayer_available,
    feature_fallback,
    fallback_reason,
    attention_layers,
):
    means = {}
    for role, total in role_totals.items():
        means[role] = role_score_sums[role] / max(1, int(total))
    print(
        "[MARC] "
        f"mode=marc_holov variant={variant or 'none'} keep_tokens={int(keep_tokens)} "
        f"num_patches={int(num_patches)} role_counts="
        f"anchor:{int(role_totals['anchor'])},register:{int(role_totals['register'])},"
        f"buffer:{int(role_totals['buffer'])},core:{int(role_totals['core'])} "
        f"quota_match={str(bool(quota_match)).lower()} "
        f"multilayer_available={str(bool(multilayer_available)).lower()} "
        f"feature_fallback_to_post_projector={str(bool(feature_fallback)).lower()} "
        f"anchor_mean={means['anchor']:.4f} register_mean={means['register']:.4f} "
        f"buffer_mean={means['buffer']:.4f} core_mean={means['core']:.4f} "
        f"attention_layers={attention_layers} fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )


def _rb_select_indices(
    image_token,
    image_attention,
    num_patches,
    new_image_token_num,
    esp=1e-6,
    rb_mode="rb",
    rb_variant=None,
    rb_base_tokens=128,
    rb_delta_tokens=16,
    rb_trigger_tau=0.60,
    rb_subspace_rank=8,
    rb_use_preproj=True,
    rb_query_weight=0.20,
    rb_detail_weight=0.20,
    rb_residual_weight=0.35,
    rb_leaf_weight=0.10,
    text_features=None,
    pre_projector_tokens=None,
):
    base_tokens = int(max(1, min(int(rb_base_tokens), image_token.shape[0])))
    delta_tokens = int(max(0, min(int(rb_delta_tokens), image_token.shape[0] - base_tokens)))
    target_tokens = int(max(base_tokens, min(image_token.shape[0], base_tokens + delta_tokens, int(new_image_token_num))))
    mode = str(rb_mode or "rb").lower()
    variant = str(rb_variant or "").lower()
    if "tau70" in variant:
        rb_trigger_tau = 0.70
    elif "tau60" in variant:
        rb_trigger_tau = 0.60
    if "preproj32" in variant and rb_delta_tokens == 16:
        delta_tokens = min(32, image_token.shape[0] - base_tokens)
        target_tokens = min(image_token.shape[0], base_tokens + delta_tokens, int(new_image_token_num))
    if "preproj16" in variant:
        delta_tokens = min(16, image_token.shape[0] - base_tokens)
        target_tokens = min(image_token.shape[0], base_tokens + delta_tokens, int(new_image_token_num))

    _, _, _, base_scores = _holov_patch_state(image_token, image_attention, num_patches, base_tokens, esp=esp)
    base_selected = _holov_select_indices(image_token, image_attention, num_patches, base_tokens, esp=esp)
    base_selected = torch.tensor(
        _repair_selection(base_selected.tolist(), image_attention, _finite_holov_score(base_scores, image_attention), base_tokens),
        device=image_token.device,
        dtype=torch.long,
    )
    risk_score, token_risk, risk_reason, score_tokens, preproj_available = _rb_sample_risk(
        image_token=image_token,
        image_attention=image_attention,
        num_patches=num_patches,
        text_features=text_features if float(rb_query_weight) > 0 else None,
        pre_projector_tokens=pre_projector_tokens,
        use_preproj=rb_use_preproj,
        esp=esp,
    )
    triggered = bool(risk_score > float(rb_trigger_tau)) and delta_tokens > 0

    if mode == "cond_budget":
        if triggered:
            selected = _holov_select_indices(image_token, image_attention, num_patches, target_tokens, esp=esp)
            _, _, _, upper_scores = _holov_patch_state(image_token, image_attention, num_patches, target_tokens, esp=esp)
            selected = torch.tensor(
                _repair_selection(selected.tolist(), image_attention, _finite_holov_score(upper_scores, image_attention), target_tokens),
                device=image_token.device,
                dtype=torch.long,
            )
            final_tokens = len(selected)
        else:
            selected = base_selected
            final_tokens = len(selected)
        _rb_log(
            mode="cond_budget",
            variant=rb_variant,
            base_tokens=base_tokens,
            delta_tokens=delta_tokens,
            final_tokens=final_tokens,
            risk_score=risk_score,
            trigger_tau=rb_trigger_tau,
            triggered=triggered,
            trigger_reason=risk_reason if triggered else "below_tau",
            preproj_available=preproj_available,
            reserve_source="holov_upper" if triggered else "none",
        )
        return selected

    if not triggered:
        _rb_log(
            mode="rb",
            variant=rb_variant,
            base_tokens=base_tokens,
            delta_tokens=delta_tokens,
            final_tokens=len(base_selected),
            risk_score=risk_score,
            trigger_tau=rb_trigger_tau,
            triggered=False,
            trigger_reason="below_tau",
            preproj_available=preproj_available,
            reserve_source="none",
        )
        return base_selected

    reserve_count = max(0, target_tokens - len(base_selected))
    reserve = _rb_reserve_indices(
        image_token=image_token,
        image_attention=image_attention,
        score_tokens=score_tokens,
        token_risk=token_risk,
        base_selected=base_selected,
        reserve_count=reserve_count,
        num_patches=num_patches,
        subspace_rank=rb_subspace_rank,
        query_weight=rb_query_weight,
        detail_weight=rb_detail_weight,
        residual_weight=rb_residual_weight,
        leaf_weight=rb_leaf_weight,
        text_features=text_features,
        esp=esp,
    )
    selected = torch.cat([base_selected, reserve.to(base_selected.device)], dim=0)
    selected = _dedupe_preserve_order(selected.tolist())
    if len(selected) < target_tokens:
        _, _, _, token_scores = _holov_patch_state(image_token, image_attention, num_patches, target_tokens, esp=esp)
        selected = _repair_selection(selected, image_attention, _finite_holov_score(token_scores, image_attention), target_tokens)
    selected_tensor = torch.tensor(selected[:target_tokens], device=image_token.device, dtype=torch.long)
    _rb_log(
        mode="rb",
        variant=rb_variant,
        base_tokens=base_tokens,
        delta_tokens=delta_tokens,
        final_tokens=len(selected_tensor),
        risk_score=risk_score,
        trigger_tau=rb_trigger_tau,
        triggered=True,
        trigger_reason=risk_reason,
        preproj_available=preproj_available,
        reserve_source="preproj" if preproj_available else "postproj",
    )
    return selected_tensor


def _rb_sample_risk(
    image_token,
    image_attention,
    num_patches,
    text_features=None,
    pre_projector_tokens=None,
    use_preproj=True,
    esp=1e-6,
):
    score_tokens, preproj_available = _rb_score_tokens(image_token, pre_projector_tokens, use_preproj)
    detail = _minmax(_local_residual_norm(score_tokens, esp=esp), esp=esp)
    detail_entropy = float(_normalized_entropy(detail, esp=esp).item())
    layout = _rb_layout_risk(score_tokens, num_patches, esp=esp)
    query = _query_relevance(image_token, text_features, esp=esp)
    query_risk = float(query.topk(k=min(8, len(query))).values.mean().item()) if len(query) > 0 else 0.0
    if len(detail) > 1:
        high_detail = detail >= torch.quantile(detail.float(), 0.80)
        ocr_risk = float(high_detail.float().mean().item())
    else:
        ocr_risk = 0.0
    risk = 0.35 * ocr_risk + 0.25 * detail_entropy + 0.20 * layout + 0.20 * query_risk
    if ocr_risk >= max(detail_entropy, layout, query_risk):
        reason = "ocr"
    elif detail_entropy >= max(layout, query_risk):
        reason = "detail"
    elif layout >= query_risk:
        reason = "layout"
    else:
        reason = "query"
    token_risk = _minmax(0.50 * detail + 0.30 * _minmax(image_attention.float(), esp=esp) + 0.20 * query, esp=esp)
    return float(risk), token_risk, reason, score_tokens, preproj_available


def _rb_score_tokens(image_token, pre_projector_tokens=None, use_preproj=True):
    if bool(use_preproj) and torch.is_tensor(pre_projector_tokens) and pre_projector_tokens.ndim == 2 and pre_projector_tokens.shape[0] == image_token.shape[0]:
        return pre_projector_tokens.to(device=image_token.device), True
    return image_token, False


def _rb_layout_risk(tokens, num_patches, esp=1e-6):
    if tokens.shape[0] <= 1:
        return 0.0
    ranges = _split_ranges(tokens.shape[0], max(1, int(num_patches)))
    local = []
    for start, end in ranges:
        if end - start <= 1:
            local.append(torch.tensor(0.0, device=tokens.device))
            continue
        residual = _local_residual_norm(tokens[start:end], esp=esp)
        local.append(residual.std(unbiased=False) + _normalized_entropy(residual, esp=esp))
    if not local:
        return 0.0
    values = _minmax(torch.stack(local), esp=esp)
    return float(values.topk(k=min(2, len(values))).values.mean().item())


def _rb_reserve_indices(
    image_token,
    image_attention,
    score_tokens,
    token_risk,
    base_selected,
    reserve_count,
    num_patches,
    subspace_rank=8,
    query_weight=0.20,
    detail_weight=0.20,
    residual_weight=0.35,
    leaf_weight=0.10,
    text_features=None,
    esp=1e-6,
):
    if reserve_count <= 0:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)
    base_set = {int(idx) for idx in base_selected.tolist()}
    candidates = [idx for idx in range(image_token.shape[0]) if idx not in base_set]
    if not candidates:
        return torch.zeros(0, device=image_token.device, dtype=torch.long)

    rel = _query_relevance(image_token, text_features, esp=esp)
    residual = _rb_subspace_residual(score_tokens, rank=subspace_rank, esp=esp)
    detail = _minmax(_local_residual_norm(score_tokens, esp=esp), esp=esp)
    leaf_prior = _rb_leaf_prior(score_tokens, image_attention, token_risk, num_patches, esp=esp)
    score = (
        float(query_weight) * rel
        + float(residual_weight) * residual
        + float(detail_weight) * detail
        + float(leaf_weight) * leaf_prior
        + 0.15 * token_risk.float()
    )
    idx = torch.tensor(candidates, device=image_token.device, dtype=torch.long)
    return torch.tensor(_topk_from_candidates(candidates, score[idx].float(), reserve_count, image_token.device), device=image_token.device, dtype=torch.long)


def _rb_subspace_residual(tokens, rank=8, esp=1e-6):
    if tokens.shape[0] <= 2 or tokens.shape[1] <= 1:
        return _minmax(_local_residual_norm(tokens, esp=esp), esp=esp)
    x = tokens.float() - tokens.float().mean(dim=0, keepdim=True)
    rank = int(max(1, min(int(rank), x.shape[0] - 1, x.shape[1])))
    try:
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        basis = vh[:rank].transpose(0, 1)
        recon = torch.mm(torch.mm(x, basis), basis.transpose(0, 1))
        residual = (x - recon).norm(dim=1)
    except RuntimeError:
        residual = _local_residual_norm(tokens, esp=esp)
    return _minmax(residual, esp=esp)


def _rb_leaf_prior(tokens, image_attention, token_risk, num_patches, esp=1e-6):
    prior = torch.zeros(tokens.shape[0], device=tokens.device, dtype=torch.float32)
    ranges = _split_ranges(tokens.shape[0], max(1, int(num_patches)))
    for start, end in ranges:
        child_ranges = _split_ranges(end - start, min(4, max(1, end - start)))
        child_scores = []
        for child_start, child_end in child_ranges:
            abs_start, abs_end = start + child_start, start + child_end
            local_risk = token_risk[abs_start:abs_end].float()
            local_attn = image_attention[abs_start:abs_end].float()
            child_scores.append(local_risk.mean() + 0.10 * _normalized_entropy(local_attn, esp=esp))
        if not child_scores:
            continue
        child_scores = _minmax(torch.stack(child_scores), esp=esp)
        for (child_start, child_end), score in zip(child_ranges, child_scores):
            prior[start + child_start : start + child_end] = score.float()
    return _minmax(prior, esp=esp)


def _dedupe_preserve_order(indices):
    output = []
    seen = set()
    for idx in indices:
        idx = int(idx)
        if idx in seen:
            continue
        seen.add(idx)
        output.append(idx)
    return output


def _rb_log(
    mode,
    variant,
    base_tokens,
    delta_tokens,
    final_tokens,
    risk_score,
    trigger_tau,
    triggered,
    trigger_reason,
    preproj_available,
    reserve_source,
):
    print(
        "[RB] "
        f"mode={mode} variant={variant or 'none'} base_tokens={base_tokens} delta_tokens={delta_tokens} "
        f"final_tokens={final_tokens} risk_score={risk_score:.4f} trigger_tau={float(trigger_tau):.4f} "
        f"triggered={str(bool(triggered)).lower()} trigger_reason={trigger_reason or 'none'} "
        f"trigger_rate={1.0 if triggered else 0.0:.4f} avg_tokens={final_tokens:.2f} "
        f"preproj_available={str(bool(preproj_available)).lower()} reserve_source={reserve_source}",
        flush=True,
    )


def _batch_text_features(text_features, batch_idx, batch_size):
    if text_features is None:
        return None
    if isinstance(text_features, (list, tuple)):
        if len(text_features) == batch_size:
            return text_features[batch_idx]
        if len(text_features) == 1:
            return text_features[0]
        return None
    if torch.is_tensor(text_features):
        if text_features.ndim == 3 and text_features.shape[0] == batch_size:
            return text_features[batch_idx]
        if text_features.ndim == 2:
            return text_features
    return None


def _tor_tessellate_ranges(
    image_token,
    image_attention,
    base_grid=4,
    min_leaf_size=8,
    max_leaf_count=16,
    detail_weight=0.35,
    attention_weight=0.45,
    hetero_weight=0.20,
    query_weight=0.0,
    ocr_safe=False,
    text_features=None,
    esp=1e-6,
):
    token_risk = _tor_token_risk(
        image_token,
        image_attention,
        detail_weight=detail_weight,
        attention_weight=attention_weight,
        query_weight=query_weight,
        text_features=text_features,
        ocr_safe=ocr_safe,
        esp=esp,
    )
    leaves = _split_ranges(image_token.shape[0], max(1, int(base_grid)))
    min_leaf_size = max(2, int(min_leaf_size))
    max_leaf_count = max(len(leaves), int(max_leaf_count))

    while len(leaves) < max_leaf_count:
        best_idx = None
        best_score = None
        for idx, (start, end) in enumerate(leaves):
            if end - start < 2 * min_leaf_size:
                continue
            score = _tor_split_score(token_risk, image_attention, start, end, hetero_weight=hetero_weight, esp=esp)
            if best_score is None or float(score.item()) > float(best_score.item()):
                best_idx = idx
                best_score = score
        if best_idx is None:
            break
        start, end = leaves[best_idx]
        split_at = _risk_balanced_split(token_risk[start:end], start, end, min_leaf_size, esp=esp)
        if split_at <= start or split_at >= end:
            break
        leaves = leaves[:best_idx] + [(start, split_at), (split_at, end)] + leaves[best_idx + 1 :]
    return leaves, token_risk


def _tor_token_risk(
    image_token,
    image_attention,
    detail_weight=0.35,
    attention_weight=0.45,
    query_weight=0.0,
    text_features=None,
    ocr_safe=False,
    esp=1e-6,
):
    detail = _minmax(_local_residual_norm(image_token, esp=esp), esp=esp)
    attn = _minmax(image_attention.float(), esp=esp)
    query = _query_relevance(image_token, text_features, esp=esp)
    risk = float(detail_weight) * detail + float(attention_weight) * attn + float(query_weight) * query
    if ocr_safe:
        local_detail = detail > torch.quantile(detail.float(), 0.75)
        risk = risk + 0.10 * local_detail.float()
    return _minmax(risk, esp=esp)


def _query_relevance(image_token, text_features=None, esp=1e-6):
    if text_features is None or not torch.is_tensor(text_features) or text_features.numel() == 0:
        return torch.zeros(image_token.shape[0], device=image_token.device)
    if text_features.ndim != 2 or text_features.shape[-1] != image_token.shape[-1]:
        return torch.zeros(image_token.shape[0], device=image_token.device)
    visual = image_token.float()
    text = text_features.float().to(image_token.device)
    visual = visual / (visual.norm(dim=-1, keepdim=True) + esp)
    text = text / (text.norm(dim=-1, keepdim=True) + esp)
    rel = torch.mm(visual, text.transpose(0, 1)).max(dim=1).values
    return _minmax(rel, esp=esp)


def _tor_split_score(token_risk, image_attention, start, end, hetero_weight=0.20, esp=1e-6):
    local_risk = token_risk[start:end].float()
    local_attn = image_attention[start:end].float()
    mass = local_risk.mean()
    hetero = local_risk.std(unbiased=False) + _normalized_entropy(local_attn, esp=esp)
    size_bonus = torch.log(torch.tensor(float(end - start + 1), device=token_risk.device))
    return mass + float(hetero_weight) * hetero + 0.01 * size_bonus


def _risk_balanced_split(local_risk, start, end, min_leaf_size, esp=1e-6):
    length = end - start
    if length < 2 * min_leaf_size:
        return start + length // 2
    cumulative = torch.cumsum(local_risk.float().clamp_min(0) + esp, dim=0)
    midpoint = cumulative[-1] / 2
    local_split = int(torch.searchsorted(cumulative, midpoint).item())
    local_split = max(min_leaf_size, min(length - min_leaf_size, local_split))
    return start + local_split


def _tor_leaf_scores(leaves, risk, image_attention, text_features=None, esp=1e-6):
    scores = []
    for start, end in leaves:
        local_risk = risk[start:end].float()
        local_attn = image_attention[start:end].float()
        score = local_risk.mean() + 0.15 * _normalized_entropy(local_attn, esp=esp)
        scores.append(score)
    return torch.stack(scores) if scores else torch.zeros(0, device=risk.device)


def _tor_virtual_merge_budget(leaf_budget, leaf_scores):
    if len(leaf_budget) < 3 or int(leaf_budget.sum().item()) <= 0:
        return leaf_budget
    budget = leaf_budget.clone()
    low = torch.argsort(leaf_scores, descending=False)
    high = torch.argsort(leaf_scores, descending=True)
    donors = [int(idx.item()) for idx in low if int(budget[idx].item()) > 1]
    receivers = [int(idx.item()) for idx in high]
    if not donors or not receivers:
        return budget
    donor = donors[0]
    receiver = receivers[0]
    if donor != receiver:
        budget[donor] -= 1
        budget[receiver] += 1
    return budget


def _tor_candidate_scores(image_token, image_attention, risk, candidates, token_scores, esp=1e-6):
    idx = torch.tensor(candidates, device=image_token.device, dtype=torch.long)
    base = token_scores[idx].float()
    if not torch.isfinite(base).all():
        base = image_attention[idx].float()
    return base + 1e3 * risk[idx].float()


def _tor_is_ocr_like_leaf(image_token, risk, start, end, esp=1e-6):
    if end - start <= 2:
        return False
    local_risk = risk[start:end].float()
    detail = _local_residual_norm(image_token[start:end], esp=esp)
    return bool(
        local_risk.mean().item() >= 0.60
        or detail.std(unbiased=False).item() >= 0.45
        or (end - start <= 12 and local_risk.max().item() >= 0.75)
    )


def _stripe_preserving_select(candidates, scores, k, device):
    if k <= 0 or not candidates:
        return []
    k = min(int(k), len(candidates))
    if k == 1:
        return _topk_from_candidates(candidates, scores, 1, device)
    order = torch.argsort(scores, descending=True).tolist()
    chosen = []
    used = set()
    bins = _split_ranges(len(candidates), k)
    for start, end in bins:
        local = list(range(start, end))
        if not local:
            continue
        local_scores = scores[torch.tensor(local, device=device)]
        best_local = local[int(torch.argmax(local_scores).item())]
        chosen.append(candidates[best_local])
        used.add(best_local)
    for idx in order:
        if len(chosen) >= k:
            break
        if idx in used:
            continue
        chosen.append(candidates[int(idx)])
    return chosen[:k]


def _tor_log_once(image_token, leaves, holov_full, selected, risk, variant=None, ocr_safe=False, virtual_merge=False):
    count = getattr(_tor_log_once, "_count", 0)
    if count >= 8:
        return
    selected_set = {int(idx) for idx in selected}
    holov_set = {int(idx) for idx in holov_full}
    overlap = len(selected_set & holov_set) / max(1, len(selected_set))
    moved = len(selected_set - holov_set)
    leaf_sizes = [end - start for start, end in leaves]
    print(
        "[ToR] "
        f"variant={variant} leaves={len(leaves)} leaf_min={min(leaf_sizes)} leaf_max={max(leaf_sizes)} "
        f"overlap={overlap:.4f} moved={moved} risk_mean={float(risk.mean().item()):.4f} "
        f"ocr_safe={ocr_safe} virtual_merge={virtual_merge}",
        flush=True,
    )
    _tor_log_once._count = count + 1


def _normalized_entropy(values, esp=1e-6):
    if len(values) <= 1:
        return torch.tensor(0.0, device=values.device)
    probs = values.float().clamp_min(0)
    total = probs.sum()
    if float(total.item()) <= esp:
        return torch.tensor(1.0, device=values.device)
    probs = probs / (total + esp)
    entropy = -(probs * torch.log(probs + esp)).sum()
    return entropy / torch.log(torch.tensor(float(len(values)), device=values.device))


def _local_residual_norm(tokens, esp=1e-6):
    if len(tokens) == 0:
        return torch.zeros(0, device=tokens.device)
    center = tokens.float().mean(dim=0, keepdim=True)
    residual = (tokens.float() - center).norm(dim=1)
    return residual / (residual.mean() + esp)


def _minmax(values, esp=1e-6):
    if len(values) == 0:
        return values
    return (values - values.min()) / (values.max() - values.min() + esp)


def _topk_local_indices(scores, k, offset):
    if k <= 0 or len(scores) == 0:
        return []
    _, top_indices = torch.topk(scores, k=min(int(k), len(scores)))
    return (top_indices + offset).tolist()


def _topk_from_candidates(candidates, scores, k, device):
    if k <= 0 or not candidates:
        return []
    _, order = torch.topk(scores, k=min(int(k), len(candidates)))
    return [candidates[int(idx.item())] for idx in order]


def _bounded_child_budget(child_scores, total, max_shift):
    device = child_scores.device
    child_count = len(child_scores)
    if total <= 0 or child_count == 0:
        return torch.zeros(child_count, device=device, dtype=torch.long)
    weights = torch.softmax(child_scores.float(), dim=0)
    raw = (weights * total).floor().long()
    remainder = int(total - raw.sum().item())
    if remainder > 0:
        _, order = torch.topk(weights, k=min(remainder, child_count))
        for idx in order[:remainder]:
            raw[idx] += 1

    uniform = torch.zeros(child_count, device=device, dtype=torch.long)
    for idx in range(total):
        uniform[idx % child_count] += 1
    lower = torch.clamp(uniform - int(max_shift), min=0)
    upper = uniform + int(max_shift)
    bounded = torch.minimum(torch.maximum(raw, lower), upper)

    diff = int(total - bounded.sum().item())
    while diff != 0:
        if diff > 0:
            candidates = torch.where(bounded < upper)[0]
            if len(candidates) == 0:
                break
            best = candidates[torch.argmax(child_scores[candidates])]
            bounded[best] += 1
            diff -= 1
        else:
            candidates = torch.where(bounded > lower)[0]
            if len(candidates) == 0:
                break
            worst = candidates[torch.argmin(child_scores[candidates])]
            bounded[worst] -= 1
            diff += 1
    return bounded


def _repair_selection(selected, image_attention, token_scores, new_image_token_num):
    seen = set()
    deduped = []
    for idx in selected:
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            deduped.append(idx)
    if len(deduped) > new_image_token_num:
        return deduped[:new_image_token_num]
    if len(deduped) < new_image_token_num:
        score = token_scores.clone()
        if not torch.isfinite(score).all():
            score = image_attention.float().clone()
        for idx in seen:
            score[idx] = float("-inf")
        need = min(new_image_token_num - len(deduped), int(torch.isfinite(score).sum().item()))
        if need > 0:
            _, fill = torch.topk(score, k=need)
            deduped.extend(fill.tolist())
    return deduped[:new_image_token_num]


def _gather_and_pad(image_token, selected, new_image_token_num):
    D = image_token.shape[-1]
    if len(selected) > 0:
        new_image_tokens = image_token[selected[:new_image_token_num]]
    else:
        new_image_tokens = torch.zeros((0, D), device=image_token.device, dtype=image_token.dtype)
    actual_tokens = new_image_tokens.size(0)
    if actual_tokens < new_image_token_num:
        padding = torch.zeros(
            (new_image_token_num - actual_tokens, D),
            device=image_token.device,
            dtype=image_token.dtype,
        )
        new_image_tokens = torch.cat([new_image_tokens, padding], dim=0)
    elif actual_tokens > new_image_token_num:
        new_image_tokens = new_image_tokens[:new_image_token_num]
    return new_image_tokens


def _parse_force_indices_payload(payload, *, batch_index=0, batch_size=1):
    if payload is None:
        raise ValueError("force_indices mode requires force_indices or force_indices_json.")
    if torch.is_tensor(payload):
        values = payload.detach().cpu().tolist()
    elif isinstance(payload, str):
        raw = payload.strip()
        if os.path.exists(raw):
            with open(raw, "r", encoding="utf-8") as handle:
                values = json.load(handle)
        else:
            try:
                values = json.loads(raw)
            except json.JSONDecodeError:
                values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    else:
        values = payload

    if isinstance(values, dict):
        for key in ("indices", "force_indices", "forced_indices", "selected_indices"):
            if key in values:
                values = values[key]
                break
    if (
        isinstance(values, (list, tuple))
        and batch_size > 1
        and len(values) == batch_size
        and all(isinstance(item, (list, tuple)) or torch.is_tensor(item) for item in values)
    ):
        values = values[batch_index]
    if torch.is_tensor(values):
        values = values.detach().cpu().tolist()
    return [int(index) for index in values]


def _validate_force_indices(indices, expected_k, num_visual_tokens):
    values = [int(index) for index in indices]
    if len(values) != int(expected_k):
        raise ValueError(f"force_indices must contain exactly {expected_k} indices, got {len(values)}.")
    if len(set(values)) != len(values):
        raise ValueError("force_indices must be unique.")
    if values and (min(values) < 0 or max(values) >= int(num_visual_tokens)):
        raise ValueError(f"force_indices out of range for {num_visual_tokens} visual tokens.")
    return values


def apply_forced_visual_indices(image_features, forced_indices):
    if not torch.is_tensor(forced_indices):
        forced_indices = torch.tensor(forced_indices, device=image_features.device, dtype=torch.long)
    else:
        forced_indices = forced_indices.to(device=image_features.device, dtype=torch.long)
    return image_features[forced_indices]


def _force_indices_select_indices(
    image_token,
    new_image_token_num,
    *,
    force_indices=None,
    force_indices_json=None,
    batch_index=0,
    batch_size=1,
):
    payload = force_indices if force_indices is not None else force_indices_json
    indices = _parse_force_indices_payload(payload, batch_index=batch_index, batch_size=batch_size)
    indices = _validate_force_indices(indices, new_image_token_num, image_token.shape[0])
    return torch.tensor(indices, device=image_token.device, dtype=torch.long)
