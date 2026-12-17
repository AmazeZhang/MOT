def _batched_propagate_tracks_s47(
    sam: Any,
    tracks: dict[int, TrackObj47],
    live_tids: list[int],
    vision_feats: list[torch.Tensor],
    vision_pos_embeds: list[torch.Tensor],
    feat_sizes: list[tuple[int, int]],
    cur_t: int,
    num_frames: int | None = None,
    acm_enabled: bool = False,
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Multi-anchor batched propagation matching official sam.track_step semantics (preserving K=1 S0 path)."""
    from sam2.modeling.sam2_utils import get_1d_sine_pe

    if not live_tids:
        return {}, {}
    device = vision_feats[-1].device
    C = sam.hidden_dim
    H, W = feat_sizes[-1]
    eff_num_frames = num_frames if num_frames is not None else max(cur_t + 1, sam.max_obj_ptrs_in_encoder)
    max_ptrs = min(eff_num_frames, sam.max_obj_ptrs_in_encoder)
    t_diff_max = float(max(1, max_ptrs - 1))
    tpos_dim = C if sam.proj_tpos_enc_in_obj_ptrs else sam.mem_dim
    multimask_output = sam._use_multimask(is_init_cond_frame=False, point_inputs=None)

    cond_cache: dict[int, list[tuple[int, dict]]] = {}
    groups: dict[tuple, list[int]] = {}
    read_meta: dict[int, dict] = {}

    for tid in live_tids:
        tr = tracks[tid]
        conds = tr.active_cond_entries(cur_t, acm_enabled=acm_enabled)
        cond_cache[tid] = conds
        cond_frames = {cf for cf, _ in conds}
        m_trels = tuple(
            sam.num_maskmem - tp
            for tp in range(1, sam.num_maskmem)
            if (cur_t - (sam.num_maskmem - tp)) not in cond_frames
            and 1 <= (sam.num_maskmem - tp) <= max_ptrs - 1
            and (cur_t - (sam.num_maskmem - tp)) in tr.fifo_slots
            and "maskmem_features" in tr.fifo_slots[cur_t - (sam.num_maskmem - tp)]
        )
        p_tdiffs = tuple(
            td
            for td in range(1, max_ptrs)
            if (cur_t - td) not in cond_frames and (cur_t - td) in tr.fifo_slots
        )
        sig = ("s47", len(conds), m_trels, p_tdiffs)
        groups.setdefault(sig, []).append(tid)
        read_meta[tid] = {
            "k": len(conds),
            "cond_frames": [int(cf) for cf, _ in conds],
            "cond_ages": [int(cur_t - cf) for cf, _ in conds],
            "recent_spatial_count": len(m_trels),
            "recent_ptr_count": len(p_tdiffs),
        }

    results: dict[int, dict] = {}
    high_res_base = [
        x.permute(1, 2, 0).view(1, x.size(2), *s) for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
    ]
    curr_last = vision_feats[-1]
    pos_last = vision_pos_embeds[-1]

    for sig, full_tids in groups.items():
        k_cond, m_trels, p_tdiffs = sig[1], sig[2], sig[3]
        if k_cond == 0:
            for tid in full_tids:
                results[tid] = sam.track_step(
                    frame_idx=cur_t,
                    is_init_cond_frame=False,
                    current_vision_feats=vision_feats,
                    current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=tracks[tid].build_step_output_dict(cur_t, acm_enabled=False),
                    num_frames=eff_num_frames,
                    track_in_reverse=False,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
            continue

        for s_idx in range(0, len(full_tids), 16):
            tids = full_tids[s_idx : s_idx + 16]
            B = len(tids)
            batch_conds = [cond_cache[tid] for tid in tids]
            batch_tr = [tracks[tid] for tid in tids]
            to_cat_mem, to_cat_pos = [], []
            ptrs_list, pos_list = [], []

            for ki in range(k_cond):
                c_feats = torch.cat([cs[ki][1]["maskmem_features"] for cs in batch_conds], dim=0).to(device, non_blocking=True)
                c_pos = torch.cat([cs[ki][1]["maskmem_pos_enc"][-1] for cs in batch_conds], dim=0).to(device)
                to_cat_mem.append(c_feats.flatten(2).permute(2, 0, 1))
                to_cat_pos.append(c_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[sam.num_maskmem - 1])
                ptrs_list.append(torch.cat([cs[ki][1]["obj_ptr"] for cs in batch_conds], dim=0).unsqueeze(0))
                pos_list.append(
                    torch.tensor(
                        [float(abs(cur_t - cs[ki][0])) for cs in batch_conds],
                        device=device,
                        dtype=torch.float32,
                    ).unsqueeze(0)
                )

            for t_rel in m_trels:
                prev_f = cur_t - t_rel
                m_feats = torch.cat([tr.fifo_slots[prev_f]["maskmem_features"] for tr in batch_tr], dim=0).to(device, non_blocking=True)
                m_pos = torch.cat([tr.fifo_slots[prev_f]["maskmem_pos_enc"][-1] for tr in batch_tr], dim=0).to(device)
                to_cat_mem.append(m_feats.flatten(2).permute(2, 0, 1))
                to_cat_pos.append(m_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[t_rel - 1])

            for td in p_tdiffs:
                prev_f = cur_t - td
                p_vec = torch.cat([tr.fifo_slots[prev_f]["obj_ptr"] for tr in batch_tr], dim=0).unsqueeze(0)
                ptrs_list.append(p_vec)
                pos_list.append(torch.full((1, B), float(td), device=device, dtype=torch.float32))

            ptrs = torch.cat(ptrs_list, dim=0)
            pos_tensor = torch.cat(pos_list, dim=0)
            if sam.add_tpos_enc_to_obj_ptrs:
                obj_pos = sam.obj_ptr_tpos_proj(get_1d_sine_pe(pos_tensor / t_diff_max, dim=tpos_dim))
            else:
                obj_pos = ptrs.new_zeros(ptrs.size(0), B, sam.mem_dim)
            if sam.mem_dim < C:
                splits = C // sam.mem_dim
                obj_ptrs = ptrs.reshape(ptrs.size(0), B, splits, sam.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
                obj_pos = obj_pos.repeat_interleave(splits, dim=0)
            else:
                obj_ptrs = ptrs
            to_cat_mem.append(obj_ptrs)
            to_cat_pos.append(obj_pos)

            memory = torch.cat(to_cat_mem, dim=0)
            memory_pos_embed = torch.cat(to_cat_pos, dim=0)
            pix_feat_with_mem = sam.memory_attention(
                curr=[curr_last.expand(-1, B, -1)],
                curr_pos=[pos_last.expand(-1, B, -1)],
                memory=memory,
                memory_pos=memory_pos_embed,
                num_obj_ptr_tokens=obj_ptrs.shape[0],
            )
            pix_feat = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
            high_res = [h.expand(B, -1, -1, -1) for h in high_res_base]
            (_, _, _, low_res_masks, high_res_masks, obj_ptr_out, object_score_logits) = sam._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=None,
                mask_inputs=None,
                high_res_features=high_res,
                multimask_output=multimask_output,
            )
            for bi, tid in enumerate(tids):
                results[tid] = {
                    "pred_masks": low_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "pred_masks_high_res": high_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "obj_ptr": obj_ptr_out[bi : bi + 1].detach().contiguous().clone(),
                    "object_score_logits": object_score_logits[bi : bi + 1].detach().contiguous().clone(),
                }
    _s49.observe(cur_t, groups, cond_cache)
    return results, read_meta
