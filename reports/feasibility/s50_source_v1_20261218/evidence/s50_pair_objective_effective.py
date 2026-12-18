def s50_pair_objective(model, sample, generator, dev, head, twins):
    ex = {k: torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v for k, v in sample.items()}
    boxes = ex["dets"][:, :4]
    spatial, feat, logits = encode_spatial(model, ex["tokens"], boxes, ex["groups"])
    qual = model.quality(logits)
    query = slice(ex["start"], None)
    idx = ex["ids"]
    mem = model.combine(feat[idx], ex["valid"], ex["ages"], qual[idx])
    zero = feat.sum() * 0.0
    losses = dict.fromkeys(PAIR_WEIGHTS, zero)
    pos = ex["positives"]
    if len(mem) and len(boxes[query]):
        ages = torch.where(ex["valid"], ex["ages"], 100.0).amin(1)
        parts = score_parts(model, feat[query], mem, boxes[query], ex["predictions"], ex["dets"][query, 4], qual[query], ages)
        additive = head(spatial[query], feat[query], logits[query], mem)
        score = combine_scores(*parts, DEFAULT_CALIBRATION[0]) + additive
        losses["additive_abs"] = additive.abs().mean().detach()
        losses["association"] = F.binary_cross_entropy_with_logits(8.0 * (score - 0.43), pos.float())
        if pos.any():
            sim = feat[query] @ mem.T / 0.12
            losses["contrastive"] = 0.5 * (info_nce(sim, pos) + info_nce(sim.T, pos.T))
    sup = ex["labels"] >= 0
    if model.learn_visibility and sup.any():
        losses["visibility"] = F.binary_cross_entropy_with_logits(logits[query][sup], ex["visibility"][sup])
        if model.spatial_mask:
            ov = box_iou(boxes[query], boxes[query])
            ov.fill_diagonal_(0.0)
            same = ex["labels"][:, None] == ex["labels"][None, :]
            hard = (~same) & sup[:, None] & sup[None, :] & (ov >= 0.30)
            if hard.any():
                losses["separation"] = F.relu((feat[query] @ feat[query].T)[hard] - 0.30).mean()
        aug, partial, mask, _, ids = cut_paste(ex["tokens"][query], boxes[query], ex["visibility"], ex["labels"], generator)
        if ids:
            _, syn, _ = model.encode(aug, partial, ex["groups"][query])
            losses["visibility"] = 0.5 * (losses["visibility"] + F.binary_cross_entropy_with_logits(syn[ids], mask[ids]))
    base = sum(PAIR_WEIGHTS[k] * losses[k] for k in PAIR_WEIGHTS)
    auxiliary, response = auxiliary_parts(head, model, ex["tokens"][query], boxes[query], mem, twins)
    losses["source_ce_weighted"] = (auxiliary - 0.10 * response).detach()
    losses["paired_mse"] = response.detach()
    losses.setdefault("additive_abs", zero.detach())
    return base + auxiliary, losses
