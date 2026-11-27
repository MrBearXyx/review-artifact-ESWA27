"""Dynamic-k assignment with bounded, deterministic missing-GT repair."""
import torch


def repair_missing_gt(matching, cost):
    """Preserve valid assignments while giving each GT at least one query."""
    num_queries, num_gt = matching.shape
    if num_queries < num_gt:
        raise ValueError(f"Matching needs queries >= GT count, got {num_queries} < {num_gt}")
    missing = torch.where(matching.sum(0) == 0)[0].tolist()
    for gt in missing:
        assigned = matching.sum(1) > 0
        free = torch.where(~assigned)[0]
        if free.numel():
            query = free[cost[free, gt].argmin()]
        else:
            owners = matching.argmax(1)
            counts = matching.sum(0)
            donors = torch.where(counts[owners] > 1)[0]
            if not donors.numel():
                raise RuntimeError("No spare query remains for an uncovered GT")
            reassignment_cost = cost[donors, gt] - cost[donors, owners[donors]]
            query = donors[reassignment_cost.argmin()]
        matching[query] = 0
        matching[query, gt] = 1
    if bool((matching.sum(1) > 1).any()) or bool((matching.sum(0) == 0).any()):
        raise RuntimeError("Invalid repaired assignment")
    return matching


def dynamic_k_assign(cost, pair_wise_ious, num_gt, ota_k):
    if cost.ndim != 2 or cost.shape != pair_wise_ious.shape or cost.shape[1] != num_gt:
        raise ValueError("Matching cost/IoU dimensions disagree")
    num_queries = cost.shape[0]
    if num_gt == 0:
        return (torch.zeros(num_queries, device=cost.device, dtype=torch.bool),
                torch.empty(0, device=cost.device, dtype=torch.long)), torch.empty(0, device=cost.device, dtype=torch.long)
    if num_queries < num_gt:
        raise ValueError(f"Matching needs queries >= GT count, got {num_queries} < {num_gt}")
    if ota_k < 1:
        raise ValueError("OTA_K must be positive")
    if not bool(torch.isfinite(cost).all()) or not bool(torch.isfinite(pair_wise_ious).all()):
        raise ValueError("Non-finite matching cost or IoU")
    candidate_k = min(int(ota_k), num_queries)
    top_ious = torch.topk(pair_wise_ious, candidate_k, dim=0).values
    dynamic_ks = top_ious.sum(0).to(torch.long).clamp(min=1, max=candidate_k)
    # Stable ranking resolves tied costs by query index.
    query_order = torch.argsort(cost, dim=0, stable=True)[:candidate_k]
    selected_ranks = torch.arange(candidate_k, device=cost.device)[:, None] < dynamic_ks[None]
    matching = torch.zeros_like(cost)
    matching.scatter_(0, query_order, selected_ranks.to(matching.dtype))
    conflicts = matching.sum(1) > 1
    conflict_queries = torch.where(conflicts)[0]
    if conflict_queries.numel():
        best_gt = cost[conflict_queries].argmin(1)
        matching[conflict_queries] = 0
        matching[conflict_queries, best_gt] = 1
    matching = repair_missing_gt(matching, cost)
    selected_query = matching.sum(1) > 0
    gt_indices = matching[selected_query].argmax(1)
    if torch.unique(gt_indices).numel() != num_gt:
        raise RuntimeError("Returned assignment lost GT coverage")
    matched_query_id = cost.masked_fill(matching == 0, float('inf')).argmin(0)
    return (selected_query, gt_indices), matched_query_id
