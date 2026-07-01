import numpy as np

def compute_weighted_rigid_transform_2d(src, dst, weights):
    """
    Computes optimal 2D rigid transform (rotation + translation)
    that maps src -> dst using Weighted Kabsch algorithm.
    weights: (N,) array of weights
    """
    if len(src) < 2 or np.sum(weights) < 1e-9:
        return np.eye(2), np.zeros(2)

    # Normalize weights
    w_sum = np.sum(weights)
    weights = weights / w_sum

    # Weighted Centroids
    centroid_src = np.sum(src * weights[:, np.newaxis], axis=0)
    centroid_dst = np.sum(dst * weights[:, np.newaxis], axis=0)

    src_centered = src - centroid_src
    dst_centered = dst - centroid_dst

    # Weighted Covariance Matrix
    # H = (src_centered * weights[:, np.newaxis]).T @ dst_centered
    H = (src_centered * weights[:, np.newaxis]).T @ dst_centered

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_dst - R @ centroid_src
    return R, t

def compute_stitched_log_map_smooth(V, F, log_map_func, source_idx, local_radius, max_depth=3):
    """
    Stitches local log maps using Weighted Procrustes alignment and weighted blending.
    Robust to noise in log_map_func by prioritizing central (accurate) regions.
    """
    n_verts = V.shape[0]

    accum_coords = np.zeros((n_verts, 2))
    accum_weights = np.zeros((n_verts, 1))
    visited_global_mask = np.zeros(n_verts, dtype=bool)
    patch_transforms = {}

    # Init source
    patch_transforms[source_idx] = (np.eye(2), np.zeros(2))
    queue = [(source_idx, 0)]
    visited_centers = {source_idx}
    queried_centers_list = [source_idx]

    print(f"[Algo] Starting from {source_idx}, R={local_radius:.4f}, Depth={max_depth}")

    while len(queue) > 0:
        curr_center, depth = queue.pop(0)

        # 1. Local Log Map
        log_map = log_map_func(curr_center)
        dists = np.linalg.norm(log_map, axis=1)

        # 2. Valid Region
        valid_mask = dists <= local_radius
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) == 0:
            continue

        # 3. Alignment
        R, t = patch_transforms.get(curr_center, (None, None))

        # Calculate local confidence weights (higher near center)
        norm_d = dists[valid_indices] / local_radius
        # Weight function: (1 - d^2)^2, smooth falloff from 1 to 0
        local_weights = (np.maximum(0, 1 - norm_d**2))**2

        if R is None:
            overlap_mask = visited_global_mask[valid_indices]
            overlap_indices_local_idx = np.where(overlap_mask)[0] # indices into valid_indices
            overlap_indices = valid_indices[overlap_mask] # indices into V

            if len(overlap_indices) < 3:
                continue

            pts_local = log_map[overlap_indices]
            # Use current global average for alignment target
            pts_global = accum_coords[overlap_indices] / accum_weights[overlap_indices]

            # Combine local confidence with global accumulated confidence
            # w_align = w_local * w_global
            w_local_overlap = local_weights[overlap_indices_local_idx]
            w_global_overlap = accum_weights[overlap_indices].flatten()
            w_align = w_local_overlap * w_global_overlap

            R, t = compute_weighted_rigid_transform_2d(pts_local, pts_global, w_align)
            patch_transforms[curr_center] = (R, t)

        # 4. Blending
        weights = local_weights[:, np.newaxis]

        pts_local_all = log_map[valid_indices]
        pts_global_pred = (R @ pts_local_all.T).T + t

        accum_coords[valid_indices] += pts_global_pred * weights
        accum_weights[valid_indices] += weights
        visited_global_mask[valid_indices] = True

        # 5. Expand (BFS)
        if depth < max_depth:
            norm_d = dists[valid_indices] / local_radius
            shell_mask = (norm_d > 0.75) & (norm_d < 0.95)
            candidates = [idx for idx in valid_indices[shell_mask] if idx not in visited_centers]

            if candidates:
                # Strategy: pick moderately far candidates with angular diversity
                # 1) distances to the original source in 3D
                cand_pos = V[candidates]
                source_pos = V[source_idx]
                dists_to_source = np.linalg.norm(cand_pos - source_pos, axis=1)
                # 2) angles in local 2D coordinates around current center
                cand_uv = log_map[candidates]
                cand_angles = np.arctan2(cand_uv[:, 1], cand_uv[:, 0])  # [-pi, pi]
                # bin angles to encourage spread
                num_bins = 8
                bins = np.linspace(-np.pi, np.pi, num_bins + 1)
                selected = []
                for b in range(num_bins):
                    bin_mask = (cand_angles >= bins[b]) & (cand_angles < bins[b + 1])
                    idxs = np.where(bin_mask)[0]
                    if len(idxs) == 0:
                        continue
                    # choose farthest from source in this bin
                    best_local = idxs[np.argmax(dists_to_source[idxs])]
                    selected.append(candidates[best_local])
                # fill remaining slots by farthest overall
                num_new = 5
                if len(selected) < num_new:
                    order = np.argsort(-dists_to_source)  # descending
                    for i in order:
                        ci = candidates[i]
                        if ci not in selected:
                            selected.append(ci)
                        if len(selected) >= num_new:
                            break

                for cand in selected:
                    if cand not in visited_centers:
                        visited_centers.add(cand)
                        queried_centers_list.append(cand)
                        queue.append((cand, depth + 1))

    # Finalize
    final_coords = np.full((n_verts, 2), np.nan)
    valid_final = accum_weights[:, 0] > 1e-6
    final_coords[valid_final] = accum_coords[valid_final] / accum_weights[valid_final]

    # Return indices, not positions, to avoid type confusion in caller
    queried_centers_list = V[queried_centers_list]

    return final_coords, queried_centers_list

# ==========================================
# GUI & Interaction
# ==========================================
