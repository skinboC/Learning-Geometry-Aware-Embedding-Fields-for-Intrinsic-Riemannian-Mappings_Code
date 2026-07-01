import numpy as np

def align_uv_procrustes(uv_source, uv_target, allow_reflection=False, allow_translation=True):
    """
    Aligns uv_source to uv_target using Orthogonal Procrustes Analysis.
    Finds optimal Rotation R and Translation t such that:
        uv_aligned = uv_source @ R.T + t
    minimizes || uv_aligned - uv_target ||^2.

    Args:
        uv_source: (N, 2) numpy array, source coordinates.
        uv_target: (N, 2) numpy array, target coordinates.
        allow_reflection: bool, if False, ensures det(R) = 1 (strict rotation).
                          If True, allows det(R) = -1 (reflection).
        allow_translation: bool, if True (default), computes optimal translation (centering).
                           If False, assumes data is already centered (or we want rotation around origin).

    Returns:
        uv_aligned: (N, 2) numpy array
        R: (2, 2) rotation matrix (such that p_tgt ~ R @ p_src + t_col)
           Note: Since inputs are (N,2), the application is p @ R.T
        t: (2,) translation vector
    """

    # Check input shapes
    if uv_source.shape != uv_target.shape:
        raise ValueError(f"Shape mismatch: {uv_source.shape} vs {uv_target.shape}")

    # 1. Compute centroids
    if allow_translation:
        center_src = np.mean(uv_source, axis=0)
        center_tgt = np.mean(uv_target, axis=0)
    else:
        center_src = np.zeros(2)
        center_tgt = np.zeros(2)

    # 2. Center the points
    src_centered = uv_source - center_src
    tgt_centered = uv_target - center_tgt

    # 3. Compute covariance matrix H = Source_centered^T @ Target_centered
    # Shape: (2, N) @ (N, 2) -> (2, 2)
    H = src_centered.T @ tgt_centered

    # 4. SVD
    # H = U @ S @ Vt
    U, S, Vt = np.linalg.svd(H)

    # 5. Compute Rotation
    # R = V @ U.T
    # In numpy, Vt is V.T, so V = Vt.T
    R = Vt.T @ U.T

    # 6. Handle reflection
    if not allow_reflection:
        det = np.linalg.det(R)
        if det < 0:
            # Reflection detected. Fix it by negating the column of V corresponding
            # to the smallest singular value (last column).
            # V is Vt.T, so we negate last row of Vt
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

    # 7. Compute translation
    # t = center_tgt - R @ center_src (for column vectors)
    # For row vectors:
    # aligned = (src - c_src) @ R.T + c_tgt
    #         = src @ R.T - c_src @ R.T + c_tgt
    # So t_eff = c_tgt - c_src @ R.T
    t = center_tgt - center_src @ R.T

    # 8. Apply
    uv_aligned = uv_source @ R.T + t

    return uv_aligned, R, t

def compute_angular_distortion(V, F, uv, method='face', valid_mask=None):
    """
    Compute Angular Distortion (Conformality) of the mapping.
    Compares 3D angles on the mesh with 2D angles in the UV plane.

    Args:
        V: (N, 3) Vertices in 3D
        F: (M, 3) Faces indices
        uv: (N, 2) UV coordinates
        method: 'face' (default) - computes distortion per face corner.
        valid_mask: (N,) Boolean array indicating valid vertices (e.g. within geodesic radius).
                    If provided, only faces with all 3 vertices valid are considered.

    Returns:
        distortion_deg: (M*3,) Array of angular differences in degrees for each corner.
                        Or scalar mean if aggregated.
        mean_distortion: Scalar mean angular distortion in degrees.
    """
    # 1. Get vertices for each face
    # shape: (M, 3, 3)
    # tri_3d[i] = [A, B, C] for face i
    tri_3d = V[F]
    tri_uv = uv[F]

    # 2. Compute edge vectors
    # e0 = B - A (Edge AB)
    # e1 = C - B (Edge BC)
    # e2 = A - C (Edge CA)

    e0_3d = tri_3d[:, 1] - tri_3d[:, 0]
    e1_3d = tri_3d[:, 2] - tri_3d[:, 1]
    e2_3d = tri_3d[:, 0] - tri_3d[:, 2]

    e0_uv = tri_uv[:, 1] - tri_uv[:, 0]
    e1_uv = tri_uv[:, 2] - tri_uv[:, 1]
    e2_uv = tri_uv[:, 0] - tri_uv[:, 2]

    # 3. Filter "Cut Locus" triangles (Tearing)
    len0_3d = np.linalg.norm(e0_3d, axis=1)
    len1_3d = np.linalg.norm(e1_3d, axis=1)
    len2_3d = np.linalg.norm(e2_3d, axis=1)

    len0_uv = np.linalg.norm(e0_uv, axis=1)
    len1_uv = np.linalg.norm(e1_uv, axis=1)
    len2_uv = np.linalg.norm(e2_uv, axis=1)

    # Avoid division by zero
    eps = 1e-8
    ratio0 = len0_uv / (len0_3d + eps)
    ratio1 = len1_uv / (len1_3d + eps)
    ratio2 = len2_uv / (len2_3d + eps)

    # Heuristic: if any edge expands more than 5x, it's likely a cut/tear
    threshold_ratio = 5.0
    mask_valid = (ratio0 < threshold_ratio) & (ratio1 < threshold_ratio) & (ratio2 < threshold_ratio)

    # Also filter degenerate 3D triangles
    mask_valid &= (len0_3d > eps) & (len1_3d > eps) & (len2_3d > eps)

    # Filter degenerate UV triangles (if any)
    mask_valid &= (len0_uv > eps) & (len1_uv > eps) & (len2_uv > eps)

    # 4. Filter by Geodesic Radius (if mask provided)
    if valid_mask is not None:
        # Check if all vertices of the face are valid
        # valid_mask is (N,)
        # F is (M, 3)
        # face_valid is (M,)
        face_valid_mask = valid_mask[F[:, 0]] & valid_mask[F[:, 1]] & valid_mask[F[:, 2]]
        mask_valid &= face_valid_mask

    if np.sum(mask_valid) == 0:
        return np.array([]), 0.0

    # Apply mask
    e0_3d = e0_3d[mask_valid]
    e1_3d = e1_3d[mask_valid]
    e2_3d = e2_3d[mask_valid]

    e0_uv = e0_uv[mask_valid]
    e1_uv = e1_uv[mask_valid]
    e2_uv = e2_uv[mask_valid]

    # 4. Compute Angles
    def compute_angles(e_ab, e_bc, e_ca):
        # Angle at A: between AB and AC.
        # e_ab is B - A (vector AB)
        # e_ca is A - C. So AC is -e_ca.
        # But wait, let's look at standard definition.
        # e0 = B - A
        # e1 = C - B
        # e2 = A - C

        # Angle at A is between vector AB (e0) and vector AC (-e2).
        # cos A = dot(e0, -e2) / ...

        # Angle at B is between vector BC (e1) and vector BA (-e0).
        # cos B = dot(e1, -e0) / ...

        # Angle at C is between vector CA (e2) and vector CB (-e1).
        # cos C = dot(e2, -e1) / ...

        # Normalize vectors
        len_ab = np.linalg.norm(e_ab, axis=1, keepdims=True)
        len_bc = np.linalg.norm(e_bc, axis=1, keepdims=True)
        len_ca = np.linalg.norm(e_ca, axis=1, keepdims=True)

        # Avoid division by zero
        eps = 1e-12
        u_ab = e_ab / (len_ab + eps)
        u_bc = e_bc / (len_bc + eps)
        u_ca = e_ca / (len_ca + eps)

        # Cosines
        # Angle A: between u_ab and -u_ca
        cos_A = np.sum(u_ab * (-u_ca), axis=1)
        # Angle B: between u_bc and -u_ab
        cos_B = np.sum(u_bc * (-u_ab), axis=1)
        # Angle C: between u_ca and -u_bc
        cos_C = np.sum(u_ca * (-u_bc), axis=1)

        # Clamp for numerical stability
        cos_A = np.clip(cos_A, -1.0, 1.0)
        cos_B = np.clip(cos_B, -1.0, 1.0)
        cos_C = np.clip(cos_C, -1.0, 1.0)

        # Angles in degrees
        ang_A = np.degrees(np.arccos(cos_A))
        ang_B = np.degrees(np.arccos(cos_B))
        ang_C = np.degrees(np.arccos(cos_C))

        return np.stack([ang_A, ang_B, ang_C], axis=1) # (M_valid, 3)

    angles_3d = compute_angles(e0_3d, e1_3d, e2_3d)
    angles_uv = compute_angles(e0_uv, e1_uv, e2_uv)

    # 5. Compute Distortion
    # Absolute difference
    diff = np.abs(angles_3d - angles_uv) # (M_valid, 3)

    mean_distortion = np.mean(diff)

    return diff, mean_distortion

def compute_distance_distortion(V, F, uv, method='edge', valid_mask=None):
    """
    Compute Distance Distortion (Isometric Deviation) of the mapping.
    Compares 3D edge lengths on the mesh with 2D edge lengths in the UV plane.
    Ideally, for an isometric mapping, the ratio of lengths should be 1.
    However, LogMap is only isometric radially from the source.
    Tangential distances are distorted by curvature.

    We define distance distortion as the relative error of edge lengths:
    distortion = | L_uv / L_3d - 1 |

    Args:
        V: (N, 3) Vertices in 3D
        F: (M, 3) Faces indices
        uv: (N, 2) UV coordinates
        method: 'edge' (default) - computes distortion per edge.
        valid_mask: (N,) Boolean array indicating valid vertices.

    Returns:
        mean_distortion: Scalar mean distance distortion (relative error).
    """
    # 1. Get vertices for each face
    tri_3d = V[F]
    tri_uv = uv[F]

    # 2. Compute edge vectors
    e0_3d = tri_3d[:, 1] - tri_3d[:, 0]
    e1_3d = tri_3d[:, 2] - tri_3d[:, 1]
    e2_3d = tri_3d[:, 0] - tri_3d[:, 2]

    e0_uv = tri_uv[:, 1] - tri_uv[:, 0]
    e1_uv = tri_uv[:, 2] - tri_uv[:, 1]
    e2_uv = tri_uv[:, 0] - tri_uv[:, 2]

    # 3. Compute lengths
    len0_3d = np.linalg.norm(e0_3d, axis=1)
    len1_3d = np.linalg.norm(e1_3d, axis=1)
    len2_3d = np.linalg.norm(e2_3d, axis=1)

    len0_uv = np.linalg.norm(e0_uv, axis=1)
    len1_uv = np.linalg.norm(e1_uv, axis=1)
    len2_uv = np.linalg.norm(e2_uv, axis=1)

    # 4. Filter Invalid Triangles (Cut Locus / Degenerate)
    # Avoid division by zero
    eps = 1e-8
    ratio0 = len0_uv / (len0_3d + eps)
    ratio1 = len1_uv / (len1_3d + eps)
    ratio2 = len2_uv / (len2_3d + eps)

    # Heuristic: if any edge expands more than 5x, it's likely a cut/tear
    threshold_ratio = 5.0
    mask_valid = (ratio0 < threshold_ratio) & (ratio1 < threshold_ratio) & (ratio2 < threshold_ratio)

    # Also filter degenerate 3D triangles
    mask_valid &= (len0_3d > eps) & (len1_3d > eps) & (len2_3d > eps)

    # Filter degenerate UV triangles (if any)
    mask_valid &= (len0_uv > eps) & (len1_uv > eps) & (len2_uv > eps)

    # 5. Filter by Geodesic Radius (if mask provided)
    if valid_mask is not None:
        face_valid_mask = valid_mask[F[:, 0]] & valid_mask[F[:, 1]] & valid_mask[F[:, 2]]
        mask_valid &= face_valid_mask

    if np.sum(mask_valid) == 0:
        return 0.0

    # Apply mask to lengths
    l0_3d = len0_3d[mask_valid]
    l1_3d = len1_3d[mask_valid]
    l2_3d = len2_3d[mask_valid]

    l0_uv = len0_uv[mask_valid]
    l1_uv = len1_uv[mask_valid]
    l2_uv = len2_uv[mask_valid]

    # 6. Compute Distortion
    # Metric: | L_uv / L_3d - 1 |
    dist0 = np.abs(l0_uv / l0_3d - 1.0)
    dist1 = np.abs(l1_uv / l1_3d - 1.0)
    dist2 = np.abs(l2_uv / l2_3d - 1.0)

    # Concatenate all edges
    all_dists = np.concatenate([dist0, dist1, dist2])

    mean_distortion = np.mean(all_dists)

    return mean_distortion

def compute_log_map_metrics(uv_gt, uv_pred, allow_translation=False):
    """
    Computes decomposed metrics for Log Map evaluation.

    Args:
        uv_gt: (N, 2) Ground Truth UV coordinates
        uv_pred: (N, 2) Predicted UV coordinates
        allow_translation: bool, default False.

    Returns:
        dict containing:
        - "l2_mean": Mean L2 error (Euclidean distance)
        - "geo_l1": Mean Geodesic L1 error (Radial difference)
        - "ang_l1": Mean Angular L1 error (in degrees)
    """
    # 1. Align Prediction to GT (Rotation only by default)
    uv_pred_aligned, _, _ = align_uv_procrustes(uv_pred, uv_gt, allow_translation=allow_translation)

    # 2. Compute L2 Error
    diff_vec = uv_gt - uv_pred_aligned
    l2_errors = np.linalg.norm(diff_vec, axis=1)
    l2_mean = np.mean(l2_errors)

    # 3. Decompose into Polar Coordinates
    # GT
    r_gt = np.linalg.norm(uv_gt, axis=1)
    theta_gt = np.arctan2(uv_gt[:, 1], uv_gt[:, 0])

    # Pred (Aligned)
    r_pred = np.linalg.norm(uv_pred_aligned, axis=1)
    theta_pred = np.arctan2(uv_pred_aligned[:, 1], uv_pred_aligned[:, 0])

    # 4. Geodesic Error (Radial L1)
    # Using relative error might be unstable for small r, so we stick to absolute L1 as requested?
    # User asked for "Geodesic Distance Error", usually |r_pred - r_gt|
    geo_errors = np.abs(r_gt - r_pred)
    geo_l1 = np.mean(geo_errors)

    # 5. Angular Error (Angular L1)
    # Care with periodicity: min(|a-b|, 2pi-|a-b|)
    ang_diff = np.abs(theta_gt - theta_pred)
    ang_diff = np.minimum(ang_diff, 2 * np.pi - ang_diff)
    ang_l1_rad = np.mean(ang_diff)
    ang_l1_deg = np.degrees(ang_l1_rad)

    return {
        "l2_mean": l2_mean,
        "geo_l1": geo_l1,
        "ang_l1": ang_l1_deg
    }

def main():
    print("Testing UV Alignment...")

    # Generate synthetic data
    np.random.seed(42)
    N = 10
    uv_orig = np.random.rand(N, 2)

    # Create target transform: Rotate 45 deg + Translate
    theta = np.radians(45)
    c, s = np.cos(theta), np.sin(theta)
    R_gt = np.array([[c, -s], [s, c]])
    t_gt = np.array([0.5, -0.2])

    # Apply transform: x_new = R @ x + t
    # For (N, 2) array: X_new = X @ R.T + t
    uv_target = uv_orig @ R_gt.T + t_gt

    # Add small noise
    uv_target += np.random.normal(0, 1e-5, uv_target.shape)

    # Run alignment
    uv_aligned, R_est, t_est = align_uv_procrustes(uv_orig, uv_target)

    # Verify
    err = np.linalg.norm(uv_aligned - uv_target)
    print(f"Total reconstruction error: {err:.6e}")

    print("\nGround Truth R:")
    print(R_gt)
    print("\nEstimated R:")
    print(R_est)

    print("\nGround Truth t:")
    print(t_gt)
    print("\nEstimated t:")
    print(t_est)

    # Test Reflection Handling
    print("\n--- Testing Reflection Handling ---")
    # Create a reflected target (flip x)
    uv_reflected = uv_orig.copy()
    uv_reflected[:, 0] *= -1

    # Try aligning without allowing reflection (should fail to match perfectly but preserve orientation)
    uv_aligned_strict, R_strict, _ = align_uv_procrustes(uv_orig, uv_reflected, allow_reflection=False)
    det_strict = np.linalg.det(R_strict)
    print(f"Strict Alignment Det(R): {det_strict:.2f} (Should be 1.0)")

    # Try aligning with reflection allowed
    uv_aligned_relax, R_relax, _ = align_uv_procrustes(uv_orig, uv_reflected, allow_reflection=True)
    det_relax = np.linalg.det(R_relax)
    print(f"Relaxed Alignment Det(R): {det_relax:.2f} (Should be -1.0)")
    print(f"Relaxed Error: {np.linalg.norm(uv_aligned_relax - uv_reflected):.6e}")

if __name__ == "__main__":
    main()
