import numpy as np
import os
import argparse
import torch
from tqdm import tqdm
from multiprocessing import Pool


def clean_ambiguous_data_torch_batch(A_batch, B_batch, k=5, dist_threshold=None, device='cpu'):
    """
    Batch version of clean_ambiguous_data_torch.

    Args:
        A_batch: (B, N, 3) tensor
        B_batch: (B, N, 3) tensor
        k: int
        dist_threshold: float
        device: 'cpu' or 'cuda'

    Returns:
        mask_batch: (B, N) boolean tensor
    """
    # Move to device
    if torch.cuda.is_available() and device == 'cuda':
        dev = torch.device('cuda')
    else:
        dev = torch.device('cpu')

    A = A_batch.to(dev).float()
    B = B_batch.to(dev).float()

    batch_size, num_points, _ = A.shape

    # 1. Compute distance matrix in B-space: (B, N, N)
    # This might be large, so we process in mini-batches if B is large
    # However, to keep it simple and since we use multiprocessing for files,
    # we can process all N points for a single mesh (typically N=600, M=400-1000) at once if memory allows.
    # 600 * 1000 * 1000 * 4 bytes ~= 2.4 GB. This is acceptable for CPU or mid-range GPU.
    # If OOM occurs, we should iterate over B dimension.

    # Let's use a safe mini-batch size for the 'B' dimension (number of src points)
    # to avoid OOM on GPU if N is very large.
    mini_batch_size = 64 # Process 64 src points at a time

    all_masks = []

    with torch.no_grad():
        for i in range(0, batch_size, mini_batch_size):
            end = min(i + mini_batch_size, batch_size)

            # (b, M, 3)
            sub_B = B[i:end]
            sub_A = A[i:end]

            # 1. Distances in B-space: (b, M, M)
            dists_b = torch.cdist(sub_B, sub_B)

            # 2. Find k+1 nearest neighbors (including self)
            # indices: (b, M, k+1)
            _, indices = dists_b.topk(k + 1, dim=2, largest=False)

            # 3. Remove self (first column) -> (b, M, k)
            neighbor_indices = indices[:, :, 1:]

            # 4. Gather neighbors in A-space
            # sub_A: (b, M, 3)
            # We need to gather from sub_A using neighbor_indices.
            # neighbor_indices values are in [0, M-1].
            # We want result: (b, M, k, 3)

            # Expand sub_A for gathering: (b, 1, M, 3) -> broadcast to (b, M, M, 3) is too big.
            # Use gather or advanced indexing.
            # For batch gathering:
            # batch_idx: (b, M, k)
            batch_idx = torch.arange(sub_B.shape[0], device=dev).view(-1, 1, 1).expand_as(neighbor_indices)

            # A_neighbors: (b, M, k, 3)
            A_neighbors = sub_A[batch_idx, neighbor_indices, :]

            # A_self: (b, M, 1, 3)
            A_self = sub_A.unsqueeze(2)

            # 5. Distances in A-space: (b, M, k)
            dists_in_A = torch.norm(A_neighbors - A_self, dim=3)

            # 6. Max divergence: (b, M)
            max_divergences, _ = dists_in_A.max(dim=2)

            if dist_threshold is not None:
                mask = max_divergences < dist_threshold
                all_masks.append(mask)
            else:
                # If no threshold, we can't really return a mask.
                # This function assumes threshold is provided for batch mode.
                # For visualization, one should use the single sample function.
                pass

    if not all_masks:
        return None

    return torch.cat(all_masks, dim=0).cpu() # (B, N)


def process_single_file(args_tuple):
    """
    Worker function for multiprocessing.
    """
    mesh_file, input_dir, output_dir, dist_threshold, device = args_tuple

    try:
        file_path = os.path.join(input_dir, mesh_file)
        data = torch.load(file_path, weights_only=True, map_location="cpu")

        # data['exp_log_data']['pos']: (N, M, 3)
        # data['exp_log_data']['vec']: (N, M, 3)

        pos = data['exp_log_data']['pos']
        vec = data['exp_log_data']['vec']

        # Ensure tensor
        if not isinstance(pos, torch.Tensor):
            pos = torch.tensor(pos)
        if not isinstance(vec, torch.Tensor):
            vec = torch.tensor(vec)

        # Check shapes
        # If shape is (N*M, 3) or similar flattened, we need to reshape or handle it.
        # Based on previous code, it seems it's stored as (N, M, 3) in 'pos' and 'vec'
        # BUT the previous code had a loop:
        # for i in range(data['exp_log_data']['pos'].shape[0]):
        #    a_data = data['exp_log_data']['vec'][i].reshape(-1, 3)
        # This implies pos might be (N, M, 3) OR (N, ...).
        # Let's assume (N, M, 3) based on explog_data_gen.py

        if pos.dim() == 2:
            # Fallback if somehow it's (N*M, 3) but we lost the structure?
            # No, the original code accessed [i], so it must be 3D or list of 2D.
            # If it's a list of tensors, stack them.
            pass

        # Batch processing
        # mask_batch: (N, M)
        mask_batch = clean_ambiguous_data_torch_batch(vec, pos, dist_threshold=dist_threshold, device=device)

        # Save mask
        data['exp_log_data']['mask'] = mask_batch

        output_path = os.path.join(output_dir, mesh_file)
        torch.save(data, output_path)
        return None
    except Exception as e:
        return f"Error processing {mesh_file}: {str(e)}"

def main():
    parser = argparse.ArgumentParser(description="Filter and clean PT data files (Fast Version)")

    parser.add_argument('--input_mesh_dir', type=str, default='data/train_data_not_filtered',
                        help='Input directory')

    parser.add_argument('--output_data_dir', type=str, default='data/train_data',
                        help='Output directory')

    parser.add_argument('--dist_threshold', type=float, default=0.5,
                        help='Distance threshold')

    parser.add_argument('--num_processes', type=int, default=1,
                        help='Number of processes')

    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu or cuda). For multiprocessing, cpu is often safer/faster due to data transfer overhead.')

    args = parser.parse_args()

    if not os.path.exists(args.output_data_dir):
        os.makedirs(args.output_data_dir, exist_ok=True)

    mesh_files = [f for f in os.listdir(args.input_mesh_dir) if f.endswith('.pt')]
    print(f"Found {len(mesh_files)} files.")
    print(f"Using {args.num_processes} processes on {args.device}.")

    # Prepare tasks
    tasks = [(f, args.input_mesh_dir, args.output_data_dir, args.dist_threshold, args.device) for f in mesh_files]

    if args.num_processes == 1:
        results = list(tqdm(map(process_single_file, tasks), total=len(tasks)))
    else:
        with Pool(processes=args.num_processes) as pool:
            results = list(tqdm(pool.imap_unordered(process_single_file, tasks), total=len(tasks)))


    # Check errors
    errors = [r for r in results if r is not None]
    if errors:
        print(f"Encountered {len(errors)} errors:")
        for e in errors[:10]:
            print(e)
        raise RuntimeError(f"{len(errors)} files failed")

if __name__ == "__main__":
    main()
