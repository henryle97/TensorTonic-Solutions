import numpy as np

def pad_sequences(seqs, pad_value=0, max_len=None):
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    seqs = list(seqs)
    N = len(seqs)
    L_arr = [len(seq) for seq in seqs]
    if not max_len:
        max_len = max(L_arr)
    batch = np.full((N, max_len), pad_value)
    for i, seq in enumerate(seqs):
        trunc_len = min(L_arr[i], max_len)
        batch[i, :trunc_len] = seq[:trunc_len]
    return batch 