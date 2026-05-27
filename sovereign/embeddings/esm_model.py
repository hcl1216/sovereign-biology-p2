"""
ESM-2 protein language model loading and inference.
Wraps Meta's fair-esm library.
"""

import torch
import esm
from sovereign.utils.config import ESM_DEFAULT_MODEL


def load_esm(model_name: str = ESM_DEFAULT_MODEL):
    """
    Load an ESM-2 model.

    Args:
        model_name: model identifier, e.g. 'esm2_t12_35M_UR50D',
                    'esm2_t33_650M_UR50D', 'esm2_t6_8M_UR50D'

    Returns:
        (model, alphabet, batch_converter, device)
    """
    model, alphabet = getattr(esm.pretrained, model_name)()
    batch_converter = alphabet.get_batch_converter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print(f"  ESM-2 model: {model_name}")
    print(f"  Device: {device}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    return model, alphabet, batch_converter, device
