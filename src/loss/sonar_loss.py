import torch
import torch.nn.functional as F

from . import regist_loss


@regist_loss
class supervised_L1:
    """
    Supervised L1 against clean ground-truth (diffusion model outputs).

    When training with SonarMixed, each batch contains a mixture of real
    (no clean GT) and synthetic (has clean GT) samples. The ``has_clean``
    boolean tensor masks the loss to only the synthetic subset.
    If ``has_clean`` is absent (e.g. pure SonarSynthetic), all samples are used.
    """
    def __call__(self, input_data, model_output, data, module):
        output = model_output['recon']
        has_clean = data.get('has_clean', None)

        if has_clean is None:
            # Pure supervised dataset – use all samples
            return F.l1_loss(output, data['clean'])

        mask = has_clean.bool()
        if not mask.any():
            # Batch contains only real samples; skip supervised term
            return torch.zeros(1, device=output.device).squeeze()

        return F.l1_loss(output[mask], data['clean'][mask])


@regist_loss
class log_L1:
    """
    Log-domain L1 for speckle.

    Operates on tensors already in [0, 255]: applies log1p after normalising
    to [0, 1] to emphasise relative differences at low intensities where
    speckle SNR is worst.

    Uses ``data['noisy']`` as target – always correct for both real samples
    (noisy = real_noisy) and synthetic samples (noisy = syn_noisy).
    """
    def __call__(self, input_data, model_output, data, module):
        output = model_output['recon']
        target = data['noisy']          # set by SonarMixed / DenoiseDataSet

        log_out    = torch.log1p(output / 255.0)
        log_target = torch.log1p(target / 255.0)
        return F.l1_loss(log_out, log_target)
