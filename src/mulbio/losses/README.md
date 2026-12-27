# `mulbio.losses`

Loss functions for coupled multimodal JEPA training (`im`, `ehr_tab`, `note`, `gen`).

## Terms in `losses.py`

| Term | Role | Masking / Guard |
| :--- | :--- | :--- |
| `temp` | Intra-modal rollout supervision against stop-gradient EMA target at `t2` | Masked by `mask_t2[m]` |
| `xmod` | Cross-modal prediction (`src -> dst`) with optional `pair_weights` | Masked by `mask_t1[src] * mask_t2[dst]` |
| `align` | Symmetric InfoNCE across co-occurring modalities at `t1` | Requires `>= 2` paired samples |
| `var_reg` / `cov_reg` | VICReg variance floor and off-diagonal covariance penalty | Per modality on observed `t1` rows |
| `prior` | Smooth-L1 supervision for age-conditioned prior rollouts | Masked by `mask_t2[m]` |

## Usage

```python
from mulbio.losses.losses import JointJEPALoss, LossWeights

criterion = JointJEPALoss(
    weights=LossWeights(temp=1.0, xmod=0.5, align=0.25, var_reg=1.0, cov_reg=0.04, prior=0.25),
    pair_weights={("ehr_tab", "im"): 1.0, ("im", "ehr_tab"): 0.5},
)
out = criterion(
    z_pred_temp={"im": z_im_hat},
    z_target_t2={"im": z_im_ema},
    mask_t2={"im": m_im},
)
out["total"].backward()
