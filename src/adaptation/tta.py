"""Episodic label-free test-time adaptation (entropy + prompt consistency)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.models.adapters import SafeMedSAMModel
from src.preprocessing.nifti_utils import perturb_bounding_box


def binary_entropy_loss(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute mean binary Shannon entropy over sigmoid probabilities."""
    probs = torch.sigmoid(logits).clamp(min=eps, max=1.0 - eps)
    entropy = -(probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs))
    return entropy.mean()


def prompt_consistency_loss(
    base_probs: torch.Tensor,
    perturbed_probs_list: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute label-free L2 consistency loss across valid box prompt perturbations."""
    if not perturbed_probs_list:
        return torch.zeros((), device=base_probs.device, dtype=base_probs.dtype)
    losses = [F.mse_loss(p_pert, base_probs) for p_pert in perturbed_probs_list]
    return torch.stack(losses).mean()


def generate_label_free_perturbed_boxes(
    box_1024: Sequence[float],
    num_perturbations: int = 2,
    max_shift_frac: float = 0.05,
    max_scale_frac: float = 0.05,
    seed: int = 42,
) -> List[Tuple[int, int, int, int]]:
    """Generate valid perturbed boxes in 1024x1024 space without any target labels."""
    rng = np.random.default_rng(seed)
    return [
        perturb_bounding_box(
            box_1024,
            image_hw=(1024, 1024),
            max_shift_frac=max_shift_frac,
            max_scale_frac=max_scale_frac,
            rng=rng,
        )
        for _ in range(num_perturbations)
    ]


@dataclass
class TTAConfig:
    """Configuration for episodic label-free test-time adaptation."""

    num_steps: int = 3
    lr: float = 5e-4
    weight_decay: float = 0.0
    lambda_entropy: float = 1.0
    lambda_consistency: float = 1.0
    num_box_perturbations: int = 2
    max_shift_frac: float = 0.05
    max_scale_frac: float = 0.05
    max_grad_norm: float = 1.0
    episodic: bool = True
    seed: int = 42


class EpisodicTTAAdapter:
    """Adapter-only label-free TTA engine with exact state snapshotting and rollback.

    Target ground-truth labels are strictly excluded from every method in this class.
    """

    def __init__(self, model: SafeMedSAMModel, config: TTAConfig) -> None:
        self.model = model
        self.config = config
        self.device = next(model.adapter.parameters()).device

        trainable = [p for p in self.model.adapter.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("Adapter has no trainable parameters for TTA.")
        self.optimizer = torch.optim.AdamW(
            trainable, lr=config.lr, weight_decay=config.weight_decay
        )
        self._source_adapter_snapshot = self.model.snapshot_adapter_state()
        self._source_optimizer_snapshot = copy.deepcopy(self.optimizer.state_dict())

    def reset_to_source(self) -> None:
        """Restore both adapter parameters and optimizer state to source-trained state."""
        self.model.restore_adapter_state(self._source_adapter_snapshot)
        self.optimizer.load_state_dict(copy.deepcopy(self._source_optimizer_snapshot))

    def snapshot_current_state(self) -> Dict[str, Any]:
        """Snapshot current adapter weights and optimizer state."""
        return {
            "adapter": self.model.snapshot_adapter_state(),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
        }

    def restore_state(self, snapshot: Dict[str, Any]) -> None:
        """Restore exact adapter weights and optimizer state from snapshot."""
        self.model.restore_adapter_state(snapshot["adapter"])
        self.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))

    @staticmethod
    def _adapter_l2_drift(
        pre_snapshot: Dict[str, torch.Tensor],
        post_snapshot: Dict[str, torch.Tensor],
    ) -> float:
        sq_sum = 0.0
        for k, v0 in pre_snapshot.items():
            diff = post_snapshot[k].float() - v0.float()
            sq_sum += float(torch.sum(diff * diff).item())
        return float(np.sqrt(sq_sum))

    def adapt_case(
        self,
        image_embedding: torch.Tensor,
        box_1024: Sequence[float] | torch.Tensor,
        output_size: Tuple[int, int],
        case_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run episodic label-free TTA on a single case without touching any target labels."""
        if self.config.episodic:
            self.reset_to_source()

        emb = image_embedding.to(self.device)
        if emb.ndim == 3:
            emb = emb.unsqueeze(0)

        box_np = (
            box_1024.detach().cpu().numpy().reshape(-1).tolist()
            if isinstance(box_1024, torch.Tensor)
            else list(box_1024)
        )
        base_box_t = torch.tensor([box_np], dtype=torch.float32, device=self.device)

        pert_boxes = generate_label_free_perturbed_boxes(
            box_np,
            num_perturbations=self.config.num_box_perturbations,
            max_shift_frac=self.config.max_shift_frac,
            max_scale_frac=self.config.max_scale_frac,
            seed=self.config.seed if case_seed is None else case_seed,
        )
        pert_box_tensors = [
            torch.tensor([list(pb)], dtype=torch.float32, device=self.device)
            for pb in pert_boxes
        ]

        # 1. Pre-adaptation prediction & snapshot
        self.model.eval()
        with torch.no_grad():
            pre_out = self.model.forward_from_embeddings(
                emb, base_box_t, output_size=output_size
            )
            pre_probs = torch.sigmoid(pre_out["logits"]).squeeze().detach().cpu().numpy()
            pre_entropy = float(binary_entropy_loss(pre_out["logits"]).item())

        pre_snapshot = self.snapshot_current_state()

        # 2. Label-free TTA steps (adapter-only updates)
        self.model.train(True)
        loss_history: List[Dict[str, float]] = []
        numerical_instability = False

        for step in range(self.config.num_steps):
            self.optimizer.zero_grad(set_to_none=True)
            out_base = self.model.forward_from_embeddings(
                emb, base_box_t, output_size=output_size
            )
            base_logits = out_base["logits"]
            base_probs = torch.sigmoid(base_logits)

            l_ent = binary_entropy_loss(base_logits)

            pert_probs_list = []
            for pb_t in pert_box_tensors:
                out_p = self.model.forward_from_embeddings(
                    emb, pb_t, output_size=output_size
                )
                pert_probs_list.append(torch.sigmoid(out_p["logits"]))

            l_cons = prompt_consistency_loss(base_probs, pert_probs_list)
            total_loss = (
                self.config.lambda_entropy * l_ent
                + self.config.lambda_consistency * l_cons
            )

            if not (torch.isfinite(total_loss) and torch.isfinite(base_logits).all()):
                numerical_instability = True
                break

            total_loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.adapter.parameters(), self.config.max_grad_norm
                )
            self.optimizer.step()

            loss_history.append(
                {
                    "step": step + 1,
                    "total_loss": float(total_loss.item()),
                    "entropy_loss": float(l_ent.item()),
                    "consistency_loss": float(l_cons.item()),
                }
            )

        # 3. Post-adaptation prediction & label-free safety indicators
        self.model.eval()
        with torch.no_grad():
            post_out = self.model.forward_from_embeddings(
                emb, base_box_t, output_size=output_size
            )
            post_logits = post_out["logits"]
            is_finite = bool(torch.isfinite(post_logits).all().item()) and not numerical_instability
            if is_finite:
                post_probs_t = torch.sigmoid(post_logits)
                post_entropy = float(binary_entropy_loss(post_logits).item())
                post_pert_probs = [
                    torch.sigmoid(
                        self.model.forward_from_embeddings(
                            emb, pb_t, output_size=output_size
                        )["logits"]
                    )
                    for pb_t in pert_box_tensors
                ]
                post_cons_l2 = float(
                    prompt_consistency_loss(post_probs_t, post_pert_probs).item()
                )
                post_probs = post_probs_t.squeeze().detach().cpu().numpy()
            else:
                post_entropy = float("nan")
                post_cons_l2 = float("nan")
                post_probs = pre_probs.copy()

        post_snapshot = self.snapshot_current_state()
        drift = self._adapter_l2_drift(pre_snapshot["adapter"], post_snapshot["adapter"])

        return {
            "pre_probs": pre_probs,
            "post_probs": post_probs,
            "pre_mask": (pre_probs > 0.5).astype(np.uint8),
            "post_mask": (post_probs > 0.5).astype(np.uint8),
            "pre_entropy": pre_entropy,
            "post_entropy": post_entropy,
            "post_prompt_consistency_l2": post_cons_l2,
            "adapter_l2_drift": drift,
            "is_finite": is_finite,
            "loss_history": loss_history,
            "pre_snapshot": pre_snapshot,
        }
