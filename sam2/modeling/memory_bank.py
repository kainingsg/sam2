from typing import Dict, Optional, Tuple, List

import torch

from sam2.modeling.sam2_utils import select_closest_cond_frames


class TemporalMemoryBank:
    """
    A lightweight temporal memory bank to store conditioning and non-conditioning
    frame outputs and to select memory entries for a given frame according to the
    same temporal rules used in SAM2.

    Stored entries should follow the convention used by SAM2:
      - Each entry is a dict with keys:
          - "maskmem_features": torch.Tensor of shape [B, C, H, W]
          - "maskmem_pos_enc":  List[torch.Tensor] (FPN levels), each [B, C, H, W]
          - Optional: "obj_ptr": torch.Tensor pointer(s) of shape [B, C]

    Typical usage:
      1) Add/update entries via `set_cond_output` and `set_non_cond_output`.
      2) Call `select_for_frame(...)` to obtain selected cond and non-cond entries
         as a list of (t_pos, entry) pairs.
      3) Optionally call `build_memory_tensors(...)` to convert these entries into
         concatenated memory and positional encodings for cross-attention.
    """

    def __init__(self) -> None:
        self.cond_frame_outputs: Dict[int, Dict[str, torch.Tensor]] = {}
        self.non_cond_frame_outputs: Dict[int, Dict[str, torch.Tensor]] = {}

    # ---- CRUD APIs ----
    def clear(self) -> None:
        self.cond_frame_outputs.clear()
        self.non_cond_frame_outputs.clear()

    def set_cond_output(self, frame_idx: int, entry: Dict[str, torch.Tensor]) -> None:
        self.cond_frame_outputs[frame_idx] = entry

    def set_non_cond_output(self, frame_idx: int, entry: Dict[str, torch.Tensor]) -> None:
        self.non_cond_frame_outputs[frame_idx] = entry

    def remove_frame(self, frame_idx: int) -> None:
        self.cond_frame_outputs.pop(frame_idx, None)
        self.non_cond_frame_outputs.pop(frame_idx, None)

    # ---- Selection ----
    def select_for_frame(
        self,
        frame_idx: int,
        *,
        max_cond_frames_in_attn: int,
        num_maskmem: int,
        stride: int,
        track_in_reverse: bool = False,
    ) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]], List[Tuple[int, Optional[Dict[str, torch.Tensor]]]]]:
        """
        Select memory entries for the given `frame_idx`.

        Returns:
          - selected_cond_outputs: dict of selected cond entries {t: entry}
          - unselected_cond_outputs: dict of remaining cond entries {t: entry}
          - t_pos_and_prevs: list of (t_pos, entry) including
              * (0, entry) for each selected conditioning frame
              * (t_pos in 1..num_maskmem-1, entry or None) for non-conditioning frames
                selected according to `stride` and `track_in_reverse`.
        """
        cond_outputs = self.cond_frame_outputs
        selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
            frame_idx, cond_outputs, max_cond_frames_in_attn
        )

        # t_pos=0 for conditioning frames
        t_pos_and_prevs: List[Tuple[int, Optional[Dict[str, torch.Tensor]]]] = [
            (0, out) for out in selected_cond_outputs.values()
        ]

        # Add last (num_maskmem - 1) frames before (or after, if reversed) current frame for non-conditioning memory
        for t_pos in range(1, num_maskmem):
            t_rel = num_maskmem - t_pos  # how many frames away from the current frame

            if t_rel == 1:
                prev_frame_idx = (frame_idx - t_rel) if not track_in_reverse else (frame_idx + t_rel)
            else:
                if not track_in_reverse:
                    # nearest among every stride-th frames before this frame, then step further
                    prev_frame_idx = ((frame_idx - 2) // stride) * stride
                    prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                else:
                    # nearest among every stride-th frames after this frame, then step further
                    prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                    prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride

            out = self.non_cond_frame_outputs.get(prev_frame_idx, None)
            if out is None:
                # fallback to unselected conditioning frame of the same index, if exists
                out = unselected_cond_outputs.get(prev_frame_idx, None)

            t_pos_and_prevs.append((t_pos, out))

        return selected_cond_outputs, unselected_cond_outputs, t_pos_and_prevs

    # ---- Builders for cross-attention inputs ----
    @staticmethod
    def build_memory_tensors(
        t_pos_and_prevs: List[Tuple[int, Optional[Dict[str, torch.Tensor]]]],
        *,
        num_maskmem: int,
        maskmem_tpos_enc: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert selected memory entries into concatenated memory K/V and positional encodings for cross-attention.

        Args:
          - t_pos_and_prevs: list of (t_pos, entry) from `select_for_frame`
          - num_maskmem: total memory slots configured in the model
          - maskmem_tpos_enc: temporal positional encodings tensor with shape [num_maskmem, 1, 1, D]
          - device: optional device to move features/encodings to

        Returns:
          - memory: Tensor [seq_len, B, D]
          - memory_pos: Tensor [seq_len, B, D]
        """
        to_cat_memory: List[torch.Tensor] = []
        to_cat_memory_pos_embed: List[torch.Tensor] = []

        for t_pos, prev in t_pos_and_prevs:
            if prev is None:
                continue

            feats = prev["maskmem_features"]  # [B, C, H, W]
            if device is not None:
                feats = feats.to(device, non_blocking=True)
            feats = feats.flatten(2).permute(2, 0, 1)  # -> [HW, B, C]
            to_cat_memory.append(feats)

            pos_enc = prev["maskmem_pos_enc"][-1]  # [B, C, H, W]
            if device is not None:
                pos_enc = pos_enc.to(device, non_blocking=True)
            pos_enc = pos_enc.flatten(2).permute(2, 0, 1)  # -> [HW, B, C]

            # Temporal positional encoding
            tpos_idx = num_maskmem - t_pos - 1
            pos_enc = pos_enc + maskmem_tpos_enc[tpos_idx]
            to_cat_memory_pos_embed.append(pos_enc)

        if len(to_cat_memory) == 0:
            # Return empty tensors if nothing is selected; caller should handle this case
            return (
                torch.empty(0),
                torch.empty(0),
            )

        memory = torch.cat(to_cat_memory, dim=0)
        memory_pos = torch.cat(to_cat_memory_pos_embed, dim=0)
        return memory, memory_pos