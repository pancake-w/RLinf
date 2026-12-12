# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Any


def parse_global_step_from_checkpoint_path(
    checkpoint_path: str | os.PathLike[str],
) -> int:
    """Extract the global step from a checkpoint directory path.

    Args:
        checkpoint_path: Path ending in a ``global_step_<step>`` directory.

    Returns:
        The non-negative global step encoded in the directory name.

    Raises:
        ValueError: If the final directory is not named ``global_step_<step>``.
    """
    checkpoint_dir = os.path.basename(os.path.normpath(checkpoint_path))
    match = re.fullmatch(r"global_step_(\d+)", checkpoint_dir)
    if match is None:
        raise ValueError(
            "Checkpoint path must end with a 'global_step_<step>' directory, "
            f"but got {os.fspath(checkpoint_path)!r}."
        )
    return int(match.group(1))


def is_formal_checkpoint_step(step: int, save_interval: int, max_steps: int) -> bool:
    """Return True if ``step`` is a scheduled formal save or final checkpoint boundary."""
    step_i = int(step)
    save_i = int(save_interval)
    max_i = int(max_steps)
    if step_i <= 0:
        return False
    if save_i > 0 and step_i % save_i == 0:
        return True
    if save_i > 0 and max_i > 0 and step_i >= max_i:
        return True
    return False


def preceding_formal_step(step: int, save_interval: int) -> int:
    """Return the latest formal ``save_interval`` boundary strictly before ``step`` (or 0)."""
    step_i = int(step)
    save_i = int(save_interval)
    if save_i <= 0 or step_i <= save_i:
        return 0
    if step_i % save_i == 0:
        return step_i - save_i
    return (step_i // save_i) * save_i


def is_valid_checkpoint_approval(
    data: object, expected_step: int, expected_export_id: str
) -> bool:
    """Validate an ``APPROVED_step_<N>.json`` payload bound to an exact ``export_id``."""
    return (
        isinstance(data, dict)
        and type(data.get("step")) is int
        and data.get("step") == int(expected_step)
        and isinstance(expected_export_id, str)
        and bool(expected_export_id.strip())
        and isinstance(data.get("export_id"), str)
        and data.get("export_id") == expected_export_id
        and data.get("gate_continue_pass") is True
        and data.get("astra_verdict") == "GO"
    )


def validate_dcp_checkpoint(dcp_dir: str | os.PathLike[str]) -> tuple[bool, str]:
    """Verify a PyTorch DCP directory has readable ``.metadata`` and full-extent referenced shards."""
    dcp_path = Path(dcp_dir)
    if not dcp_path.is_dir():
        return False, f"missing dcp_checkpoint directory: {dcp_path}"
    meta_file = dcp_path / ".metadata"
    if not meta_file.is_file() or meta_file.stat().st_size <= 0:
        return False, f"missing or empty DCP .metadata: {meta_file}"
    try:
        from torch.distributed.checkpoint import FileSystemReader

        metadata = FileSystemReader(str(dcp_path)).read_metadata()
    except Exception as exc:
        return False, f"unreadable DCP metadata at {dcp_path}: {exc}"

    storage_data = getattr(metadata, "storage_data", None)
    if not storage_data:
        return False, f"DCP metadata at {dcp_path} references zero storage shards"

    dcp_resolved = dcp_path.resolve()
    required_end_by_rel: dict[str, int] = {}
    for item_id, sd in storage_data.items():
        rel_path = getattr(sd, "relative_path", None)
        offset = getattr(sd, "offset", None)
        length = getattr(sd, "length", None)
        if not isinstance(rel_path, str) or not rel_path:
            return False, f"invalid DCP shard relative_path {rel_path!r} in {dcp_path}"
        if (
            type(offset) is not int
            or type(length) is not int
            or offset < 0
            or length < 0
        ):
            return (
                False,
                f"invalid DCP extent for {item_id!r} in {dcp_path}: offset={offset!r}, length={length!r}",
            )
        end_pos = offset + length
        prev_end = required_end_by_rel.get(rel_path, 0)
        if end_pos > prev_end:
            required_end_by_rel[rel_path] = end_pos

    if not required_end_by_rel:
        return False, f"DCP metadata at {dcp_path} has empty shard path set"
    for rel_path, required_end in sorted(required_end_by_rel.items()):
        shard_path = (dcp_path / rel_path).resolve()
        try:
            shard_path.relative_to(dcp_resolved)
        except ValueError:
            return False, f"DCP shard escapes checkpoint dir: {rel_path!r}"
        if not shard_path.is_file():
            return False, f"missing DCP shard referenced by metadata: {shard_path}"
        shard_size = shard_path.stat().st_size
        if shard_size <= 0:
            return False, f"empty DCP shard referenced by metadata: {shard_path}"
        if required_end <= 0:
            return False, f"DCP metadata has zero byte extent for shard: {shard_path}"
        if shard_size < required_end:
            return (
                False,
                f"truncated DCP shard referenced by metadata: {shard_path} "
                f"(size={shard_size} < required_extent={required_end})",
            )
    return True, "ok"


def read_deploy_export_meta(
    deploy_dir: str | os.PathLike[str],
) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate formal GR00T deployment export files and return parsed sentinel metadata."""
    deploy_path = Path(deploy_dir)
    cfg_path = deploy_path / "config.json"
    idx_path = deploy_path / "model.safetensors.index.json"
    sentinel_path = deploy_path / ".export_complete"
    if not cfg_path.is_file() or cfg_path.stat().st_size <= 0:
        return False, None, f"missing deploy config.json: {cfg_path}"
    if not idx_path.is_file() or idx_path.stat().st_size <= 0:
        return False, None, f"missing deploy model.safetensors.index.json: {idx_path}"
    if not sentinel_path.is_file():
        return False, None, f"missing deploy sentinel: {sentinel_path}"
    try:
        meta = json.loads(sentinel_path.read_text())
    except Exception as exc:
        return False, None, f"unreadable deploy sentinel {sentinel_path}: {exc}"
    if not isinstance(meta, dict):
        return False, None, f"deploy sentinel is not a JSON object: {sentinel_path}"
    export_id = meta.get("export_id")
    if not isinstance(export_id, str) or not export_id.strip():
        return False, None, f"deploy sentinel missing nonempty export_id: {sentinel_path}"
    return True, meta, "ok"


def read_deploy_export_sentinel(
    deploy_dir: str | os.PathLike[str],
) -> tuple[bool, str | None, str]:
    """Validate formal GR00T deployment export files and parse ``export_id``."""
    ok, meta, reason = read_deploy_export_meta(deploy_dir)
    if not ok or meta is None:
        return False, None, reason
    return True, str(meta["export_id"]), "ok"


def parse_recovery_marker(
    actor_dir: str | os.PathLike[str], *, expected_step: int
) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate ``actor/.recovery_complete`` strictly matches ``expected_step`` and mandatory schema."""
    marker_path = Path(actor_dir) / ".recovery_complete"
    if not marker_path.is_file():
        return False, None, f"missing recovery marker: {marker_path}"
    try:
        data = json.loads(marker_path.read_text())
    except Exception as exc:
        return False, None, f"unreadable recovery marker {marker_path}: {exc}"
    if not isinstance(data, dict):
        return False, None, f"recovery marker is not a JSON object: {marker_path}"
    if type(data.get("step")) is not int or data["step"] != int(expected_step):
        return (
            False,
            None,
            f"recovery marker step={data.get('step')!r} does not match directory step {expected_step}",
        )
    if data.get("recovery_only") is not True:
        return (
            False,
            None,
            f"recovery marker recovery_only={data.get('recovery_only')!r} is not True",
        )
    guard_state = data.get("guard_state")
    if not isinstance(guard_state, dict):
        return (
            False,
            None,
            f"recovery marker missing mandatory guard_state object: {marker_path}",
        )
    required_keys = ("block_updates", "block_completions", "block_successes")
    missing_keys = [k for k in required_keys if k not in guard_state]
    if missing_keys:
        return (
            False,
            None,
            f"recovery marker guard_state missing required counter(s) {missing_keys}: {marker_path}",
        )
    upd = guard_state["block_updates"]
    comps = guard_state["block_completions"]
    succs = guard_state["block_successes"]
    if type(upd) is not int or upd < 0:
        return False, None, f"invalid guard_state.block_updates={upd!r}"
    for label, val in (("block_completions", comps), ("block_successes", succs)):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
            or float(val) < 0.0
        ):
            return False, None, f"invalid guard_state.{label}={val!r}"
    return True, data, "ok"


@dataclass(frozen=True)
class CheckpointInspection:
    path: Path
    step: int
    valid: bool
    kind: str  # "formal", "formal_off_interval", "recovery", or "invalid"
    reason: str
    export_id: str | None = None
    recovery_meta: dict[str, Any] | None = None


def _verify_preceding_formal_boundary(
    *,
    step: int,
    expected_parent: int,
    expected_parent_export_id: str | None,
    save_interval: int,
    max_steps: int,
    out_dir: str | os.PathLike[str] | None,
    require_formal_approval: bool,
    checkpoints_root: Path,
) -> tuple[bool, str | None, str]:
    """Verify the preceding formal boundary exists, is valid, matches export_id (if given), and is approved."""
    parent_dir = checkpoints_root / f"global_step_{expected_parent}"
    parent_insp = inspect_checkpoint_dir(
        parent_dir,
        save_interval=save_interval,
        max_steps=max_steps,
        out_dir=out_dir,
        require_formal_approval_for_recovery=False,
        checkpoints_root=checkpoints_root,
    )
    if not parent_insp.valid or parent_insp.kind != "formal" or not parent_insp.export_id:
        return (
            False,
            None,
            f"step {step} requires valid preceding formal checkpoint "
            f"global_step_{expected_parent}, but it is invalid: {parent_insp.reason}",
        )
    if expected_parent_export_id is not None and parent_insp.export_id != expected_parent_export_id:
        return (
            False,
            parent_insp.export_id,
            f"step {step} bound to stale parent_formal_export_id={expected_parent_export_id!r} "
            f"(current global_step_{expected_parent} has export_id={parent_insp.export_id!r})",
        )
    if require_formal_approval:
        if out_dir is None:
            return (
                False,
                parent_insp.export_id,
                "out_dir is required to verify preceding formal approval",
            )
        out_path = Path(out_dir)
        abort_path = out_path / f"ABORT_step_{expected_parent}.json"
        if abort_path.is_file():
            return (
                False,
                parent_insp.export_id,
                f"step {step} blocked by abort marker for preceding formal step "
                f"{expected_parent}: {abort_path}",
            )
        approve_path = out_path / f"APPROVED_step_{expected_parent}.json"
        if not approve_path.is_file():
            return (
                False,
                parent_insp.export_id,
                f"step {step} blocked: missing approval file {approve_path} "
                f"for preceding formal step {expected_parent}",
            )
        try:
            approve_data = json.loads(approve_path.read_text())
        except Exception as exc:
            return (
                False,
                parent_insp.export_id,
                f"unreadable approval file {approve_path}: {exc}",
            )
        if not is_valid_checkpoint_approval(
            approve_data, expected_parent, parent_insp.export_id
        ):
            return (
                False,
                parent_insp.export_id,
                f"step {step} blocked: approval file {approve_path} does not match "
                f"step {expected_parent} export_id={parent_insp.export_id!r}",
            )
    return True, parent_insp.export_id, "ok"


def inspect_checkpoint_dir(
    ckpt_dir: str | os.PathLike[str],
    *,
    save_interval: int,
    max_steps: int,
    out_dir: str | os.PathLike[str] | None = None,
    require_formal_approval_for_recovery: bool = False,
    checkpoints_root: str | os.PathLike[str] | None = None,
) -> CheckpointInspection:
    """Apply identical formal/recovery eligibility rules for auto and explicit resume."""
    ckpt_path = Path(ckpt_dir)
    try:
        step = parse_global_step_from_checkpoint_path(ckpt_path)
    except ValueError as exc:
        return CheckpointInspection(
            path=ckpt_path, step=-1, valid=False, kind="invalid", reason=str(exc)
        )

    actor_dir = ckpt_path / "actor"
    if not actor_dir.is_dir():
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=False,
            kind="invalid",
            reason=f"missing actor dir: {actor_dir}",
        )

    dcp_ok, dcp_reason = validate_dcp_checkpoint(actor_dir / "dcp_checkpoint")
    if not dcp_ok:
        return CheckpointInspection(
            path=ckpt_path, step=step, valid=False, kind="invalid", reason=dcp_reason
        )

    formal_boundary = is_formal_checkpoint_step(step, save_interval, max_steps)
    is_off_interval = save_interval > 0 and (step % save_interval != 0)
    expected_parent = preceding_formal_step(step, save_interval)
    deploy_ok, deploy_meta, deploy_reason = read_deploy_export_meta(
        actor_dir / "deploy_gr00t"
    )
    export_id = str(deploy_meta["export_id"]) if (deploy_ok and deploy_meta) else None
    rec_marker_exists = (actor_dir / ".recovery_complete").is_file()
    ckpt_root_path = (
        Path(checkpoints_root) if checkpoints_root is not None else ckpt_path.parent
    )

    def _validate_off_interval_formal_parent() -> tuple[bool, str]:
        """Enforce preceding-formal lineage for ANY off-interval formal export,
        regardless of hold flag or whether ``step`` currently equals ``max_steps``."""
        if not (is_off_interval and expected_parent > 0):
            return True, "ok"
        off_parent_step = deploy_meta.get("parent_formal_step") if deploy_meta else None
        off_parent_eid = (
            deploy_meta.get("parent_formal_export_id") if deploy_meta else None
        )
        if type(off_parent_step) is not int or off_parent_step != expected_parent:
            return (
                False,
                f"off-interval formal export step {step} parent_formal_step="
                f"{off_parent_step!r} does not match expected preceding formal "
                f"boundary {expected_parent}",
            )
        if not isinstance(off_parent_eid, str) or not off_parent_eid.strip():
            return (
                False,
                f"off-interval formal export step {step} missing "
                f"parent_formal_export_id for preceding formal step {expected_parent}",
            )
        parent_ok, _, parent_reason = _verify_preceding_formal_boundary(
            step=step,
            expected_parent=expected_parent,
            expected_parent_export_id=off_parent_eid,
            save_interval=save_interval,
            max_steps=max_steps,
            out_dir=out_dir,
            require_formal_approval=require_formal_approval_for_recovery,
            checkpoints_root=ckpt_root_path,
        )
        if not parent_ok:
            return False, f"off-interval formal export {parent_reason}"
        return True, "ok"

    if formal_boundary:
        if not deploy_ok:
            return CheckpointInspection(
                path=ckpt_path,
                step=step,
                valid=False,
                kind="invalid",
                reason=f"formal checkpoint step {step} invalid: {deploy_reason}",
            )
        parent_ok, parent_reason = _validate_off_interval_formal_parent()
        if not parent_ok:
            return CheckpointInspection(
                path=ckpt_path,
                step=step,
                valid=False,
                kind="invalid",
                reason=parent_reason,
            )
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=True,
            kind="formal",
            reason="ok",
            export_id=export_id,
        )

    # Non-formal step with a complete deploy_gr00t export and no recovery marker
    # (e.g. an earlier shorter run's final export at step 110 under a 200-step schedule).
    # Enforces preceding-formal lineage independently of hold flag, and requires
    # preceding formal approval when holds are enabled.
    if deploy_ok and not rec_marker_exists:
        parent_ok, parent_reason = _validate_off_interval_formal_parent()
        if not parent_ok:
            return CheckpointInspection(
                path=ckpt_path,
                step=step,
                valid=False,
                kind="invalid",
                reason=parent_reason,
            )
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=True,
            kind="formal_off_interval",
            reason="ok",
            export_id=export_id,
        )

    # Otherwise must satisfy strict recovery checkpoint eligibility.
    rec_ok, rec_meta, rec_reason = parse_recovery_marker(actor_dir, expected_step=step)
    if not rec_ok or rec_meta is None:
        return CheckpointInspection(
            path=ckpt_path, step=step, valid=False, kind="invalid", reason=rec_reason
        )

    parent_step = rec_meta.get("parent_formal_step")
    parent_eid = rec_meta.get("parent_formal_export_id")
    if type(parent_step) is not int or parent_step != expected_parent:
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=False,
            kind="invalid",
            reason=(
                f"recovery step {step} parent_formal_step={parent_step!r} "
                f"does not match expected preceding formal boundary {expected_parent}"
            ),
        )

    if expected_parent == 0:
        if parent_eid is not None:
            return CheckpointInspection(
                path=ckpt_path,
                step=step,
                valid=False,
                kind="invalid",
                reason=(
                    f"recovery step {step} precedes first formal boundary but has "
                    f"unexpected parent_formal_export_id={parent_eid!r}"
                ),
            )
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=True,
            kind="recovery",
            reason="ok",
            recovery_meta=rec_meta,
        )

    if not isinstance(parent_eid, str) or not parent_eid.strip():
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=False,
            kind="invalid",
            reason=(
                f"recovery step {step} missing parent_formal_export_id for "
                f"preceding formal step {expected_parent}"
            ),
        )

    parent_ok, _, parent_reason = _verify_preceding_formal_boundary(
        step=step,
        expected_parent=expected_parent,
        expected_parent_export_id=parent_eid,
        save_interval=save_interval,
        max_steps=max_steps,
        out_dir=out_dir,
        require_formal_approval=require_formal_approval_for_recovery,
        checkpoints_root=ckpt_root_path,
    )
    if not parent_ok:
        return CheckpointInspection(
            path=ckpt_path,
            step=step,
            valid=False,
            kind="invalid",
            reason=f"recovery {parent_reason}",
        )

    return CheckpointInspection(
        path=ckpt_path,
        step=step,
        valid=True,
        kind="recovery",
        reason="ok",
        recovery_meta=rec_meta,
    )


def find_prior_run_evidence(
    checkpoints_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Detect existing-run evidence so corrupted/empty checkpoint trees cannot restart at step 0."""
    evidence: list[str] = []
    root = Path(checkpoints_root)
    if root.exists():
        entries = sorted(p.name for p in root.iterdir()) if root.is_dir() else ["<non-dir>"]
        evidence.append(f"checkpoints_dir_exists({root}, entries={entries[:8]})")
    if out_dir is not None:
        out_path = Path(out_dir)
        if out_path.is_dir():
            train_log = out_path / "train.log"
            if train_log.is_file() and train_log.stat().st_size > 0:
                evidence.append(f"nonempty_train_log({train_log}, bytes={train_log.stat().st_size})")
            for pattern in (
                "APPROVED_step_*.json",
                "AWAITING_APPROVAL_step_*.json",
                "AWAITING_FINAL_AUDIT_step_*.json",
                "ABORT_step_*.json",
            ):
                matches = sorted(p.name for p in out_path.glob(pattern))
                if matches:
                    evidence.append(f"{pattern}={matches[:8]}")
    return evidence


def select_latest_valid_checkpoint(
    checkpoints_root: str | os.PathLike[str],
    *,
    save_interval: int,
    max_steps: int,
    out_dir: str | os.PathLike[str] | None = None,
    require_formal_approval_for_recovery: bool = False,
) -> tuple[CheckpointInspection | None, list[CheckpointInspection], bool]:
    """Select the highest numerical valid checkpoint in ``checkpoints_root``.

    Returns:
        ``(selected, rejected, has_prior_run_evidence)`` where
        ``has_prior_run_evidence`` is True if ``checkpoints_root`` already exists
        (even empty or with malformed entries) or ``out_dir`` has surviving run
        artifacts (nonempty ``train.log`` or approval/await/abort markers).
    """
    prior_evidence = find_prior_run_evidence(checkpoints_root, out_dir=out_dir)
    has_prior = bool(prior_evidence)

    root = Path(checkpoints_root)
    if not root.is_dir():
        return None, [], has_prior

    candidates: list[tuple[int, Path]] = []
    malformed: list[CheckpointInspection] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            malformed.append(
                CheckpointInspection(
                    path=entry,
                    step=-1,
                    valid=False,
                    kind="invalid",
                    reason=f"unexpected non-directory entry in checkpoints dir: {entry.name}",
                )
            )
            continue
        try:
            step = parse_global_step_from_checkpoint_path(entry)
        except ValueError as exc:
            malformed.append(
                CheckpointInspection(
                    path=entry, step=-1, valid=False, kind="invalid", reason=str(exc)
                )
            )
            continue
        candidates.append((step, entry))

    if not candidates:
        return None, malformed, has_prior

    candidates.sort(key=lambda item: item[0], reverse=True)
    rejected: list[CheckpointInspection] = list(malformed)
    for _, cand_path in candidates:
        insp = inspect_checkpoint_dir(
            cand_path,
            save_interval=save_interval,
            max_steps=max_steps,
            out_dir=out_dir,
            require_formal_approval_for_recovery=require_formal_approval_for_recovery,
            checkpoints_root=root,
        )
        if insp.valid:
            return insp, rejected, True
        rejected.append(insp)
    return None, rejected, True
