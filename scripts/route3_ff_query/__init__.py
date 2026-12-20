"""Experiments in feed-forward, camera-local refocusing.

Entry points are modules under this package. Use the repository root and
scripts on PYTHONPATH. Check GPU usage before selecting a CUDA device.

- infer accepts raw clips or existing input-side predictions. Its three
  local engines and the external ATB adapter have different input contracts.
- replay loads local Gaussian snapshots without a neural predictor. The
  natural_lens and pupil_lab viewers use these snapshots at multiple settings.
- inputs, depth, prepare, train, joint and static handle optical supervision
  and repeated-seed validation within the B training partition.
- exposure and transfer handle moving silhouettes. Planes, stack_train and
  project implement the separate, supplied-disparity proxy.
- pupil_capture, pupil_eval and pupil_scores check light from opposite parts of the pupil.
- occlusion_b, occlusion_motion, occlusion_scores and occlusion_review evaluate the Query switch.
- auto_matched, davis_matched, paired_start and aperture_chart compare a
  common control, startup costs and effective strength across renderers.
- metrics, davis_score, retrieval, stats, records and review run after prediction.

Large videos, source banks, weights and all per-frame results stay under the
local outputs directory. Dataset splits and frozen sensors come from the
previous optical and motion stages. No command downloads weights.
"""
