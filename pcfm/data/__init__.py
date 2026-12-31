from pcfm.data.shapes import DEFAULT_SHAPES, SHAPES, ShapeSampler, aug_kwargs  # noqa: F401
from pcfm.data.shapenet import DEFAULT_CATEGORIES, SYNSETS, ShapeNetSampler  # noqa: F401


def build_sampler(a, device, names=None):
    """Sampler for a run from its argparse namespace / checkpoint args dict `a` (old checkpoints have no 'dataset': toy shapes).
    `names` = class names stored in the checkpoint (keeps the class order of the training run)."""
    a = a if isinstance(a, dict) else vars(a)
    if a.get("dataset", "shapes") == "shapenet":
        return ShapeNetSampler(a["data_root"], names or a["categories"], a["n_points"], device,
                               norm=a.get("norm", "unit_ball"), stats=a.get("norm_stats"), eval_split=a.get("eval_split", "val"))
    return ShapeSampler(names or a["shapes"], a["n_points"], a["mode"], device)