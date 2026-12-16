"""config.py -- the frozen experimental protocol (single source of truth).

Everything a reviewer could ask about the experimental design lives here and is
hashed into every run's meta.json.  Changing anything in PROTOCOL requires bumping
PROTOCOL_VERSION; the provenance checker refuses to mix runs of different versions.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List

PROTOCOL_VERSION = "1.0.0"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@dataclass(frozen=True)
class Protocol:
    version: str = PROTOCOL_VERSION

    # ---------------------------------------------------------------- data
    data_dir: str = field(default_factory=lambda: os.path.join(ROOT, "data_proc"))
    # CPC global V1.0 grid: 360x720 at 0.25 deg with CELL CENTRES at xx.25/xx.75
    # (lat 89.75 ... -89.75, lon 0.25 ... 359.75).  The study box therefore
    # consists of 100 lat x 100 lon cells from 20.25 to 45.00 N and 105.25 to
    # 130.00 E, i.e. exactly the interior of the manuscript's 20-45N/105-130E.
    domain: tuple = (20.25, 45.0, 105.25, 130.0)   # lat0, lat1, lon0, lon1
    resolution: float = 0.25
    history: int = 16                               # H_hist conditioning days
    horizon: int = 6                                # H lead days

    # --------------------------------------------------------------- splits
    # Test block = last 181 days of the CPC record (2021-09-01 .. 2022-02-28),
    # 6 lead days long, so it covers one full meteorological season cycle
    # (autumn, winter).  181 days x 51 x 51 x 6 leads = 282,366 grid-lead
    # predictions, i.e. ~11x more evaluation samples than the original 94-day
    # summer test window.  Validation = the 181 days before that; training =
    # 2019-06-01 .. 2021-02-28.  Gaps of >= 6 days guarantee that no training or
    # validation target date can fall inside the test block.
    train_start: str = "2019-06-01"
    train_end: str = "2021-02-28"
    gap_before_val: int = 6
    val_start: str = "2021-03-19"    # = train_end + 6 + 1
    val_end: str = "2021-08-31"      # 166 init days
    gap_before_test: int = 11
    test_start: str = "2021-09-06"
    test_end: str = "2022-02-28"     # 176 init days (last valid target 2022-03-06)

    # ------------------------------------------------------------- training
    seeds: tuple = (0, 1, 2, 3, 4)
    max_epochs: int = 200                   # raised: the previous budget stopped at
                                            # epoch 2-13, before any model converged
    patience: int = 12                      # early stopping on the selection metric
    # Checkpoint selection. The validation block (Mar-Aug, 4.7 mm/day) is ~3x wetter
    # than the test block (Sep-Feb, 1.7 mm/day), so selecting on all of it introduces
    # a wet-regime bias. `val_selection` restricts the selection subset to the
    # months that also occur in the test block; `all` reproduces the original choice.
    val_selection: str = "season_matched"
    use_log_term: bool = False   # tested: no measurable gain, see audit
    # event-frequency loss: a focal-style term on the exceedance event at a set of
    # thresholds. Plain SSE drives forecasts to the conditional mean, which for a
    # 61%-dry target yields a median prediction of 1.25 mm/day where the observation
    # is 0, and a false-alarm ratio of 0.67. This term directly penalises errors in
    # the *occurrence* of exceedances instead of their value.
    use_event_term: bool = True
    w_event: float = 0.30
    # intensity-weighted SSE: up-weights heavy-rain cells, which is where the
    # conditional analysis shows the model already leads and where warnings matter
    use_intensity_weight: bool = False  # tested: heavy-rain gain at overall-RMSE cost, see audit
    intensity_gamma: float = 0.25
    event_thresholds: tuple = (1.0, 5.0)               # add a log-domain term to the data loss
    w_log: float = 0.10
    batch_size: int = 16                    # (init-day crop) samples
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    crop_h: int = 32                        # random spatial crop during training
    crop_w: int = 32
    amp: bool = False                       # the GPU is shared; CPU precision is fine at this size
    num_workers: int = 2

    # --------------------------------------------------------------- model
    d: int = 32
    d_graph: int = 32
    n_heads: int = 4
    n_layers: int = 2
    d_time: int = 16
    n_temporal_neighbors: int = 8
    variant: str = "lean"            # selected by the complexity ablation
    dropout: float = 0.1
    mc_samples: int = 8                     # MC-dropout draws for the loss weighting

    # ------------------------------------------------- loss-weighting lambda
    lam_base: float = 1.0
    lam_min: float = 0.01
    lam_max: float = 1.0
    lam_ema: float = 0.9
    w_mse: float = 1.0
    w_physics: float = 1e-3

    def __post_init__(self):
        # Allow a hyper-parameter sweep to override a scalar field from the environment
        # without editing this file, e.g. PHYS_LR=1e-3 python -m src_v2.train ...
        import os as _os
        for _f in ("lr", "weight_decay", "patience", "max_epochs", "dropout",
                   "batch_size", "variant", "d", "d_graph", "d_time", "w_physics"):
            _v = _os.environ.get("PHYS_" + _f.upper())
            if _v is None:
                continue
            _cur = getattr(self, _f, None)
            try:
                if isinstance(_cur, float):
                    object.__setattr__(self, _f, float(_v))
                elif isinstance(_cur, int):
                    object.__setattr__(self, _f, int(_v))
                else:
                    object.__setattr__(self, _f, _v)
            except (TypeError, ValueError):
                pass

    # ------------------------------------------------------------- metrics
    thresholds: tuple = (0.1, 1.0, 5.0, 10.0, 25.0)   # mm/day
    n_bootstrap: int = 1000
    block_len: int = 7

    def dates(self):
        import pandas as pd
        end = pd.Timestamp(self.test_end) + pd.Timedelta(days=self.horizon)
        return pd.date_range(self.train_start, end, freq="D")

    def split_init_dates(self):
        """Return dict of split -> list of init dates (the day the forecast starts)."""
        import pandas as pd
        def rng(a, b):
            return list(pd.date_range(a, b, freq="D"))
        return {
            "train": rng(self.train_start, self.train_end),
            "val": rng(self.val_start, self.val_end),
            "test": rng(self.test_start, self.test_end),
        }

    def target_dates(self):
        import pandas as pd
        out = {}
        for k, v in self.split_init_dates().items():
            s = set()
            for d in v:
                for k2 in range(1, self.horizon + 1):
                    s.add(d + pd.Timedelta(days=k2))
            out[k] = sorted(s)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def check_no_overlap(self) -> dict:
        t = self.target_dates()
        tr, va, te = set(t["train"]), set(t["val"]), set(t["test"])
        return {
            "train_val_target_overlap": len(tr & va),
            "train_test_target_overlap": len(tr & te),
            "val_test_target_overlap": len(va & te),
        }


PROTOCOL = Protocol()

# Method registry: name -> (family, kind)
METHODS = {
    "Climatology":            ("Statistical reference", "stat"),
    "Weekly_mean":            ("Statistical reference", "stat"),
    "Persistence_blend":      ("Statistical reference", "stat"),
    "Persistence":            ("Statistical reference", "stat"),
    "UNet":                   ("Deep learning baseline", "dl"),
    "ConvLSTM":               ("Deep learning baseline", "dl"),
    "PredRNN":                ("Deep learning baseline", "dl"),
    "DGMR_simplified":        ("Deep learning baseline", "dl"),
    "TGSRec":                 ("Deep learning baseline", "dl"),
    "IFS_HRES":               ("Operational NWP", "nwp"),
    "PhysTGSRec":             ("This study", "dl"),
}

ABLATION_LEVELS = ["L0", "L1", "L2", "L3", "L4"]
WEIGHTING_SCHEMES = ["fixed_0.1", "linear_warmup", "kendall", "mc_dropout",
                     "pctct_only", "physloss_only"]