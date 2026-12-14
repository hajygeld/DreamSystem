"""The numeric inputs shipped with the release: 13 people, 87 home-headband recordings (LODE, DREAM set 3).

No EEG waveform and no report text is included - only the frozen feature bank of each recording, recording metadata, the
report targets as numbers, and blinded AI annotations of the reports. See data/DATA_CARD.md."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "data" / "headband_v1.npz"
ASSETS = Path(__file__).resolve().parents[1] / "data" / "pipeline_assets.npz"
SEEN = (0, 1, 2, 3, 4, 9)  # the six visible-content dimensions: outdoors, institutional, home, travel, other people, food
DIMENSION_NAMES = {"outdoors_nature": "outdoors / nature", "indoor_institutional": "institutional places", "home_domestic": "home / domestic",
                   "travel_vehicles": "travel / vehicles", "other_people": "other people", "conversation": "conversation", "emotion": "emotion",
                   "eventfulness": "eventfulness", "work_study": "work / study", "food_eating": "food / eating"}


def content_map(path=ASSETS):
    """For a new person: the map from scene coordinates to the ten content ratings (in units of each rating's spread),
    fitted on the reports of all 39 benchmark people, and the dimension names. -> ([2, 10], tuple of 10 names)."""
    with np.load(path, allow_pickle=False) as z:
        return z["text_map_all"], tuple(z["rating_dims"].astype(str))


@dataclass(frozen=True)
class Headband:
    x: np.ndarray            # [87, F] feature bank, before the nuisance step
    operator: np.ndarray     # [87, 87] nuisance operator (person centring + lab-mates' time slopes)
    views: dict              # view name -> list of [start, stop) column blocks
    person: np.ndarray       # [87] person index 0..12
    person_id: np.ndarray    # [13] dataset subject identifiers
    sample_id: np.ndarray    # [87] dataset recording identifiers
    order: np.ndarray        # [87] night number within the person's series
    stage: np.ndarray        # [87] sleep stage before the awakening
    state: np.ndarray        # [87] kernel plane used for that stage
    cell: np.ndarray         # [87] person x stage x session cell, for the reassignment controls
    order_key: np.ndarray    # [87] recorded order, for the order-shift control
    pair_a: np.ndarray       # [140] first recording of every same-stage, same-session pair
    pair_b: np.ndarray       # [140] second recording
    coords: np.ndarray       # [87, 2] report target on the two fixed scene coordinates
    embedding: np.ndarray    # [87, 768] full report target
    ratings: np.ndarray      # [87, 10] blinded AI annotations, 0-3
    rating_dims: tuple       # names of the ten dimensions
    text_map: np.ndarray     # [13, 2, 10] coordinates -> ratings, fitted on the other people's reports only
    rating_sd: np.ndarray    # [13, 10] rating scale, from the other people's reports only

    @property
    def n_people(self):
        return len(self.person_id)

    def rows(self, p):
        """Recordings of person p, as indices into the 87."""
        return np.flatnonzero(self.person == p)


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        views = {k: [tuple(b) for b in v] for k, v in json.loads(str(z["views"])).items()}
        views = {k: views[k] for k in z["view_order"].astype(str)}
        return Headband(x=z["x"], operator=z["operator"], views=views, person=z["person"], person_id=z["person_id"].astype(str), sample_id=z["sample_id"].astype(str),
                        order=z["order"], stage=z["stage"].astype(str), state=z["state"], cell=z["cell"], order_key=z["order_key"], pair_a=z["pair_a"], pair_b=z["pair_b"],
                        coords=z["coords"], embedding=z["embedding"].astype(float), ratings=z["ratings"], rating_dims=tuple(z["rating_dims"].astype(str)), text_map=z["text_map"], rating_sd=z["rating_sd"])
