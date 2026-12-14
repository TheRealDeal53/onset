"""Real pose backends on a real image. Needs model weights (downloaded on first use).

Run with: pytest -m slow
"""

from pathlib import Path

import numpy as np
import pytest

from onset.pose.schema import KP

pytestmark = pytest.mark.slow


def _person_image() -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    mpl = pytest.importorskip("matplotlib")
    # Public-domain portrait shipped with matplotlib's sample data.
    p = Path(mpl.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    if not p.exists():
        pytest.skip("matplotlib sample image not available")
    return np.asarray(cv2.imread(str(p)), dtype=np.uint8)


@pytest.mark.parametrize("name,module", [("rtmpose", "rtmlib"), ("mediapipe", "mediapipe")])
def test_backend_finds_the_person_and_maps_to_halpe(name, module):
    pytest.importorskip(module)
    from onset.pose.backends import make_backend

    img = _person_image()
    dets = make_backend(name)(img, 0)
    assert len(dets) >= 1
    d = dets[0]
    assert d.xy.shape == (26, 2) and d.scores.shape == (26,)
    nose = d.xy[KP["Nose"]]
    h, w = img.shape[:2]
    assert 0 < nose[0] < w and 0 < nose[1] < h and d.scores[KP["Nose"]] > 0.5
    # Neck is synthesized as a shoulder midpoint, below the nose in the image.
    assert d.xy[KP["Neck"], 1] > nose[1]
