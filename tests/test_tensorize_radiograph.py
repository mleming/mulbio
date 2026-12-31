"""The 2D radiograph route into Tier-3.

`cxr_jpg_to_tensor_dict` is the chest X-ray counterpart of the NIfTI path, and it
differs from it in ways worth pinning. A radiograph takes its acquisition time
from a JSON sidecar or, failing that, from its filename -- and refuses outright
if it has neither, because a scan that cannot be placed in time cannot join a
subject's timeline. It carries a view position (PA, AP, lateral) that changes
what the image means, and optional CheXpert labels where the difference between
"negative" and "not assessed" is a mask bit rather than a value.

Normalisation is foreground-relative: a chest film is mostly collimator black,
so standardising over the whole frame would be standardising over the border.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mulbio.data.tensorize import cxr_jpg_to_tensor_dict

T0 = "2015-01-01T00:00:00"
SIZE = (32, 32)


def _jpg(
    tmp_path: Path,
    name: str = "2015-01-03T1200_d+00002_cxr-PA.jpg",
    *,
    shape: tuple[int, int] = (40, 30),
    sidecar: dict[str, Any] | None = None,
) -> Path:
    pytest.importorskip("PIL", reason="radiograph tensorization needs Pillow")
    from PIL import Image

    rng = np.random.default_rng(0)
    # A bright field on a dark border, so foreground normalisation has something
    # to find and a whole-frame normalisation would give a different answer.
    arr = np.zeros(shape, dtype=np.uint8)
    arr[5:-5, 5:-5] = rng.integers(80, 200, size=(shape[0] - 10, shape[1] - 10))
    path = tmp_path / name
    Image.fromarray(arr, mode="L").save(path)
    if sidecar is not None:
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def _encode(path: Path, **over: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "target_hw": SIZE,
        "out_dtype": torch.float16,
        "tier2_t0_iso": T0,
        "body_part": "chest",
    }
    kwargs.update(over)
    return cxr_jpg_to_tensor_dict(path, **kwargs)


# --- shape and normalisation ------------------------------------------------


def test_a_radiograph_is_resized_and_keeps_its_original_shape(tmp_path: Path) -> None:
    """Pinning the 4D `[1, 1, H, W]` shape, which is one dimension longer than
    the NIfTI path's `[C, G, G, G]`.

    Checked, and harmless: `prepare_im_payload` unsqueezes a 3D payload twice and
    a 4D one once, so both reach `F.interpolate` as `[1, 1, 1, H, W]` and produce
    byte-identical patches. Recorded here so a future squeeze is a deliberate
    change rather than a silent one.
    """
    payload = _encode(_jpg(tmp_path, shape=(40, 30)))
    assert tuple(payload["volume"].shape) == (1, 1, *SIZE)
    assert payload["volume"].dtype == torch.float16
    assert tuple(payload["orig_shape"].tolist()) == (
        1,
        40,
        30,
    ), "the pre-resize shape is lost, so nothing records what was resampled"
    assert payload["modality_subtype"] == "CXR"
    assert payload["body_part"] == "chest"


def test_the_image_is_standardised_not_left_raw(tmp_path: Path) -> None:
    """Raw 0-255 intensities would dominate every other modality in the batch."""
    payload = _encode(_jpg(tmp_path))
    values = payload["volume"].float()
    assert float(values.abs().max()) < 20.0, "values look like raw intensities"
    assert float(values.std()) > 0.05, "the image collapsed to a constant"


def test_the_image_is_centred_on_the_anatomy_not_the_collimator(tmp_path: Path) -> None:
    """Chest films carry a wide black collimator border.

    Standardising over the whole frame centres on that border rather than on the
    patient, pushing the entire lung field off to one side of the distribution --
    here to a mean of about +2.4 instead of 0. The test renders at native size so
    the lit region can be indexed exactly rather than after resampling.
    """
    pytest.importorskip("PIL")
    from PIL import Image

    rng = np.random.default_rng(1)
    arr = np.zeros((60, 60), dtype=np.uint8)
    arr[20:40, 20:40] = rng.integers(100, 200, (20, 20))
    # Written lossless on purpose. JPEG ringing around the collimator edge leaks
    # low-but-nonzero pixels into the foreground mask, which drags the 0.5th
    # percentile down to near zero and makes the clip look like a no-op. The
    # decode path is identical once Pillow has the array, so this isolates the
    # normalisation arithmetic rather than the codec.
    path = tmp_path / "2015-01-03T1200_d+00002_bordered.png"
    Image.fromarray(arr, mode="L").save(path)

    volume = _encode(path, target_hw=(60, 60))["volume"].float()
    lit = volume[0, 0, 20:40, 20:40]
    assert abs(float(lit.mean())) < 0.5, (
        f"the lit region sits at {float(lit.mean()):+.2f}, not near 0 -- the image "
        "looks standardised over the whole frame, border included"
    )
    # The percentile clip pulls the collimator black in to the 0.5th percentile of
    # the anatomy before standardising, bounding the frame at about 1.8 standard
    # deviations. Without it the border lands past 5, and the same would happen to
    # any genuinely saturated pixel -- an implant, a burned-in annotation.
    assert float(volume.abs().max()) < 3.0, (
        f"the frame reaches {float(volume.abs().max()):.2f} standard deviations; "
        "the percentile clip does not appear to be applied"
    )


def test_a_blank_film_does_not_divide_by_zero(tmp_path: Path) -> None:
    """A failed export is all black; it must produce zeros, not NaNs."""
    pytest.importorskip("PIL")
    from PIL import Image

    path = tmp_path / "2015-01-03T1200_d+00002_blank.jpg"
    Image.fromarray(np.zeros((20, 20), dtype=np.uint8), mode="L").save(path)
    payload = _encode(path)
    assert torch.isfinite(payload["volume"].float()).all()


# --- placing the image in time ----------------------------------------------


def test_the_acquisition_time_comes_from_the_filename(tmp_path: Path) -> None:
    payload = _encode(_jpg(tmp_path, name="2015-01-03T1200_d+00002_cxr-PA.jpg"))
    assert payload["acq_date_iso"] == "2015-01-03T12:00:00"
    assert float(payload["days_from_t0"]) == pytest.approx(2.5, abs=1e-3)


def test_a_sidecar_timestamp_takes_precedence(tmp_path: Path) -> None:
    """The sidecar carries the DICOM header; the filename is derived from it."""
    payload = _encode(
        _jpg(tmp_path, sidecar={"mulbio_acq_date_iso": "2015-02-02T06:00:00"})
    )
    assert payload["acq_date_iso"] == "2015-02-02T06:00:00"
    assert float(payload["days_from_t0"]) == pytest.approx(32.25, abs=1e-3)


def test_an_untimestamped_radiograph_is_refused(tmp_path: Path) -> None:
    """A scan with no time cannot join a timeline, so it must not be written."""
    with pytest.raises(ValueError, match="acquisition timestamp"):
        _encode(_jpg(tmp_path, name="scan001.jpg"))


def test_the_subject_origin_wins_over_the_sidecars(tmp_path: Path) -> None:
    """Every event of a subject must be measured from one origin."""
    path = _jpg(tmp_path, sidecar={"mulbio_t0_iso": "2014-01-01T00:00:00"})
    with_subject_t0 = _encode(path, tier2_t0_iso=T0)
    assert float(with_subject_t0["days_from_t0"]) == pytest.approx(2.5, abs=1e-3)

    # Without one, the sidecar's own origin is the fallback.
    fallback = _encode(path, tier2_t0_iso=None)
    assert float(fallback["days_from_t0"]) == pytest.approx(367.5, abs=1e-2)


# --- view position ----------------------------------------------------------


@pytest.mark.parametrize("view", ["PA", "AP", "LATERAL"])
def test_a_known_view_position_gets_its_own_id(tmp_path: Path, view: str) -> None:
    """PA and AP differ in magnification; a model that cannot tell them apart
    reads a projection artefact as anatomy."""
    payload = _encode(_jpg(tmp_path, sidecar={"view_position": view}))
    assert payload["view_position"] == view
    ids = {
        v: int(
            _encode(
                _jpg(
                    tmp_path,
                    name=f"2015-01-03T1200_d+00002_{v}.jpg",
                    sidecar={"view_position": v},
                )
            )["view_position_id"]
        )
        for v in ("PA", "AP", "LATERAL")
    }
    assert len(set(ids.values())) == 3, f"view positions collapsed to one id: {ids}"


def test_an_unknown_view_falls_back_rather_than_failing(tmp_path: Path) -> None:
    payload = _encode(_jpg(tmp_path, sidecar={"view_position": "something odd"}))
    assert payload["view_position"] == "SOMETHING ODD"
    assert int(payload["view_position_id"]) == 3


def test_a_missing_view_is_recorded_as_unknown(tmp_path: Path) -> None:
    payload = _encode(_jpg(tmp_path))
    assert payload["view_position"] == "UNK"


# --- CheXpert labels --------------------------------------------------------


def test_chexpert_labels_separate_negative_from_unassessed(tmp_path: Path) -> None:
    """A pathology scored 0.0 was looked for and not found; an absent one was not
    looked for. Collapsing the two would train on findings nobody recorded."""
    payload = _encode(
        _jpg(tmp_path, sidecar={"chexpert_labels": {"Cardiomegaly": 1.0, "Edema": 0.0}})
    )
    labels, mask = payload["chexpert_labels"], payload["chexpert_mask"]
    assert labels.shape == mask.shape
    observed = int(mask.sum())
    assert observed == 2, f"expected two assessed pathologies, got {observed}"
    assert float(labels[mask].sum()) == pytest.approx(
        1.0
    ), "the negative label was lost"


def test_a_null_chexpert_entry_is_left_unassessed(tmp_path: Path) -> None:
    payload = _encode(
        _jpg(
            tmp_path, sidecar={"chexpert_labels": {"Cardiomegaly": None, "Edema": 0.0}}
        )
    )
    assert int(payload["chexpert_mask"].sum()) == 1


def test_a_radiograph_without_labels_carries_none(tmp_path: Path) -> None:
    """An all-zero label vector would read as a film with every finding ruled out."""
    payload = _encode(_jpg(tmp_path))
    assert "chexpert_labels" not in payload
    assert "chexpert_mask" not in payload
