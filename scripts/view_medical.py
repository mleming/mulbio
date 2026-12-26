#!/usr/bin/env python3
"""
scripts/view_medical.py

Interactive in-shell (ANSI 24-bit TrueColor half-block) and optional Matplotlib
GUI slice viewer for MulBio medical imaging formats:
  - NIfTI: `.nii`, `.nii.gz` (canonicalized to RAS+)
  - PyTorch / MulBio Tier-3: `.pt` (dict with `volume` + metadata, or raw Tensor)
  - DICOM: `.dcm` file or directory of DICOM slices (sorted into 3D volume)
  - 2D Images: `.jpg`, `.jpeg`, `.png`, `.tif`
  - NumPy: `.npy`, `.npz`

Controls (Terminal Mode & GUI Mode):
  - Up / Down (or k / j, mouse wheel): Next / Previous slice
  - PageUp / PageDown (or K / J)     : Jump +/- 10 slices
  - Left (or a)                      : Cycle anatomical axis (Axial / Coronal / Sagittal)
  - Right (or r)                     : Rotate 90 degrees clockwise
  - c                                : Cycle contrast preset (Auto 1-99%, Full Min-Max, Tight 5-95%)
  - i                                : Invert intensities
  - q / Esc                          : Quit cleanly

Usage:
    python3 scripts/view_medical.py data/adni/3_tensor/002_S_0413/im/*.pt
    python3 scripts/view_medical.py path/to/dicom_folder/
    python3 scripts/view_medical.py scan_a.nii.gz scan_b.nii.gz --rg
    python3 scripts/view_medical.py cxr.jpg --gui
"""
from __future__ import annotations

import argparse
import curses
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import numpy as np
from scipy.ndimage import zoom


# ---------------------------------------------------------------------------
# Format Loaders -> Standardized float32 [H, W, D] or [H, W, D, 3] in [0, 1]
# ---------------------------------------------------------------------------
def _normalize_01(arr: np.ndarray, lo_pct: float = 0.0, hi_pct: float = 100.0) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if lo_pct > 0.0 or hi_pct < 100.0:
        fg = arr[arr != 0] if np.any(arr != 0) else arr.ravel()
        lo, hi = np.percentile(fg, [lo_pct, hi_pct])
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _standardize_volume_shape(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Convert arbitrary 2D/3D/4D arrays into `(vol, is_rgb)` where:
      - Grayscale `vol` has shape `[H, W, D]`
      - RGB `vol` has shape `[H, W, D, 3]`
    """
    arr = np.asarray(arr, dtype=np.float32)

    # Strip leading singleton batch/channel dims (e.g. MulBio Tier-3 `[1, D, H, W]` or CXR `[1, 1, H, W]`)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]

    # 2D grayscale `[H, W]` -> `[H, W, 1]`
    if arr.ndim == 2:
        return arr[:, :, np.newaxis], False

    # 2D RGB/RGBA `[H, W, C]` where C in (3, 4) and H, W > 4
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 8 and arr.shape[1] > 8:
        # Distinguish 2D RGB `[H, W, 3]` from 3D volume with 3 slices: check if values look like 3-channel image
        return arr[:, :, np.newaxis, :3], True

    # PyTorch channel-first 2D RGB `[3, H, W]`
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[1] > 16 and arr.shape[2] > 16:
        moved = np.moveaxis(arr[:3], 0, -1)  # [H, W, 3]
        return moved[:, :, np.newaxis, :], True

    # 3D grayscale `[D_or_H, W, S]`
    if arr.ndim == 3:
        return arr, False

    # 4D `[H, W, D, C]` or `[C, D, H, W]`
    if arr.ndim == 4:
        if arr.shape[-1] in (3, 4):
            return arr[..., :3], True
        if arr.shape[0] in (3, 4):
            return np.moveaxis(arr[:3], 0, -1), True
        # 4D fMRI/multi-echo `[H, W, D, T]` -> take first frame or mean
        return arr[..., 0], False

    while arr.ndim > 3:
        arr = arr[0]
    return arr, False


def _load_dicom_path(path: Path) -> tuple[np.ndarray, str]:
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install `pydicom` (`pip install pydicom`) to view DICOM files.") from exc

    if path.is_file():
        ds = pydicom.dcmread(str(path))
        px = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        meta = f"DICOM {getattr(ds, 'Modality', '')} | {getattr(ds, 'SeriesDescription', path.name)}"
        return px * slope + inter, meta

    # Directory of DICOM slices: group by SeriesInstanceUID (pick largest series if multiple)
    candidates = [
        p for p in sorted(path.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() not in {".json", ".txt", ".csv", ".nii", ".gz", ".pt"}
    ]
    series_buckets: dict[str, list[tuple[float, np.ndarray, Any]]] = {}
    for p in candidates:
        try:
            ds = pydicom.dcmread(str(p))
            if not hasattr(ds, "pixel_array"):
                continue
            uid = str(getattr(ds, "SeriesInstanceUID", "default"))
            ipp = getattr(ds, "ImagePositionPatient", None)
            z_coord = float(ipp[2]) if (ipp is not None and len(ipp) >= 3) else float(getattr(ds, "InstanceNumber", 0) or 0)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = ds.pixel_array.astype(np.float32) * slope + inter
            series_buckets.setdefault(uid, []).append((z_coord, arr, ds))
        except Exception:
            continue

    if not series_buckets:
        raise ValueError(f"No readable DICOM image slices found under directory: {path}")

    best_slices = max(series_buckets.values(), key=len)
    best_slices.sort(key=lambda item: item[0])
    first_ds = best_slices[0][2]
    # Stack slices along axis 2 -> `[H, W, D]`
    ref_shape = best_slices[0][1].shape
    matched = [s[1] for s in best_slices if s[1].shape == ref_shape]
    vol = np.stack(matched, axis=-1)
    desc = f"DICOM ({len(matched)} slices) | {getattr(first_ds, 'SeriesDescription', path.name)}"
    return vol, desc


def load_any_medical_image(path_str: str) -> tuple[np.ndarray, bool, str]:
    """
    Load `.nii.gz`, `.nii`, `.pt`, DICOM file/dir, `.jpg`/`.png`, or `.npy`/`.npz`.
    Returns `(vol, is_rgb, meta_summary)`.
    """
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")

    if p.is_dir():
        raw, meta = _load_dicom_path(p)
        vol, is_rgb = _standardize_volume_shape(raw)
        return _normalize_01(vol), is_rgb, meta

    lower = p.name.lower()

    # 1. NIfTI (.nii / .nii.gz)
    if lower.endswith(".nii.gz") or lower.endswith(".nii"):
        import nibabel as nib

        img = nib.as_closest_canonical(nib.load(str(p)))
        raw = np.asarray(img.dataobj, dtype=np.float32)
        zooms = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
        vol, is_rgb = _standardize_volume_shape(raw)
        return _normalize_01(vol), is_rgb, f"NIfTI RAS+ shape={vol.shape[:3]} spacing={zooms}mm"

    # 2. PyTorch / MulBio Tier-3 (.pt / .pth)
    if lower.endswith((".pt", ".pth")):
        import torch

        obj = torch.load(p, map_location="cpu", weights_only=False)
        meta_parts = ["PyTorch"]
        if isinstance(obj, dict):
            tensor = None
            for key in ("volume", "image", "tensor", "data"):
                if key in obj and isinstance(obj[key], torch.Tensor):
                    tensor = obj[key]
                    break
            if tensor is None:
                # Fallback: pick largest tensor in dictionary
                tensors = [v for v in obj.values() if isinstance(v, torch.Tensor) and v.ndim >= 2]
                if not tensors:
                    raise ValueError(f"No 2D/3D image tensor found in .pt dictionary keys: {list(obj.keys())}")
                tensor = max(tensors, key=lambda t: t.numel())
            if "modality_subtype" in obj:
                meta_parts.append(str(obj["modality_subtype"]))
            if "acq_date_iso" in obj:
                meta_parts.append(f"date={obj['acq_date_iso']}")
            if "days_from_t0" in obj:
                d_val = float(obj["days_from_t0"].item()) if isinstance(obj["days_from_t0"], torch.Tensor) else float(obj["days_from_t0"])
                meta_parts.append(f"d+{d_val:.1f}d")
            raw = tensor.detach().float().numpy()
            # MulBio 3D MRI convention is `[C, D, H, W]`; transpose `[D, H, W]` -> `[H, W, D]` so Axial is default dim=2
            if raw.ndim == 4 and raw.shape[0] == 1 and raw.shape[1] > 1:
                raw = np.transpose(raw[0], (1, 2, 0))
        elif isinstance(obj, torch.Tensor):
            raw = obj.detach().float().numpy()
        else:
            raise TypeError(f"Unsupported .pt payload type: {type(obj)}")

        vol, is_rgb = _standardize_volume_shape(raw)
        meta_parts.append(f"shape={vol.shape[:3]}")
        return _normalize_01(vol), is_rgb, " | ".join(meta_parts)

    # 3. 2D Raster Images (.jpg, .jpeg, .png, .bmp, .tif, .webp)
    if lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")):
        try:
            from PIL import Image

            with Image.open(p) as im:
                if im.mode in ("L", "I", "F", "I;16"):
                    raw = np.asarray(im, dtype=np.float32)
                else:
                    raw = np.asarray(im.convert("RGB"), dtype=np.float32)
        except ImportError:
            import matplotlib.image as mpimg

            raw = mpimg.imread(str(p)).astype(np.float32)

        vol, is_rgb = _standardize_volume_shape(raw)
        return _normalize_01(vol), is_rgb, f"2D Image shape={vol.shape[0]}x{vol.shape[1]} ({'RGB' if is_rgb else 'Gray'})"

    # 4. NumPy (.npy / .npz)
    if lower.endswith(".npy"):
        vol, is_rgb = _standardize_volume_shape(np.load(p))
        return _normalize_01(vol), is_rgb, f"NumPy shape={vol.shape[:3]}"
    if lower.endswith(".npz"):
        with np.load(p) as data:
            first_key = next(iter(data.files))
            vol, is_rgb = _standardize_volume_shape(data[first_key])
        return _normalize_01(vol), is_rgb, f"NPZ[{first_key}] shape={vol.shape[:3]}"

    # 5. DICOM file (.dcm or extensionless DICOM)
    raw, meta = _load_dicom_path(p)
    vol, is_rgb = _standardize_volume_shape(raw)
    return _normalize_01(vol), is_rgb, meta


def combine_inputs(
    paths: list[str], rg_overlay: bool, shuffle_slices: bool
) -> tuple[np.ndarray, bool, str]:
    """Load and spatially align 1 or more inputs (supporting `--rg` channel overlay and `--rand`)."""
    vols: list[np.ndarray] = []
    any_rgb = False
    target_spatial: tuple[int, int, int] | None = None
    metas: list[str] = []

    for path_s in paths:
        v, is_rgb, meta = load_any_medical_image(path_s)
        metas.append(f"{Path(path_s).name}: {meta}")
        if is_rgb:
            any_rgb = True
        if target_spatial is None:
            target_spatial = (v.shape[0], v.shape[1], v.shape[2])
        elif v.shape[:3] != target_spatial:
            factors = tuple(t / float(s) for t, s in zip(target_spatial, v.shape[:3]))
            if is_rgb:
                v = zoom(v, factors + (1.0,), order=1)
            else:
                v = zoom(v, factors, order=1)
        vols.append(v)

    if len(vols) == 1:
        X = vols[0]
        rgb_flag = any_rgb
    elif rg_overlay and not any_rgb and len(vols) <= 3:
        # Place up to 3 grayscale volumes into R, G, B channels
        channels = list(vols)
        while len(channels) < 3:
            channels.append(np.zeros_like(channels[0]))
        X = np.stack(channels[:3], axis=-1)
        rgb_flag = True
    else:
        # Average across inputs (converting grayscale to 3-channel only if mixed with RGB)
        if any_rgb:
            promoted = [v if v.ndim == 4 else np.repeat(v[..., np.newaxis], 3, axis=-1) for v in vols]
            X = np.mean(np.stack(promoted, axis=0), axis=0)
            rgb_flag = True
        else:
            X = np.mean(np.stack(vols, axis=0), axis=0)
            rgb_flag = False

    if shuffle_slices and X.shape[2] > 1:
        order = list(range(X.shape[2]))
        random.shuffle(order)  # In-place shuffle (fixes original None return bug)
        X = X[:, :, order, :] if rgb_flag else X[:, :, order]

    summary = metas[0] if len(metas) == 1 else f"{len(metas)} combined inputs ({metas[0]})"
    return X, rgb_flag, summary


# ---------------------------------------------------------------------------
# Shared Slice State Controller (Used by Both Terminal & Matplotlib Viewers)
# ---------------------------------------------------------------------------
AXIS_NAMES = {0: "Axis-0 (Sagittal/Row)", 1: "Axis-1 (Coronal/Col)", 2: "Axis-2 (Axial/Depth)"}
CONTRAST_PRESETS: tuple[tuple[str, float, float], ...] = (
    ("Auto 1-99%", 1.0, 99.0),
    ("Full Min-Max", 0.0, 100.0),
    ("Tight 5-95%", 5.0, 95.0),
)


class SliceState:
    def __init__(self, X: np.ndarray, is_rgb: bool, title: str, meta: str) -> None:
        self.X = X
        self.is_rgb = is_rgb
        self.title = title
        self.meta = meta

        # Start on whichever axis has >1 slice (defaulting to axis 2)
        self.dim = 2
        self.indices = [X.shape[0] // 2, X.shape[1] // 2, X.shape[2] // 2]
        self.rot = 0
        self.contrast_idx = 0
        self.invert = False

    @property
    def num_slices(self) -> int:
        return int(self.X.shape[self.dim])

    @property
    def cur_index(self) -> int:
        return self.indices[self.dim]

    def step_slice(self, delta: int) -> None:
        n = self.num_slices
        if n > 0:
            self.indices[self.dim] = (self.indices[self.dim] + delta) % n

    def cycle_axis(self) -> None:
        # If 2D single-slice image (`shape[2] == 1`), keep on dim 2 instead of showing 1px edge line
        if self.X.shape[2] == 1 and (self.X.shape[0] > 1 and self.X.shape[1] > 1):
            return
        self.dim = (self.dim + 1) % 3
        self.indices[self.dim] = min(self.indices[self.dim], self.num_slices - 1)

    def rotate_cw(self) -> None:
        self.rot = (self.rot - 1) % 4

    def cycle_contrast(self) -> None:
        self.contrast_idx = (self.contrast_idx + 1) % len(CONTRAST_PRESETS)

    def toggle_invert(self) -> None:
        self.invert = not self.invert

    def current_slice_rgb_uint8(self) -> tuple[np.ndarray, float, float]:
        """Extract active 2D slice, apply rotation/contrast/invert, return `(uint8[H, W, 3], raw_mean, raw_std)`."""
        idx = self.cur_index
        if self.is_rgb:
            if self.dim == 2:
                sl = self.X[:, :, idx, :]
            elif self.dim == 1:
                sl = self.X[:, idx, :, :]
            else:
                sl = self.X[idx, :, :, :]
        else:
            if self.dim == 2:
                sl = self.X[:, :, idx]
            elif self.dim == 1:
                sl = self.X[:, idx, :]
            else:
                sl = self.X[idx, :, :]

        if self.rot:
            sl = np.rot90(sl, k=self.rot)

        raw_mean = float(sl.mean())
        raw_std = float(sl.std())

        _, lo_p, hi_p = CONTRAST_PRESETS[self.contrast_idx]
        disp = _normalize_01(sl, lo_pct=lo_p, hi_pct=hi_p)
        if self.invert:
            disp = 1.0 - disp

        if not self.is_rgb:
            disp = np.repeat(disp[:, :, np.newaxis], 3, axis=-1)

        return (np.clip(disp * 255.0, 0, 255)).astype(np.uint8), raw_mean, raw_std


# ---------------------------------------------------------------------------
# Mode 1: In-Shell ANSI 24-bit TrueColor Half-Block Viewer (SSH Friendly)
# ---------------------------------------------------------------------------
def _resize_nearest_rgb(rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Fast vectorized 2D nearest/area resize to `(target_h, target_w, 3)` without extra deps."""
    src_h, src_w, _ = rgb.shape
    row_idx = (np.linspace(0, src_h - 1, target_h)).astype(np.int32)
    col_idx = (np.linspace(0, src_w - 1, target_w)).astype(np.int32)
    return rgb[np.ix_(row_idx, col_idx)]


def _render_ansi_frame(state: SliceState, term_cols: int, term_rows: int) -> str:
    """
    Build a complete flicker-free ANSI TrueColor frame using `▀` (upper half block)
    so each terminal row displays 2 vertical image pixels.
    """
    header_rows = 3
    avail_char_rows = max(4, term_rows - header_rows)
    avail_char_cols = max(8, term_cols - 2)

    rgb, s_mean, s_std = state.current_slice_rgb_uint8()
    img_h, img_w, _ = rgb.shape

    # Terminal character cells are roughly ~2x taller than wide, and `▀` packs 2 vertical pixels per cell,
    # so 1 pixel in width corresponds closely to 1 pixel in half-block height!
    max_px_h = avail_char_rows * 2
    max_px_w = avail_char_cols
    scale = min(max_px_h / float(max(1, img_h)), max_px_w / float(max(1, img_w)))

    disp_w = max(2, min(max_px_w, int(round(img_w * scale))))
    disp_h = max(2, min(max_px_h, int(round(img_h * scale))))
    if disp_h % 2 == 1:
        disp_h += 1

    scaled = _resize_nearest_rgb(rgb, disp_h, disp_w)
    pad_left = " " * max(0, (term_cols - disp_w) // 2)

    c_name, _, _ = CONTRAST_PRESETS[state.contrast_idx]
    inv_tag = " [INVERTED]" if state.invert else ""
    line1 = f" {state.title}  |  {state.meta}"[: term_cols - 1]
    line2 = (
        f" {AXIS_NAMES[state.dim]} | Slice {state.cur_index + 1}/{state.num_slices} | "
        f"Rot={(4 - state.rot) % 4 * 90}° | Contrast={c_name}{inv_tag} | μ={s_mean:.3f} σ={s_std:.3f}"
    )[: term_cols - 1]
    line3 = " [↑/↓ j/k] Slice  [PgUp/PgDn] ±10  [←/a] Axis  [→/r] Rotate  [c] Contrast  [i] Invert  [q] Quit"[
        : term_cols - 1
    ]

    out_lines: list[str] = [
        "\x1b[H",  # Home cursor without full clear to prevent flicker
        f"\x1b[1;36m{line1.ljust(term_cols - 1)}\x1b[0m",
        f"\x1b[0;33m{line2.ljust(term_cols - 1)}\x1b[0m",
        f"\x1b[2m{line3.ljust(term_cols - 1)}\x1b[0m",
    ]

    top_rows = scaled[0::2]  # [R_char, W, 3]
    bot_rows = scaled[1::2]  # [R_char, W, 3]

    for r_i in range(top_rows.shape[0]):
        t_row = top_rows[r_i]
        b_row = bot_rows[r_i]
        chunks = [pad_left]
        prev_t: tuple[int, int, int] | None = None
        prev_b: tuple[int, int, int] | None = None

        for c_i in range(disp_w):
            tr, tg, tb = int(t_row[c_i, 0]), int(t_row[c_i, 1]), int(t_row[c_i, 2])
            br, bg, bb = int(b_row[c_i, 0]), int(b_row[c_i, 1]), int(b_row[c_i, 2])
            cur_t = (tr, tg, tb)
            cur_b = (br, bg, bb)
            if cur_t == prev_t and cur_b == prev_b:
                chunks.append("▀")
            else:
                chunks.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀")
                prev_t, prev_b = cur_t, cur_b
        chunks.append("\x1b[0m\x1b[K")
        out_lines.append("".join(chunks))

    # Clear any leftover rows below image if terminal resized or rotated aspect changed
    rendered_total = 3 + top_rows.shape[0]
    for _ in range(max(0, term_rows - rendered_total - 1)):
        out_lines.append("\x1b[2K")

    return "\n".join(out_lines)


def run_terminal_viewer(state: SliceState) -> None:
    """Run interactive key-driven viewer directly inside the terminal via curses key polling."""
    def _loop(stdscr: curses.window) -> None:
        curses.curs_set(0)
        stdscr.keypad(True)
        stdscr.nodelay(False)
        # Switch terminal to alternate screen buffer & hide cursor
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        sys.stdout.flush()
        try:
            while True:
                cols, rows = shutil.get_terminal_size((100, 36))
                frame = _render_ansi_frame(state, term_cols=cols, term_rows=rows)
                sys.stdout.write(frame)
                sys.stdout.flush()

                key = stdscr.getch()
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (curses.KEY_UP, ord("k")):
                    state.step_slice(+1)
                elif key in (curses.KEY_DOWN, ord("j")):
                    state.step_slice(-1)
                elif key in (curses.KEY_PPAGE, ord("K")):
                    state.step_slice(+10)
                elif key in (curses.KEY_NPAGE, ord("J")):
                    state.step_slice(-10)
                elif key in (curses.KEY_LEFT, ord("a"), ord("A")):
                    state.cycle_axis()
                elif key in (curses.KEY_RIGHT, ord("r"), ord("R")):
                    state.rotate_cw()
                elif key in (ord("c"), ord("C")):
                    state.cycle_contrast()
                elif key in (ord("i"), ord("I")):
                    state.toggle_invert()
        finally:
            # Restore normal terminal buffer & cursor
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()

    curses.wrapper(_loop)


# ---------------------------------------------------------------------------
# Mode 2: Cleaned-Up Matplotlib GUI Viewer (`--gui`, No Layer Leak!)
# ---------------------------------------------------------------------------
def run_matplotlib_viewer(state: SliceState) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    fig.canvas.manager.set_window_title(state.title)  # type: ignore[union-attr]

    rgb, _, _ = state.current_slice_rgb_uint8()
    # Create ONE AxesImage artist and mutate it in-place with set_data + set_extent (no layer stacking!)
    im_artist = ax.imshow(rgb)

    def _refresh() -> None:
        arr, s_mean, s_std = state.current_slice_rgb_uint8()
        h, w, _ = arr.shape
        im_artist.set_data(arr)
        im_artist.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        c_name, _, _ = CONTRAST_PRESETS[state.contrast_idx]
        ax.set_title(f"{state.title}\n{state.meta}", fontsize=10)
        ax.set_ylabel(f"{AXIS_NAMES[state.dim]} — Slice {state.cur_index + 1}/{state.num_slices}")
        ax.set_xlabel(f"Contrast: {c_name} | μ={s_mean:.3f} σ={s_std:.3f} | Keys: ↑/↓ slice, ← axis, → rot, c contrast, i invert")
        fig.canvas.draw_idle()

    def _on_event(event: Any) -> None:
        btn = getattr(event, "button", None)
        key = getattr(event, "key", None)
        if btn == "up" or key in ("up", "k"):
            state.step_slice(+1)
        elif btn == "down" or key in ("down", "j"):
            state.step_slice(-1)
        elif key in ("pageup", "K"):
            state.step_slice(+10)
        elif key in ("pagedown", "J"):
            state.step_slice(-10)
        elif key in ("left", "a"):
            state.cycle_axis()
        elif key in ("right", "r"):
            state.rotate_cw()
        elif key == "c":
            state.cycle_contrast()
        elif key == "i":
            state.toggle_invert()
        elif key in ("q", "escape"):
            plt.close(fig)
            return
        _refresh()

    _refresh()
    fig.canvas.mpl_connect("scroll_event", _on_event)
    fig.canvas.mpl_connect("key_press_event", _on_event)
    plt.tight_layout()
    plt.show()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="In-shell & Matplotlib viewer for .nii/.nii.gz, .pt, DICOM, .jpg/.png, and .npy medical images."
    )
    parser.add_argument("image", nargs="+", type=str, help="One or more image/volume files or DICOM directories.")
    parser.add_argument(
        "--rg",
        action="store_true",
        help="Place up to 3 grayscale volumes into R/G/B channels instead of averaging.",
    )
    parser.add_argument("--rand", action="store_true", help="Shuffle slice order along axis 2.")
    parser.add_argument("--title", default="", type=str, help="Custom display title.")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open a Matplotlib desktop window instead of the in-shell terminal viewer.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    X, is_rgb, meta = combine_inputs(args.image, rg_overlay=args.rg, shuffle_slices=args.rand)
    title = args.title or os.path.basename(os.path.normpath(args.image[0]))
    state = SliceState(X=X, is_rgb=is_rgb, title=title, meta=meta)

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform == "darwin")
    if args.gui:
        if not has_display:
            print("[WARN] No DISPLAY detected; falling back to in-shell terminal viewer.", file=sys.stderr)
            run_terminal_viewer(state)
        else:
            run_matplotlib_viewer(state)
    else:
        run_terminal_viewer(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())