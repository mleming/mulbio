#!/usr/bin/env python3
"""
scripts/view_medical.py

Interactive in-shell (ANSI half-block) and optional Matplotlib GUI slice viewer
for MulBio medical imaging formats:
  - NIfTI: `.nii`, `.nii.gz` (canonicalized to RAS+)
  - PyTorch / MulBio Tier-3: `.pt` (dict with `volume` + metadata, or raw Tensor)
  - DICOM: `.dcm` file or directory of DICOM slices (sorted into 3D volume)
  - 2D Images: `.jpg`, `.jpeg`, `.png`, `.tif`
  - NumPy: `.npy`, `.npz`

Controls (Terminal Mode & GUI Mode):
  - Up / Down (or k / j)        : Next / Previous slice
  - PageUp / PageDown (or K / J): Jump +/- 10 slices
  - Left (or a)                 : Cycle anatomical axis (Axial / Coronal / Sagittal)
  - Right (or r)                : Rotate 90 degrees clockwise
  - c                           : Cycle contrast preset (Auto 1-99%, Full, Tight 5-95%)
  - i                           : Invert intensities
  - t                           : Toggle 256-color vs 24-bit TrueColor mode
  - q / Esc / Ctrl+C            : Quit cleanly
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import select
import shutil
import signal
import sys
import termios
import tty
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
    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 2:
        return arr[:, :, np.newaxis], False

    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 8 and arr.shape[1] > 8:
        return arr[:, :, np.newaxis, :3], True

    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[1] > 16 and arr.shape[2] > 16:
        moved = np.moveaxis(arr[:3], 0, -1)
        return moved[:, :, np.newaxis, :], True

    if arr.ndim == 3:
        return arr, False

    if arr.ndim == 4:
        if arr.shape[-1] in (3, 4):
            return arr[..., :3], True
        if arr.shape[0] in (3, 4):
            return np.moveaxis(arr[:3], 0, -1), True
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

    candidates = [
        p for p in sorted(path.rglob("*"))
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() not in {".json", ".txt", ".csv", ".nii", ".gz", ".pt"}
    ]
    series_buckets: dict[str, list[tuple[float, np.ndarray, Any]]] = {}
    for p in candidates:
        try:
            ds = pydicom.dcmread(str(p))
            if not hasattr(ds, "pixel_array"):
                continue
            uid = str(getattr(ds, "SeriesInstanceUID", "default"))
            ipp = getattr(ds, "ImagePositionPatient", None)
            z_coord = (
                float(ipp[2])
                if (ipp is not None and len(ipp) >= 3)
                else float(getattr(ds, "InstanceNumber", 0) or 0)
            )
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
    ref_shape = best_slices[0][1].shape
    matched = [s[1] for s in best_slices if s[1].shape == ref_shape]
    vol = np.stack(matched, axis=-1)
    desc = f"DICOM ({len(matched)} slices) | {getattr(first_ds, 'SeriesDescription', path.name)}"
    return vol, desc


def load_any_medical_image(path_str: str) -> tuple[np.ndarray, bool, str]:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")

    if p.is_dir():
        raw, meta = _load_dicom_path(p)
        vol, is_rgb = _standardize_volume_shape(raw)
        return _normalize_01(vol), is_rgb, meta

    lower = p.name.lower()

    if lower.endswith(".nii.gz") or lower.endswith(".nii"):
        import nibabel as nib

        img = nib.as_closest_canonical(nib.load(str(p)))
        raw = np.asarray(img.dataobj, dtype=np.float32)
        zooms = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
        vol, is_rgb = _standardize_volume_shape(raw)
        return _normalize_01(vol), is_rgb, f"NIfTI RAS+ shape={vol.shape[:3]} spacing={zooms}mm"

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
                tensors = [v for v in obj.values() if isinstance(v, torch.Tensor) and v.ndim >= 2]
                if not tensors:
                    raise ValueError(f"No 2D/3D image tensor found in .pt keys: {list(obj.keys())}")
                tensor = max(tensors, key=lambda t: t.numel())
            if "modality_subtype" in obj:
                meta_parts.append(str(obj["modality_subtype"]))
            if "acq_date_iso" in obj:
                meta_parts.append(f"date={obj['acq_date_iso']}")
            if "days_from_t0" in obj:
                d_val = (
                    float(obj["days_from_t0"].item())
                    if isinstance(obj["days_from_t0"], torch.Tensor)
                    else float(obj["days_from_t0"])
                )
                meta_parts.append(f"d+{d_val:.1f}d")
            raw = tensor.detach().float().numpy()
            if raw.ndim == 4 and raw.shape[0] == 1 and raw.shape[1] > 1:
                raw = np.transpose(raw[0], (1, 2, 0))
        elif isinstance(obj, torch.Tensor):
            raw = obj.detach().float().numpy()
        else:
            raise TypeError(f"Unsupported .pt payload type: {type(obj)}")

        vol, is_rgb = _standardize_volume_shape(raw)
        meta_parts.append(f"shape={vol.shape[:3]}")
        return _normalize_01(vol), is_rgb, " | ".join(meta_parts)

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
        return _normalize_01(vol), is_rgb, f"2D Image {vol.shape[0]}x{vol.shape[1]} ({'RGB' if is_rgb else 'Gray'})"

    if lower.endswith(".npy"):
        vol, is_rgb = _standardize_volume_shape(np.load(p))
        return _normalize_01(vol), is_rgb, f"NumPy shape={vol.shape[:3]}"
    if lower.endswith(".npz"):
        with np.load(p) as data:
            first_key = next(iter(data.files))
            vol, is_rgb = _standardize_volume_shape(data[first_key])
        return _normalize_01(vol), is_rgb, f"NPZ[{first_key}] shape={vol.shape[:3]}"

    raw, meta = _load_dicom_path(p)
    vol, is_rgb = _standardize_volume_shape(raw)
    return _normalize_01(vol), is_rgb, meta


def combine_inputs(
    paths: list[str], rg_overlay: bool, shuffle_slices: bool
) -> tuple[np.ndarray, bool, str]:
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
            v = zoom(v, factors + (1.0,), order=1) if is_rgb else zoom(v, factors, order=1)
        vols.append(v)

    if len(vols) == 1:
        X = vols[0]
        rgb_flag = any_rgb
    elif rg_overlay and not any_rgb and len(vols) <= 3:
        channels = list(vols)
        while len(channels) < 3:
            channels.append(np.zeros_like(channels[0]))
        X = np.stack(channels[:3], axis=-1)
        rgb_flag = True
    else:
        if any_rgb:
            promoted = [v if v.ndim == 4 else np.repeat(v[..., np.newaxis], 3, axis=-1) for v in vols]
            X = np.mean(np.stack(promoted, axis=0), axis=0)
            rgb_flag = True
        else:
            X = np.mean(np.stack(vols, axis=0), axis=0)
            rgb_flag = False

    if shuffle_slices and X.shape[2] > 1:
        order = list(range(X.shape[2]))
        random.shuffle(order)
        X = X[:, :, order, :] if rgb_flag else X[:, :, order]

    summary = metas[0] if len(metas) == 1 else f"{len(metas)} combined inputs ({metas[0]})"
    return X, rgb_flag, summary


# ---------------------------------------------------------------------------
# Shared Slice State Controller
# ---------------------------------------------------------------------------
AXIS_NAMES = {0: "Axis-0 (Sagittal)", 1: "Axis-1 (Coronal)", 2: "Axis-2 (Axial)"}
CONTRAST_PRESETS: tuple[tuple[str, float, float], ...] = (
    ("Auto 1-99%", 1.0, 99.0),
    ("Full Min-Max", 0.0, 100.0),
    ("Tight 5-95%", 5.0, 95.0),
)


def _detect_truecolor_support() -> bool:
    ct = os.environ.get("COLORTERM", "").lower()
    term_prog = os.environ.get("TERM_PROGRAM", "")
    if term_prog == "Apple_Terminal":
        return False
    return ct in ("truecolor", "24bit")


class SliceState:
    def __init__(self, X: np.ndarray, is_rgb: bool, title: str, meta: str) -> None:
        self.X = X
        self.is_rgb = is_rgb
        self.title = title
        self.meta = meta

        self.dim = 2
        self.indices = [X.shape[0] // 2, X.shape[1] // 2, X.shape[2] // 2]
        self.rot = 0
        self.contrast_idx = 0
        self.invert = False
        # Default to universal 256-color ANSI grayscale unless truecolor is explicitly detected & RGB is active
        self.use_truecolor = _detect_truecolor_support() and is_rgb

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

    def toggle_truecolor(self) -> None:
        self.use_truecolor = not self.use_truecolor

    def current_slice_float01(self) -> tuple[np.ndarray, float, float]:
        """Return `(disp_01, raw_mean, raw_std)` where `disp_01` is `[H, W]` or `[H, W, 3]` in `[0, 1]`."""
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
        return disp, raw_mean, raw_std

    def current_slice_rgb_uint8(self) -> tuple[np.ndarray, float, float]:
        disp, raw_mean, raw_std = self.current_slice_float01()
        if disp.ndim == 2:
            disp = np.repeat(disp[:, :, np.newaxis], 3, axis=-1)
        return np.clip(disp * 255.0, 0, 255).astype(np.uint8), raw_mean, raw_std


# ---------------------------------------------------------------------------
# Mode 1: Raw Termios + Explicit Row-Positioned ANSI Half-Block Viewer
# ---------------------------------------------------------------------------
def _rgb_to_ansi256(r: int, g: int, b: int) -> int:
    """Map 8-bit `(r, g, b)` to xterm-256 color index (24-step grayscale ramp + 6x6x6 cube)."""
    if r == g == b:
        if r < 5:
            return 16
        if r > 248:
            return 231
        return 232 + min(23, max(0, int(round((r - 8) / 10.0))))
    ri = int(round((r / 255.0) * 5))
    gi = int(round((g / 255.0) * 5))
    bi = int(round((b / 255.0) * 5))
    return 16 + 36 * ri + 6 * gi + bi


def _render_ansi_frame(state: SliceState, term_cols: int, term_rows: int) -> str:
    """
    Render a flicker-free ANSI frame using explicit `\x1b[<row>;1H` cursor
    positioning on EVERY line so raw tty newline modes never cause diagonal
    stair-stepping or horizontal wrap drift.
    """
    header_rows = 3
    avail_char_rows = max(4, term_rows - header_rows - 1)
    avail_char_cols = max(8, term_cols - 2)

    rgb, s_mean, s_std = state.current_slice_rgb_uint8()
    img_h, img_w, _ = rgb.shape

    max_px_h = avail_char_rows * 2
    max_px_w = avail_char_cols
    scale = min(max_px_h / float(max(1, img_h)), max_px_w / float(max(1, img_w)))

    disp_w = max(2, min(max_px_w, int(round(img_w * scale))))
    disp_h = max(2, min(max_px_h, int(round(img_h * scale))))
    if disp_h % 2 == 1:
        disp_h = max(2, disp_h - 1)

    r_idx = np.linspace(0, img_h - 1, disp_h).astype(np.int32)
    c_idx = np.linspace(0, img_w - 1, disp_w).astype(np.int32)
    scaled = rgb[np.ix_(r_idx, c_idx)]  # [disp_h, disp_w, 3]

    pad_left_cols = max(0, (term_cols - disp_w) // 2)
    pad_left = " " * pad_left_cols

    c_name, _, _ = CONTRAST_PRESETS[state.contrast_idx]
    inv_tag = " [INV]" if state.invert else ""
    color_mode = "24-bit" if state.use_truecolor else "256-col"

    line1 = f" {state.title}  |  {state.meta}"[: term_cols - 1]
    line2 = (
        f" {AXIS_NAMES[state.dim]} | Slice {state.cur_index + 1}/{state.num_slices} | "
        f"Rot={(4 - state.rot) % 4 * 90}° | {c_name}{inv_tag} | {color_mode} | μ={s_mean:.3f} σ={s_std:.3f}"
    )[: term_cols - 1]
    line3 = (
        " [↑/↓ j/k] Slice  [PgUp/PgDn] ±10  [←/a] Axis  [→/r] Rot  [c] Contrast  [i] Inv  [t] 256/24b  [q] Quit"
    )[: term_cols - 1]

    # Position every single row explicitly at column 1 (`\x1b[{row};1H`) and clear to EOL (`\x1b[K`)
    buf: list[str] = [
        f"\x1b[1;1H\x1b[1;36m{line1}\x1b[0m\x1b[K",
        f"\x1b[2;1H\x1b[0;33m{line2}\x1b[0m\x1b[K",
        f"\x1b[3;1H\x1b[2m{line3}\x1b[0m\x1b[K",
    ]

    top_rows = scaled[0::2]
    bot_rows = scaled[1::2]
    truecolor = state.use_truecolor

    for r_i in range(top_rows.shape[0]):
        term_row = 4 + r_i
        t_row = top_rows[r_i]
        b_row = bot_rows[r_i]
        row_chunks = [f"\x1b[{term_row};1H{pad_left}"]

        if truecolor:
            prev_pair_tc: tuple[int, int, int, int, int, int] | None = None
            for c_i in range(disp_w):
                tr, tg, tb = int(t_row[c_i, 0]), int(t_row[c_i, 1]), int(t_row[c_i, 2])
                br, bg, bb = int(b_row[c_i, 0]), int(b_row[c_i, 1]), int(b_row[c_i, 2])
                cur_tc = (tr, tg, tb, br, bg, bb)
                if cur_tc == prev_pair_tc:
                    row_chunks.append("▀")
                else:
                    row_chunks.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m▀")
                    prev_pair_tc = cur_tc
        else:
            prev_pair_256: tuple[int, int] | None = None
            for c_i in range(disp_w):
                fg_code = _rgb_to_ansi256(int(t_row[c_i, 0]), int(t_row[c_i, 1]), int(t_row[c_i, 2]))
                bg_code = _rgb_to_ansi256(int(b_row[c_i, 0]), int(b_row[c_i, 1]), int(b_row[c_i, 2]))
                cur_256 = (fg_code, bg_code)
                if cur_256 == prev_pair_256:
                    row_chunks.append("▀")
                else:
                    row_chunks.append(f"\x1b[38;5;{fg_code};48;5;{bg_code}m▀")
                    prev_pair_256 = cur_256

        row_chunks.append("\x1b[0m\x1b[K")
        buf.append("".join(row_chunks))

    # Clear any remaining rows below the rendered slice
    first_empty = 4 + top_rows.shape[0]
    for empty_row in range(first_empty, term_rows + 1):
        buf.append(f"\x1b[{empty_row};1H\x1b[0m\x1b[2K")

    return "".join(buf)


def _read_raw_key(fd: int) -> str:
    """Read a single key or ANSI escape sequence (arrows / PgUp / PgDn) from raw `stdin`."""
    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
    if ch != "\x1b":
        return ch
    # Check if escape sequence bytes immediately follow (distinguishes bare Esc from arrow keys)
    ready, _, _ = select.select([fd], [], [], 0.04)
    if not ready:
        return "\x1b"
    seq = ch
    while True:
        more, _, _ = select.select([fd], [], [], 0.005)
        if not more:
            break
        nxt = os.read(fd, 1).decode("utf-8", errors="ignore")
        seq += nxt
        if nxt.isalpha() or nxt == "~" or len(seq) >= 8:
            break
    return seq


def run_terminal_viewer(state: SliceState) -> None:
    """
    Run interactive terminal viewer using raw `termios` input (no `curses` buffer
    contention) and explicit ANSI row positioning.
    """
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        sys.exit("Error: Terminal viewer requires an interactive TTY.")

    fd = sys.stdin.fileno()
    orig_attrs = termios.tcgetattr(fd)
    needs_redraw = True

    def _on_winch(_signum: int, _frame: Any) -> None:
        nonlocal needs_redraw
        needs_redraw = True

    prev_winch = signal.signal(signal.SIGWINCH, _on_winch)

    # Enter alternate screen buffer, hide cursor, disable line-wrap
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J")
    sys.stdout.flush()

    try:
        tty.setraw(fd)
        while True:
            if needs_redraw:
                cols, rows = shutil.get_terminal_size((100, 36))
                frame = _render_ansi_frame(state, term_cols=cols, term_rows=rows)
                sys.stdout.write(frame)
                sys.stdout.flush()
                needs_redraw = False

            ready, _, _ = select.select([fd], [], [], 0.1)
            if not ready:
                continue

            key = _read_raw_key(fd)
            needs_redraw = True

            if key in ("q", "Q", "\x1b", "\x03", "\x04"):  # q, Esc, Ctrl+C, Ctrl+D
                break
            elif key in ("\x1b[A", "\x1bOA", "k"):         # Up arrow / k
                state.step_slice(+1)
            elif key in ("\x1b[B", "\x1bOB", "j"):         # Down arrow / j
                state.step_slice(-1)
            elif key in ("\x1b[5~", "K"):                  # PageUp / K
                state.step_slice(+10)
            elif key in ("\x1b[6~", "J"):                  # PageDown / J
                state.step_slice(-10)
            elif key in ("\x1b[D", "\x1bOD", "a", "A"):    # Left arrow / a
                state.cycle_axis()
            elif key in ("\x1b[C", "\x1bOC", "r", "R"):    # Right arrow / r
                state.rotate_cw()
            elif key in ("c", "C"):
                state.cycle_contrast()
            elif key in ("i", "I"):
                state.toggle_invert()
            elif key in ("t", "T"):
                state.toggle_truecolor()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, orig_attrs)
        signal.signal(signal.SIGWINCH, prev_winch)
        # Re-enable line-wrap, show cursor, restore normal terminal screen
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Mode 2: Cleaned-Up Matplotlib GUI Viewer (`--gui`)
# ---------------------------------------------------------------------------
def run_matplotlib_viewer(state: SliceState) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(state.title)

    rgb, _, _ = state.current_slice_rgb_uint8()
    im_artist = ax.imshow(rgb)

    def _refresh() -> None:
        arr, s_mean, s_std = state.current_slice_rgb_uint8()
        h, w, _ = arr.shape
        im_artist.set_data(arr)
        im_artist.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        c_name, _, _ = CONTRAST_PRESETS[state.contrast_idx]
        ax.set_title(f"{state.title}\n{state.meta}", fontsize=10)
        ax.set_ylabel(f"{AXIS_NAMES[state.dim]} — Slice {state.cur_index + 1}/{state.num_slices}")
        ax.set_xlabel(
            f"Contrast: {c_name} | μ={s_mean:.3f} σ={s_std:.3f} | ↑/↓ slice, ← axis, → rot, c contrast, i invert"
        )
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
    parser.add_argument("--rg", action="store_true", help="Place up to 3 grayscale volumes into R/G/B channels.")
    parser.add_argument("--rand", action="store_true", help="Shuffle slice order along axis 2.")
    parser.add_argument("--title", default="", type=str, help="Custom display title.")
    parser.add_argument("--gui", action="store_true", help="Open Matplotlib desktop GUI window instead of terminal.")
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