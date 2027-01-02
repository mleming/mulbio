#!/usr/bin/env python3
"""
mulbio/api.py

CLI and Python API for `mulbio` supporting:
  - NIfTI imaging rollouts (`--input`, `--age`, `--out-age`)
  - Demographics & static covariates (`--demo`, `--demographics`)
  - Timestamped tabular inputs with per-measurement ages (`--tab PATH@AGE`)
  - Genomic files (`--genomics`, e.g., .vcf/.vcf.gz/.zarr/.pt)
  - Arbitrary additional modalities (`--extra MODALITY=PATH[@AGE]`)
  - Structured conditioning bundles (`--context-file`)
  - Seeded clinical note or tabular synthesis (`--seed`, `--out-age`)
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch

from mulbio.device import configure_backend, resolve_device
from mulbio.dims import DEFAULT_LATENT_DIM


@dataclass
class TimedInput:
    path: Path
    age: float | None = None
    modality: str = "ehr_tab"


@dataclass
class ConditioningBundle:
    demographics: dict[str, Any] = field(default_factory=dict)
    demographics_path: Path | None = None
    tabular_inputs: list[TimedInput] = field(default_factory=list)
    genomics_inputs: list[Path] = field(default_factory=list)
    extra_inputs: dict[str, list[TimedInput]] = field(default_factory=dict)
    select_fields: list[str] = field(default_factory=list)


@dataclass
class MulbioConfig:
    cache_dir: Path = Path.home() / ".cache" / "mulbio"
    device: str = "auto"
    latent_dim: int = DEFAULT_LATENT_DIM
    ode_steps: int = 8
    genome_build: str = "GRCh38"


def parse_path_at_age(spec: str, *, modality: str = "ehr_tab") -> TimedInput:
    """Parses `PATH@AGE` (e.g. `labs.csv@35.5`) or plain `PATH`."""
    if "@" in spec:
        raw_path, raw_age = spec.rsplit("@", 1)
        try:
            age = float(raw_age)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid age in {spec!r}: {raw_age!r}"
            ) from exc
        return TimedInput(path=Path(raw_path), age=age, modality=modality)
    return TimedInput(path=Path(spec), age=None, modality=modality)


def parse_kv_demo(spec: str) -> tuple[str, Any]:
    """Parses `KEY=VALUE` into typed primitives when possible."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE for --demo, got {spec!r}")
    key, raw_val = spec.split("=", 1)
    key = key.strip()
    val: Any = raw_val.strip()
    low = val.lower()
    if low in {"true", "false"}:
        val = low == "true"
    else:
        try:
            val = int(val)
        except ValueError:
            try:
                val = float(val)
            except ValueError:
                pass
    return key, val


def parse_extra_input(spec: str) -> tuple[str, TimedInput]:
    """Parses `MODALITY=PATH[@AGE]` (e.g. `note=clin_35.txt@35`)."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"Expected MODALITY=PATH[@AGE] for --extra, got {spec!r}"
        )
    modality, rest = spec.split("=", 1)
    modality = modality.strip()
    if not modality:
        raise argparse.ArgumentTypeError(f"Missing modality name in --extra {spec!r}")
    return modality, parse_path_at_age(rest.strip(), modality=modality)


def load_context_bundle(args: argparse.Namespace) -> ConditioningBundle:
    bundle = ConditioningBundle(select_fields=list(args.fields or []))

    if args.context_file is not None:
        raw = json.loads(args.context_file.read_text(encoding="utf-8"))
        bundle.demographics.update(raw.get("demographics", {}))
        if raw.get("demographics_path"):
            bundle.demographics_path = Path(raw["demographics_path"])
        for item in raw.get("tabular", []):
            bundle.tabular_inputs.append(
                TimedInput(
                    path=Path(item["path"]), age=item.get("age"), modality="ehr_tab"
                )
            )
        for g in raw.get("genomics", []):
            bundle.genomics_inputs.append(Path(g))
        for mod, items in raw.get("extra", {}).items():
            bucket = bundle.extra_inputs.setdefault(mod, [])
            for item in items:
                if isinstance(item, dict):
                    bucket.append(
                        TimedInput(
                            path=Path(item["path"]), age=item.get("age"), modality=mod
                        )
                    )
                else:
                    bucket.append(TimedInput(path=Path(item), age=None, modality=mod))
        if raw.get("fields") and not bundle.select_fields:
            bundle.select_fields = list(raw["fields"])

    if args.demographics is not None:
        bundle.demographics_path = args.demographics
    for k, v in args.demo or []:
        bundle.demographics[k] = v

    bundle.tabular_inputs.extend(args.tab or [])
    bundle.genomics_inputs.extend(args.genomics or [])

    for mod, item in args.extra or []:
        bundle.extra_inputs.setdefault(mod, []).append(item)

    return bundle


class MulbioPipeline:
    """
    Modular facade around modality-specific JEPA encoders, the continuous-time
    latent predictor, and optional decoders.
    """

    def __init__(
        self,
        config: MulbioConfig | None = None,
        *,
        im_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        im_decoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        predictor: Callable[..., torch.Tensor] | None = None,
        prior_sampler: Callable[..., torch.Tensor] | None = None,
        note_decoder: (
            Callable[[torch.Tensor, float, ConditioningBundle | None], str] | None
        ) = None,
        tab_decoder: (
            Callable[
                [torch.Tensor, list[str] | None, ConditioningBundle | None],
                dict[str, float],
            ]
            | None
        ) = None,
    ) -> None:
        self.cfg = config or MulbioConfig()
        self.device = resolve_device(self.cfg.device)
        configure_backend(self.device)
        self.im_encoder = im_encoder
        self.im_decoder = im_decoder
        self.predictor = predictor
        self.prior_sampler = prior_sampler
        self.note_decoder = note_decoder
        self.tab_decoder = tab_decoder

    def age_nifti(
        self,
        input_path: str | Path,
        *,
        age_in: float,
        age_out: float,
        output_path: str | Path,
        context: ConditioningBundle | None = None,
        static_values: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
    ) -> Path:
        import nibabel as nib

        if self.im_encoder is None or self.predictor is None or self.im_decoder is None:
            raise RuntimeError(
                "age_nifti requires `im_encoder`, `predictor`, and `im_decoder`."
            )

        # nibabel types load() as FileBasedImage; the spatial API lives on SpatialImage.
        src = cast(Any, nib.load(str(input_path)))
        vol = (
            torch.from_numpy(src.get_fdata(dtype="float32"))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            z_in = self.im_encoder(vol)
            t_in = torch.tensor([float(age_in)], device=self.device)
            t_out = torch.tensor([float(age_out)], device=self.device)
            z_out = self.predictor(
                z_in,
                t_in,
                t_out,
                static_values=(
                    static_values.to(self.device) if static_values is not None else None
                ),
                static_mask=(
                    static_mask.to(self.device) if static_mask is not None else None
                ),
                context=context,
            )
            vol_out = self.im_decoder(z_out).squeeze(0).squeeze(0).cpu().numpy()

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(vol_out, src.affine, src.header), str(out_p))
        return out_p

    def sample_latent(
        self,
        *,
        out_age: float,
        seed: int = 42,
        context: ConditioningBundle | None = None,
    ) -> torch.Tensor:
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        t_out = torch.tensor([float(out_age)], device=self.device)
        if self.prior_sampler is not None:
            with torch.no_grad():
                return self.prior_sampler(t_out, gen, context=context)
        return torch.randn((1, self.cfg.latent_dim), generator=gen, device=self.device)

    def generate_notes(
        self,
        *,
        out_age: float,
        seed: int = 42,
        output_path: str | Path | None = None,
        context: ConditioningBundle | None = None,
    ) -> str:
        if self.note_decoder is None:
            raise RuntimeError(
                "generate_notes needs a note_decoder and none is loaded. Train one with "
                "scripts/train_text_decoder.py and pass --note-decoder-ckpt, or build the "
                "pipeline with note_decoder=load_note_decoder(<path>)."
            )
        z = self.sample_latent(out_age=out_age, seed=seed, context=context)
        with torch.no_grad():
            text = self.note_decoder(z, float(out_age), context)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
        return text

    def query_tabular(
        self,
        *,
        out_age: float,
        seed: int = 42,
        fields: list[str] | None = None,
        context: ConditioningBundle | None = None,
    ) -> dict[str, float]:
        if self.tab_decoder is None:
            raise RuntimeError("query_tabular requires `tab_decoder`.")
        z = self.sample_latent(out_age=out_age, seed=seed, context=context)
        target_fields = (
            fields
            if fields is not None
            else (context.select_fields if context else None)
        )
        with torch.no_grad():
            return self.tab_decoder(z, target_fields, context)


def build_pipeline(
    config: MulbioConfig | None = None,
    *,
    im_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
    im_decoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
    predictor: Callable[..., torch.Tensor] | None = None,
    prior_sampler: Callable[..., torch.Tensor] | None = None,
    note_decoder: (
        Callable[[torch.Tensor, float, ConditioningBundle | None], str] | None
    ) = None,
    tab_decoder: (
        Callable[
            [torch.Tensor, list[str] | None, ConditioningBundle | None],
            dict[str, float],
        ]
        | None
    ) = None,
) -> MulbioPipeline:
    """Construct a `MulbioPipeline` wired with a default `ContinuousTimePredictor`."""
    cfg = config or MulbioConfig()
    if predictor is None:
        from mulbio.models.predictor import ContinuousTimePredictor

        predictor = ContinuousTimePredictor(
            latent_dim=cfg.latent_dim, ode_steps=cfg.ode_steps
        )
    return MulbioPipeline(
        cfg,
        im_encoder=im_encoder,
        im_decoder=im_decoder,
        predictor=predictor,
        prior_sampler=prior_sampler,
        note_decoder=note_decoder,
        tab_decoder=tab_decoder,
    )


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mulbio", description="Cross-modal biomedical JEPA aging & synthesis CLI."
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input NIfTI volume (e.g. mybrain.nii.gz).",
    )
    p.add_argument(
        "--age", type=float, default=None, help="Input subject age in years."
    )
    p.add_argument(
        "--out-age", type=float, required=True, help="Target output age in years."
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Random seed for prior sampling."
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path (.nii.gz, .txt, or .json).",
    )

    # Demographics, timestamped tabular records, genomics, and extra modalities
    p.add_argument(
        "--demo",
        type=parse_kv_demo,
        action="append",
        default=[],
        help="Static demographic KEY=VALUE (repeatable).",
    )
    p.add_argument(
        "--demographics",
        type=Path,
        default=None,
        help="Path to demographics file (.json/.csv/.pt).",
    )
    p.add_argument(
        "--tab",
        type=lambda s: parse_path_at_age(s, modality="ehr_tab"),
        action="append",
        default=[],
        help="Timestamped tabular file as PATH@AGE (repeatable).",
    )
    p.add_argument(
        "--fields",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        help="Comma-separated tabular fields to query/output.",
    )
    p.add_argument(
        "--genomics",
        type=Path,
        action="append",
        default=[],
        help="Genomic file (.vcf/.vcf.gz/.zarr/.pt, repeatable).",
    )
    p.add_argument(
        "--extra",
        type=parse_extra_input,
        action="append",
        default=[],
        help="Additional input MODALITY=PATH[@AGE] (repeatable).",
    )
    p.add_argument(
        "--context-file",
        type=Path,
        default=None,
        help="JSON bundle of demographics, timed tables, genomics, and extra inputs.",
    )
    p.add_argument(
        "--genome-build",
        default="GRCh38",
        help="Reference genome build for VCF/ZARR inputs.",
    )

    p.add_argument(
        "--note-decoder-ckpt",
        type=Path,
        default=None,
        help="Trained LatentTextDecoder, written by scripts/train_text_decoder.py. "
        "Without one, `generate_notes` reports that no decoder is loaded.",
    )
    p.add_argument(
        "--device", default="auto", help="auto picks CUDA, then Apple MPS, then CPU."
    )
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "mulbio")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    context = load_context_bundle(args)
    device = resolve_device(args.device)
    configure_backend(device)
    note_decoder = None
    if getattr(args, "note_decoder_ckpt", None) is not None:
        from mulbio.models.text_decoder import load_note_decoder

        note_decoder = load_note_decoder(args.note_decoder_ckpt, device=device)
    pipe = build_pipeline(
        MulbioConfig(
            cache_dir=args.cache_dir, device=str(device), genome_build=args.genome_build
        ),
        note_decoder=note_decoder,
    )

    if args.input is not None:
        if args.age is None:
            raise SystemExit("Error: --age is required when using --input.")
        pipe.age_nifti(
            args.input,
            age_in=args.age,
            age_out=args.out_age,
            output_path=args.output,
            context=context,
        )
        print(f"[mulbio] Wrote aged volume -> {args.output}")
        return 0

    if args.fields or args.output.suffix.lower() == ".json":
        vals = pipe.query_tabular(
            out_age=args.out_age, seed=args.seed, fields=args.fields, context=context
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(vals, indent=2) + "\n", encoding="utf-8")
        print(f"[mulbio] Wrote tabular query -> {args.output}")
        return 0

    pipe.generate_notes(
        out_age=args.out_age, seed=args.seed, output_path=args.output, context=context
    )
    print(f"[mulbio] Wrote synthetic notes -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
