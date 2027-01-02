"""The `mulbio` inference command: generate, encode and translate between modalities.

Covers three jobs from one flag set:

    mulbio --seed 42 --out-age 5 --image -o brain.nii.gz
        sample a latent, roll it to age 5, decode a volume

    mulbio --genomics sample.vcf.gz --image --out-age 60 -o brain.nii.gz
        encode a genome, project into Z, roll to age 60, decode a volume

    mulbio --genomics sample.vcf.gz --ehr-tab -o labs.json
        same path, tabular decoder

Untrained components are refused by default. Decoding random weights produces a file that
looks exactly like a model output and is not one, so `--allow-untrained` is required to
proceed and every output records which components were real.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from mulbio.device import configure_backend, resolve_device
from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.inputs import NIFTI_SUFFIXES, MissingImagingDependency, require_nibabel
from mulbio.pipeline import (
    DECODER_IDS,
    LoadedModels,
    check_mahalanobis,
    decode_modality,
    encode_modality,
    load_models,
    project_to_shared,
    roll_to_age,
    sample_prior_latent,
)

TARGET_FLAGS = {
    "image": "im",
    "ehr_tab": "ehr_tab",
    "ehr_txt": "ehr_txt",
    "genome": "gen",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mulbio",
        description="Generate, encode and translate patient data through the shared latent space.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  mulbio --seed 42 --out-age 5 --image -o brain.nii.gz\n"
            "  mulbio --genomics sample.vcf.gz --image --out-age 60 -o brain.nii.gz\n"
            "  mulbio --genomics sample.vcf.gz --ehr-tab -o labs.json\n"
            "  mulbio --input scan.nii.gz --age 40 --out-age 55 -o aged.nii.gz\n"
        ),
    )
    src = p.add_argument_group("input (omit all for unconditional generation)")
    src.add_argument(
        "--genomics",
        type=Path,
        help="VCF/.npz/.pt/.tsv of variant positions and dosages.",
    )
    src.add_argument("--input", type=Path, help="Input NIfTI/.npy/.pt volume.")
    src.add_argument(
        "--ehr-tab-input", type=Path, help="Tabular trajectory (.pt/.csv/.tsv)."
    )
    src.add_argument(
        "--sample", type=str, default=None, help="Sample ID within a multi-sample VCF."
    )
    src.add_argument(
        "--grammar",
        type=Path,
        default=None,
        help="Optional compiled Set-BPE grammar (`gen_grammar_compiled.pt`); auto-discovered when omitted.",
    )
    src.add_argument(
        "--cadd",
        type=str,
        default=None,
        help="Optional CADD TSV path or Hugging Face spec ('hf', 'hf:<org>/<repo>[:<file>]').",
    )

    tgt = p.add_argument_group("output modality (choose one)")
    tgt.add_argument("--image", action="store_true", help="Decode a 3D volume.")
    tgt.add_argument(
        "--ehr-tab", action="store_true", help="Decode structured labs/vitals as JSON."
    )
    tgt.add_argument(
        "--ehr-txt", action="store_true", help="Decode a clinical note."
    )
    tgt.add_argument(
        "--genome", action="store_true", help="Decode a genomic window set."
    )
    tgt.add_argument(
        "--latent",
        action="store_true",
        help="Write the shared latent only, no decoder.",
    )

    p.add_argument("-o", "--output", type=Path, required=True, help="Output path.")
    p.add_argument(
        "--age", type=float, default=None, help="Age of the input, in years."
    )
    p.add_argument("--out-age", type=float, default=None, help="Target age, in years.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument(
        "--mahalanobis-threshold",
        type=float,
        default=18.0,
        help="Maximum in-distribution Mahalanobis distance before warning (default: 18.0).",
    )

    w = p.add_argument_group("weights")
    w.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Local directory of <model-id>.safetensors.",
    )
    w.add_argument(
        "--procrustes",
        type=Path,
        default=None,
        help="Optional Stage 1.5 Procrustes rotation checkpoint (.pt or .safetensors); auto-discovered in --weights when omitted.",
    )
    w.add_argument(
        "--cache-dir", type=Path, default=None, help="Hugging Face cache directory."
    )
    w.add_argument("--offline", action="store_true", help="Never reach the network.")
    w.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Proceed with randomly initialised components; output is labelled as such.",
    )
    w.add_argument(
        "--device", default="auto", help="auto picks CUDA, then Apple MPS, then CPU."
    )
    w.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
    w.add_argument(
        "--grid", type=int, default=64, help="Cubic grid for imaging output."
    )
    p.add_argument(
        "--json-meta", action="store_true", help="Also write <output>.meta.json."
    )
    return p


def _resolve_target(args: argparse.Namespace) -> str:
    chosen = [m for flag, m in TARGET_FLAGS.items() if getattr(args, flag)]
    if args.latent:
        chosen.append("latent")
    if len(chosen) > 1:
        raise SystemExit(f"error: choose exactly one output modality, got {chosen}")
    if chosen:
        return chosen[0]
    suffix = "".join(args.output.suffixes).lower()
    if suffix in (".nii", ".nii.gz"):
        return "im"
    if suffix == ".json":
        return "ehr_tab"
    if suffix in (".npy", ".pt"):
        return "latent"
    raise SystemExit(
        "error: no output modality given and none inferable from the extension; "
        "pass --image, --ehr-tab, --ehr-txt, --genome or --latent"
    )


def _resolve_source(args: argparse.Namespace) -> tuple[str | None, Path | None]:
    given = [
        ("gen", args.genomics),
        ("im", args.input),
        ("ehr_tab", args.ehr_tab_input),
    ]
    present = [(m, p) for m, p in given if p is not None]
    if len(present) > 1:
        raise SystemExit(f"error: one input at a time, got {[m for m, _ in present]}")
    if not present:
        return None, None
    modality, path = present[0]
    if not (path.is_file() or (modality == "gen" and path.is_dir())):
        raise SystemExit(f"error: input not found: {path}")
    return modality, path


def _write_volume(
    tensor: torch.Tensor, out: Path, affine: torch.Tensor | None, description: str
) -> None:
    arr = tensor.squeeze().detach().cpu().numpy()
    if out.name.lower().endswith(NIFTI_SUFFIXES):
        import numpy as np

        nib = require_nibabel(f"Writing {out.name}")
        aff = (
            np.eye(4, dtype="float32")
            if affine is None
            else affine.detach().cpu().numpy()
        )
        img = nib.Nifti1Image(arr.astype("float32"), aff)
        # Stamp provenance into the header so it survives being copied out of context.
        img.header["descrip"] = description[:80].encode("utf-8")
        nib.save(img, str(out))
    else:
        import numpy as np

        np.save(out, arr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = _resolve_target(args)
    source_mod, source_path = _resolve_source(args)

    # Fail fast: loading weights and decoding only to die at write time wastes the work.
    nifti_paths = [args.output] + (
        [source_path] if source_mod == "im" and source_path else []
    )
    if any(str(p).lower().endswith(NIFTI_SUFFIXES) for p in nifti_paths):
        try:
            require_nibabel("NIfTI input/output")
        except MissingImagingDependency as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3

    needed_decoders: tuple[str, ...] = () if target == "latent" else (target,)
    needed_encoders = (source_mod,) if source_mod else ()
    device = resolve_device(args.device)
    configure_backend(device)
    models: LoadedModels = load_models(
        modalities=needed_encoders,
        decoders=needed_decoders,
        weights_dir=args.weights,
        cache_dir=args.cache_dir,
        device=str(device),
        latent_dim=args.latent_dim,
        im_grid=args.grid,
        offline=args.offline,
        procrustes_path=args.procrustes,
    )
    status = models.status

    if not status.fully_pretrained and not args.allow_untrained:
        print("error: some components have no pretrained weights.\n", file=sys.stderr)
        for slot, why in sorted(status.errors.items()):
            print(f"  {slot}: {why}", file=sys.stderr)
        print(
            "\nDecoding randomly initialised weights produces a file shaped like a real result\n"
            "that carries no information. Supply --weights DIR with local checkpoints, or pass\n"
            "--allow-untrained to continue with the output explicitly labelled.",
            file=sys.stderr,
        )
        return 2
    if status.untrained:
        print(
            f"WARNING: untrained components in use: {', '.join(sorted(status.untrained))}",
            file=sys.stderr,
        )
        print("WARNING: output is NOT a meaningful prediction.", file=sys.stderr)

    affine = None
    if source_mod is None:
        z = sample_prior_latent(
            models.shared, args.latent_dim, args.seed, models.device
        )
        provenance_source = f"prior sample (seed {args.seed})"
    else:
        from mulbio import inputs as io_mod

        if source_mod == "gen":
            gen_enc = models.encoders.get("gen")
            enc_ntv3_dim = int(getattr(gen_enc, "ntv3_dim", 0) or 0) or None
            payload = io_mod.read_genomics(
                source_path,  # type: ignore[arg-type]
                sample=args.sample,
                grammar_path=args.grammar,
                cadd_path=args.cadd,
                weights_dir=args.weights,
                cache_dir=args.cache_dir,
                offline=args.offline,
                ntv3_dim=enc_ntv3_dim,
            )
        elif source_mod == "im":
            payload = io_mod.read_imaging(source_path, grid=args.grid)  # type: ignore[arg-type]
            affine = payload.get("affine")
        else:
            payload = io_mod.read_ehr_tab(source_path)  # type: ignore[arg-type]
        z_mod = encode_modality(models, source_mod, payload)
        z = project_to_shared(models, source_mod, z_mod)
        provenance_source = f"{source_mod} encoder on {source_path.name}"  # type: ignore[union-attr]

    z = roll_to_age(models, z, from_age=args.age, to_age=args.out_age)

    maha = check_mahalanobis(models, z, threshold=args.mahalanobis_threshold)
    if maha is not None and not maha["in_distribution"]:
        print(
            f"WARNING: latent is out-of-distribution "
            f"(Mahalanobis distance {maha['distance']:.4f} > threshold {maha['threshold']:.4f}).",
            file=sys.stderr,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    trained = "PRETRAINED" if status.fully_pretrained else "UNTRAINED-WEIGHTS"
    descrip = f"MulBio {trained} {target} seed={args.seed} age={args.out_age}"

    if target == "latent":
        torch.save(
            {"z": z.cpu(), "mahalanobis": maha, "provenance": status.as_dict()},
            args.output,
        )
    elif target == "im":
        out = decode_modality(
            models, "im", z, seed=args.seed, temperature=args.temperature
        )
        _write_volume(out, args.output, affine, descrip)
    elif target in ("ehr_tab", "gen"):
        out = decode_modality(
            models, target, z, seed=args.seed, temperature=args.temperature
        )
        payload_out: dict[str, Any] = {
            k: v.squeeze(0).tolist()
            for k, v in out.items()
            if isinstance(v, torch.Tensor)
        }
        payload_out["_provenance"] = _provenance(
            args, target, provenance_source, status, mahalanobis=maha
        )
        args.output.write_text(
            json.dumps(payload_out, indent=2) + "\n", encoding="utf-8"
        )
    else:  # ehr_txt
        out = decode_modality(
            models, "ehr_txt", z, seed=args.seed, temperature=args.temperature
        )
        if isinstance(out, dict) and "text" in out:
            if args.output.suffix.lower() in {".txt", ".md"}:
                args.output.write_text(str(out["text"][0]) + "\n", encoding="utf-8")
            else:
                payload_txt: dict[str, Any] = {
                    "text": out["text"][0],
                    "token_ids": out["token_ids"].squeeze(0).tolist(),
                    "_provenance": _provenance(
                        args, target, provenance_source, status, mahalanobis=maha
                    ),
                }
                args.output.write_text(
                    json.dumps(payload_txt, indent=2) + "\n", encoding="utf-8"
                )
        else:
            torch.save(
                {"embedding": out.cpu(), "mahalanobis": maha, "provenance": status.as_dict()},
                args.output,
            )

    if args.json_meta or target == "im":
        meta_path = Path(str(args.output) + ".meta.json")
        meta_path.write_text(
            json.dumps(
                _provenance(args, target, provenance_source, status, mahalanobis=maha),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(f"[mulbio] {trained} | {target} <- {provenance_source} -> {args.output}")
    print(f"[mulbio] weights: {status.summary()}")
    return 0


def _provenance(
    args: argparse.Namespace,
    target: str,
    source: str,
    status: Any,
    *,
    mahalanobis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    if not status.fully_pretrained:
        warnings.append(
            "One or more components were randomly initialised. This output is not a "
            "meaningful prediction and must not be interpreted as patient data."
        )
    if mahalanobis is not None and not mahalanobis["in_distribution"]:
        warnings.append(
            f"Latent is out-of-distribution (Mahalanobis distance "
            f"{mahalanobis['distance']:.4f} > threshold {mahalanobis['threshold']:.4f})."
        )
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_modality": target,
        "decoder": DECODER_IDS.get(target),
        "source": source,
        "seed": args.seed,
        "age_in_years": args.age,
        "age_out_years": args.out_age,
        "is_real_prediction": bool(status.fully_pretrained),
        "mahalanobis": mahalanobis,
        "weights": status.as_dict(),
        "warning": " ".join(warnings) if warnings else None,
    }


if __name__ == "__main__":
    raise SystemExit(main())
