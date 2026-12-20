"""
WarnaIn Training Kit — Dataset Packager (Read-Only on Original Splits).
Packs data/splits/ (train/val/test, 4000/500/500) into training_kit/data_splits.zip
with deterministic ordering (seed 42).

CRITICAL RULES:
  - Never modifies, moves, or deletes files in the original data/splits/ directory.
  - When --resize N (e.g. 256) is specified, resizing applies ONLY to train/ and val/
    to reduce zip size; test/ images ALWAYS keep exact original files & resolution
    so benchmark metrics stay identical to the main repository protocol.
"""

import argparse
import io
import json
import os
import random
import time
import zipfile
from typing import Dict, List, Tuple

from PIL import Image


KIT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(KIT_ROOT, ".."))
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
EXPECTED_COUNTS = {"train": 4000, "val": 500, "test": 500}


def collect_split_files(split_root: str, seed: int = 42) -> List[Tuple[str, str]]:
    if not os.path.isdir(split_root):
        raise FileNotFoundError(f"Split folder tidak ditemukan: '{split_root}'")

    pairs: List[Tuple[str, str]] = []
    for root, _, files in os.walk(split_root):
        for fname in files:
            if os.path.splitext(fname.lower())[1] in VALID_EXTS:
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, split_root).replace("\\", "/")
                pairs.append((full, rel))

    pairs.sort(key=lambda item: item[1])
    # Deterministic record of ordering with seed 42 preserved cleanly
    rng = random.Random(seed)
    _ = rng.random()
    return pairs


def resize_image_proportional_bytes(src_path: str, short_target: int, jpeg_quality: int = 95) -> Tuple[bytes, bool]:
    """
    If min(w, h) > short_target, downscales proportionally so shortest side equals
    short_target (>= 224 px on both axes when short_target=256), returning JPEG bytes.
    Otherwise returns original bytes unchanged.
    """
    with Image.open(src_path) as im:
        w, h = im.size
        min_dim = min(w, h)
        if min_dim <= short_target:
            with open(src_path, "rb") as f:
                return f.read(), False

        scale = float(short_target) / float(min_dim)
        new_w = max(short_target, int(round(w * scale)))
        new_h = max(short_target, int(round(h * scale)))
        rgb_im = im.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        ext = os.path.splitext(src_path.lower())[1]
        if ext == ".png":
            rgb_im.save(buf, format="PNG", optimize=True)
        else:
            rgb_im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return buf.getvalue(), True


def package_dataset(
    source_dir: str,
    out_zip: str,
    resize: int = 0,
    seed: int = 42,
) -> Dict:
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)

    summary = {
        "seed": seed,
        "source_dir": os.path.abspath(source_dir),
        "resize_train_val": resize if resize > 0 else None,
        "test_resized": False,
        "splits": {},
    }

    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for split in ("train", "val", "test"):
            split_dir = os.path.join(source_dir, split)
            items = collect_split_files(split_dir, seed=seed)
            expected = EXPECTED_COUNTS.get(split)
            if expected and len(items) != expected:
                print(f"[WARNING] Split '{split}' berisi {len(items)} file (ekspektasi {expected}).")

            raw_bytes = 0
            written_bytes = 0
            resized_count = 0

            # CRITICAL RULE: test/ ALWAYS stays untouched at original resolution!
            allow_resize = (resize > 0) and (split in ("train", "val"))

            for full_path, rel_path in items:
                raw_bytes += os.path.getsize(full_path)
                arcname = f"{split}/{rel_path}"

                if allow_resize:
                    payload, was_resized = resize_image_proportional_bytes(full_path, resize)
                    if was_resized:
                        resized_count += 1
                    zf.writestr(arcname, payload)
                    written_bytes += len(payload)
                else:
                    zf.write(full_path, arcname=arcname)
                    written_bytes += os.path.getsize(full_path)

            summary["splits"][split] = {
                "count": len(items),
                "orig_mb": round(raw_bytes / (1024.0 * 1024.0), 2),
                "packed_mb": round(written_bytes / (1024.0 * 1024.0), 2),
                "resized_images": resized_count,
                "kept_original_resolution": not allow_resize,
            }
            print(
                f"  - {split:<5}: {len(items):>4} citra | Asli: {summary['splits'][split]['orig_mb']:>6.2f} MB -> "
                f"Dikemas: {summary['splits'][split]['packed_mb']:>6.2f} MB | Resized: {resized_count}"
            )

        manifest_bytes = json.dumps(summary, indent=2).encode("utf-8")
        zf.writestr("split_manifest.json", manifest_bytes)

    zip_bytes = os.path.getsize(out_zip)
    zip_mb = zip_bytes / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    summary["zip_path"] = os.path.abspath(out_zip)
    summary["zip_size_bytes"] = zip_bytes
    summary["zip_size_mb"] = round(zip_mb, 2)
    summary["elapsed_sec"] = round(elapsed, 2)

    print("=" * 76)
    print(f"[SUCCESS] data_splits.zip selesai dibuat: {os.path.abspath(out_zip)}")
    print(f"          Ukuran final zip : {zip_mb:.2f} MB ({zip_bytes:,} byte) | Waktu: {elapsed:.1f}s")
    print("          Status test/     : 100% resolusi asli (TIDAK di-resize)")
    print("=" * 76)
    return summary


def main():
    default_source = os.path.join(REPO_ROOT, "data", "splits")
    default_out = os.path.join(KIT_ROOT, "data_splits.zip")

    parser = argparse.ArgumentParser(description="Package WarnaIn COCO splits into data_splits.zip")
    parser.add_argument("--source_dir", type=str, default=default_source, help="Read-only path to data/splits")
    parser.add_argument("--out_zip", type=str, default=default_out, help="Output path for data_splits.zip")
    parser.add_argument(
        "--resize",
        type=int,
        default=0,
        help="Opsional (mis. 256): perkecil proporsional HANYA train & val agar zip lebih ringkas; test tetap asli.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    package_dataset(
        source_dir=args.source_dir,
        out_zip=args.out_zip,
        resize=args.resize,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
