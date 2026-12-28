#!/usr/bin/env python3
"""Download selected official RoboBenchMart LFS assets on the 6 relay."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote


PRODUCTS = {
    "ace.glb",
    "banania_boite_en_tole.glb",
    "boite_biscuiits_oreo__oreo_cookies_box_rotated.glb",
    "cereal_-_honey_star.glb",
    "coffeePackaging.glb",
    "duff_can_rotated.glb",
    "fanta_naranja_2l_rotated.glb",
    "monster_energy_drink_rotated.glb",
    "macha_green_tea_pocky.glb",
    "lit_energy_-_energy_drink_by_mikhail_litvin_rotated.glb",
    "dish_detergent.glb",
    "milk_carton_1.glb",
    "oat_milk_oatly_rotated.glb",
    "milk_carton_2_rotated.glb",
    "nestle_fitness_chocolate_cereal_box_rotated.glb",
    "nivea_-_c_milk_oleo_de_amendoas_rotated.glb",
    "snacksinabox.glb",
    "vanish_remover.glb",
}
FIXTURES = {
    "shelf_woodenglb.glb",
    "shelf_woodenglb_low_res.glb",
    "shelf_metal.glb",
    "shelf_metal_low_poly.glb",
    "double_metal_shelf.glb",
    "store_mini_shelf_one_sided.glb",
    "store_mini_shelf_two_sided.glb",
    "pile_of_pallets.glb",
    "pallets_and_boxes.glb",
    "smallShoppingCart2.glb",
    "shoppingCart.glb",
    "square_light_led_panel.glb",
    "door_yellow.glb",
    "showcase.glb",
}
DIRECTORIES = {"textures", "food_showcase", "fridge_urdf", "fake_shelves"}
BASE_URL = "https://hf-mirror.com/datasets/emb-ai/RoboBenchMart_assets/resolve/main/"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def selected(path: Path) -> bool:
    parts = path.parts
    if parts[0] in DIRECTORIES:
        return True
    if len(parts) == 2 and parts[0] == "preprocessed":
        return parts[1] in PRODUCTS
    return len(parts) == 1 and parts[0] in FIXTURES


def download(source_root: Path, output_root: Path, relative: Path) -> tuple[str, str]:
    source = source_root / relative
    destination = output_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    pointer = source.read_bytes()
    if not pointer.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        if not destination.exists() or digest(destination) != digest(source):
            shutil.copy2(source, destination)
        return str(relative), "ordinary_file"
    lines = dict(line.split(" ", 1) for line in pointer.decode().splitlines()[1:])
    expected = lines["oid"].removeprefix("sha256:")
    expected_size = int(lines["size"])
    if destination.exists() and destination.stat().st_size == expected_size:
        if digest(destination) == expected:
            return str(relative), "verified_existing"
    temporary = destination.with_name(destination.name + ".part")
    url = BASE_URL + quote(relative.as_posix(), safe="/")
    for attempt in range(3):
        command = [
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--retry", "5", "--retry-all-errors", "--retry-delay", "2",
            "--connect-timeout", "20", "--max-time", "600",
            "--continue-at", "-", "--output", str(temporary), url,
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0 and temporary.stat().st_size == expected_size:
            if digest(temporary) == expected:
                temporary.replace(destination)
                return str(relative), "downloaded_sha256_ok"
        if attempt == 2:
            raise RuntimeError(f"{relative}: curl={result.returncode}, {result.stderr[-300:]}")
        if result.returncode == 33 and temporary.exists():
            temporary.unlink()
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path.home() / "robot/RoboBenchMart_assets_lfs")
    parser.add_argument("--output", type=Path, default=Path.home() / "robot/RoboBenchMart_assets_selected")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(path.relative_to(args.source) for path in args.source.rglob("*") if path.is_file() and selected(path.relative_to(args.source)))
    sizes = sum(int((args.source / path).read_text().split("size ")[-1]) for path in paths if (args.source / path).read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1\n"))
    print(f"selected={len(paths)} bytes={sizes}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, args.source, args.output, path): path for path in paths}
        for future in concurrent.futures.as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception as error:
                print(f"FAILED {futures[future]}: {error}", flush=True)


if __name__ == "__main__":
    main()
