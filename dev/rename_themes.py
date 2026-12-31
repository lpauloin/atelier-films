"""rename_themes.py ROOT : atelier/styles (named after films) becomes atelier/themes (named after the look).

One-off script, kept for the record. Uses the machinery of rename_en.py. The old names stay importable
through atelier/_names.py (`from saga import *`, `import kapa`).
"""

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rename_en

THEMES = {
    "annapurna": "bare",
    "tropique": "bright",
    "saga": "dark_epic",
    "banquise": "white_page",
    "grimoire": "parchment",
    "brousse": "printed_cloth",
    "lamba": "cloth_motifs",
    "roc": "carved_stone",
    "tuf": "rock_windows",
    "roc_galerie": "niche_gallery",
    "mini": "illuminated",
    "pote": "colour_plates",
    "kapa": "ivory_cartouche",
    "viet_a": "lacquer_silk",
    "viet_b": "painted_poster",
    "viet_c": "popup_paper",
    "fil_a": "thread",
    "brique_b": "bricks",
    "temps_c": "light_writing",
    "fil_briques": "thread_bricks",
}


def main(root):
    table = {old: (f"atelier.styles.{old}", f"atelier.themes.{new}") for old, new in THEMES.items()}
    rename_en.PACKAGES = {"styles": "themes"}
    files = [os.path.join(d, f) for top in ("atelier", "tests") for d, _, fs in os.walk(f"{root}/{top}") for f in fs if f.endswith(".py")]
    for f in files:
        if "/tests/montages/" in f:
            continue  # trial montages keep the old flat names on purpose: they prove the aliases
        src = open(f, encoding="utf-8").read()
        new = rename_en.rewrite(src, table)
        if new != src:
            ast.parse(new)
            open(f, "w", encoding="utf-8").write(new)
    for old, new in THEMES.items():
        rename_en.move(root, f"atelier/styles/{old}.py", f"atelier/styles/{new}.py", True)
    rename_en.move(root, "atelier/styles", "atelier/themes", True)
    sys.path.insert(0, root)
    from atelier._names import FRENCH

    for old, new in THEMES.items():
        FRENCH[old] = f"atelier.themes.{new}"
    with open(f"{root}/atelier/_names.py", "w", encoding="utf-8") as out:
        out.write('"""Names from before the translation and the reorganization by function -> module (see dev/rename_en.py, dev/rename_themes.py)."""\n\nFRENCH = {\n')
        for k in sorted(FRENCH):
            out.write(f'    "{k}": "{FRENCH[k]}",\n')
        out.write("}\n")
    print(len(THEMES), "themes renamed")


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
