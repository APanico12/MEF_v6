"""10_sync_paper - copy the generated LaTeX tables into paper/tables/ (the paper and the SI \\input them).

Figures are already copied to paper/img/ and paper/SI_img/ by the scripts that draw them.
"""
import shutil

from mef.data import ROOT, load_config


def main():
    cfg = load_config()
    src = ROOT / cfg["paths"]["output"] / "tables"
    dst = ROOT / "paper" / "tables"
    dst.mkdir(exist_ok=True)
    n = 0
    for f in list(src.glob("*.tex")) + list((src / "si").glob("*.tex")):
        shutil.copyfile(f, dst / f.name)
        n += 1
    print(f"copied {n} tables to {dst}")


if __name__ == "__main__":
    main()
