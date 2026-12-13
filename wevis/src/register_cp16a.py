"""Register the frozen CP14a baseline, its atoms, CP16a and external detector."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from import_module import (coverage, manifests, read_json, predictions, check_rows, check_meta,
                           save, stats, digest)
from eval_module_pool import load_registry

REG = Path("module_registry")
CP14 = Path("runs/cp14a")
CP16 = Path("runs/cp16a/module_export")
DATA = Path(os.environ.get("WEVIS_DATA", "../../data"))
GROUPS = Path("../splits/groups.json")
VIEWS = ("highres", "mirror", "scale1280")
PREFIX = "vlm_cp16a_4b_1920"

def main():
    scenes, sizes = manifests(DATA, GROUPS, Path("split-groups.json"))
    def register(name, val, test, **fields):
        meta = dict(module_id=name, paradigm="vlm_whole", backbone_family=name,
                    area_gate_norm=None, skip_lowres=False, score_type="box_presence",
                    split_alignment="cp6_fold0", sha256={})
        meta.update(fields)
        check_meta(meta)
        with TemporaryDirectory(dir=REG) as tmp:
            stage = Path(tmp)/name
            stage.mkdir()
            for key, rows in (("fold0_val", val), ("test1000", test)):
                coverage(meta, rows, key, scenes, sizes)
                for n, rr in rows.items():
                    check_rows(rr, n)
                file = stage/(key+".json")
                save(file, rows)
                meta["sha256"][file.name] = digest(file)
            meta.update(stats(test, sizes["Test1000"]))
            save(stage/"meta.json", meta)
            target = REG/name
            if target.exists():
                assert read_json(target/"meta.json") == meta
            else:
                stage.rename(target)

    register("cp14a", predictions(CP14/"val"), predictions(CP14/"test"), online_score=.597)
    selected = read_json(CP14/"selected.json")
    for key in selected["weights"]:
        tile = key.endswith("_tiles")
        rows = []
        for split in ("val","test"):
            root = CP14/"atoms"/split
            filename = key+(str(selected["eps"]) if tile else "")+".json"
            names = read_json(root/"manifest.json")["names"]
            rows.append({Path(n).stem:r for n,r in zip(names,read_json(root/filename),strict=True)})
        family = "wevis4" if "wevis4" in key or key in ("epochs6","bidirectional") else ("wevis2" if "wevis2" in key else key.split("_")[-1] if not tile else "gray")
        register(key,*rows, paradigm="vlm_tile" if tile else "vlm_whole", backbone_family=family,
                 area_gate_norm=[0,.005] if tile else None,skip_lowres=tile,
                 score_type="legacy_presence" if key.startswith("legacy_") else "box_presence")
    raw = read_json(Path("runs/cp16a-study/views.json"))
    for filename, sha in read_json(CP16/"meta.json")["sha256"].items():
        assert digest(CP16/filename) == sha
    register(PREFIX, predictions(CP16/"fold0_val.json"), predictions(CP16/"test1000.json"),backbone_family="wevis4")
    for view in VIEWS:
        register(PREFIX+"_"+view,raw["val_"+view],raw["test_"+view],backbone_family="wevis4")
    register("teammate", predictions(Path("runs/pool-regression/tm-nondegenerate.json")),
             predictions(Path("../teammate/results(1).zip")), paradigm="det_rgb_ext",score_type="detector_conf",
             split_alignment="tm_unaligned_29db",validation_cleanup="Four degenerate boxes removed from original xyxy cache")
    load_registry(REG,scenes,sizes)

if __name__ == "__main__":
    main()
