"""Offline, manual release entry point. No training, calibration fit or upload."""
from cp20_cp21a import OUT as OLD, REG, cp_input, aligned, context
from cp20_cp21a_package import package
from cp20_cp21b import OUT, Pool, inputs, predict, read_json


def build(sizes, recipe):
    ids = sorted(sizes)
    if recipe["point"] != [1.5, .5] or recipe["prune"] is not False:
        raise ValueError("Unexpected CP21b weights or pruning")
    if len(ids) != 1000 or (recipe["vlm_alpha"], recipe["cross_alpha"]) != (.2, .05):
        raise ValueError("Unexpected image count or area recipe")
    pool = Pool(sizes, inputs("test1000", ids), True)
    raw, atoms = predict(pool, ids, 5, recipe["point"], recipe["prune"])
    xy = recipe["calibration"]
    leg = aligned(raw, ids, xy["source"], xy["target"])
    tm, cp = read_json(REG/"teammate/test1000.json"), cp_input(ids, True)
    failed = []
    for key, name in (("r", "vlm"), ("s", "3way")):
        folder = OUT/"packages"/name
        result = package(key, sizes, raw, atoms, leg, tm, cp, folder=folder,
                         anchor=OLD/("cp20"+key)/"results.zip", recipe=recipe)
        if not all(result["gates"].values()):
            failed.append(name)
    if failed:
        raise SystemExit("Review rejected candidates before use: "+", ".join(failed))


if __name__ == "__main__":
    recipe = read_json(OUT/"report.json")["recipe"]
    if recipe["calibration"] != read_json(OLD/"calibration.json")["knots"]["s"]:
        raise ValueError("Expected frozen CP9 calibration from CP20s")
    build(context()[2]["Test1000"], recipe)
