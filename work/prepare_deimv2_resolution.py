"""Create a controlled DEIMv2 resolution experiment without changing data or initialization."""

from pathlib import Path
import argparse

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.imgsz < 128 or args.imgsz % 32 or args.epochs < 2 or args.output.exists():
        parser.error("Use a multiple-of-32 image size, at least two epochs and a new output directory")
    config = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    for split in ("train", "val"):
        dataset = config[f"{split}_dataloader"]["dataset"]
        for operation in dataset["transforms"]["ops"]:
            if operation["type"] == "Resize":
                operation["size"] = [args.imgsz, args.imgsz]
    config["train_dataloader"]["collate_fn"]["base_size"] = args.imgsz
    config["eval_spatial_size"] = [args.imgsz, args.imgsz]
    config["DEIMTransformer"]["eval_spatial_size"] = [args.imgsz, args.imgsz]
    config["output_dir"] = str(args.output / "run")
    assert config["train_dataloader"]["total_batch_size"] == 2
    assert config["val_dataloader"]["total_batch_size"] == 2
    assert config["epoches"] in (4, 8)
    config["epoches"] = args.epochs
    config["flat_epoch"] = args.epochs // 2
    config["train_dataloader"]["collate_fn"]["stop_epoch"] = args.epochs
    args.output.mkdir(parents=True)
    path = args.output / "config.yml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"config={path} imgsz={args.imgsz} batch=2 epochs={config['epoches']}")
    print(f"train_annotations={config['train_dataloader']['dataset']['ann_file']}")
    print(f"val_annotations={config['val_dataloader']['dataset']['ann_file']}")


if __name__ == "__main__":
    main()
