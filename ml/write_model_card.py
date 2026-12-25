"""
Put measured benchmark numbers on the model card.

  python write_model_card.py results/paper                                  (FairShare-Lite; rewrites MODEL_CARD.md)
  python write_model_card.py results/paper --model-dir models/net-0.1       (the trained model; writes its MODEL_CARD.md)

Run run_benchmark.py first. --method is the name of the model's row in the tables if it is not
"FairShare-Net" (for example the label used in  --model label=folder). Make sure the results folder
was produced with the same model as --model-dir: this script cannot check that.
"""
import argparse
import json
from pathlib import Path

from fairshare_ml import model_card, service


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="output folder of run_benchmark.py")
    parser.add_argument("--model-dir", help="trained model; leave out for FairShare-Lite")
    parser.add_argument("--method", default="FairShare-Net")
    args = parser.parse_args(argv)

    if args.model_dir:
        if not (Path(args.model_dir) / "model.pt").exists():
            parser.error(f"no model.pt in {args.model_dir}")
        target, method = Path(args.model_dir) / "results.json", args.method
        card_file = Path(args.model_dir) / "MODEL_CARD.md"
    else:
        target, method = model_card.LITE_RESULTS, model_card.LITE_METHOD
        card_file = Path(__file__).with_name("MODEL_CARD.md")
    try:
        results = model_card.read_results(args.results, method)
    except ValueError as error:
        parser.error(str(error))
    target.write_text(json.dumps(results, indent=1), encoding="utf-8")

    info = service.model_info(args.model_dir) if args.model_dir else {
        **service.model_info(), "kind": "lite"}
    if args.model_dir and info["kind"] != "net":
        parser.error(f"the model cannot be loaded: {info.get('problem')}")
    card_file.write_text(model_card.render_markdown(model_card.build_model_card(info)), encoding="utf-8")
    print(f"wrote {target} and {card_file}")


if __name__ == "__main__":
    main()
