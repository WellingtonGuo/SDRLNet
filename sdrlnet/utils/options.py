"""Safe, relative YAML inheritance with dotted overrides."""

import argparse
from pathlib import Path

import yaml


def merge(parent, changes):
    result = parent.copy()
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_options(path, ancestors=()):
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError(f"Circular YAML inheritance at {path}")
    settings = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    base = settings.pop("_base_", None)
    if base:
        return merge(load_options(path.parent / base, ancestors + (path,)), settings)
    return settings


def options():
    parser = argparse.ArgumentParser(description="SDRLNet training and evaluation")
    parser.add_argument("-opt", required=True, help="Experiment YAML")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    opt = load_options(args.opt)
    for override in args.set:
        dotted, value = override.split("=", 1)
        *parents, field = dotted.split(".")
        node = opt
        for part in parents:
            node = node[part]
        if field not in node:
            raise KeyError(dotted)
        node[field] = yaml.safe_load(value)
    return opt
