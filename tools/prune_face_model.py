#!/usr/bin/env python3
"""Strip the auxiliary training heads from a BiSeNet face-parsing ONNX export.

The CelebAMask-HQ BiSeNet export in `thedemons/mirayu-models` has three
outputs: `output` (the one that matters) plus two auxiliary heads that only
exist to add loss during training. They cost ~23% of inference time and are
thrown away by every consumer, but tract still computes them.

This rewrites the graph keeping only the main output and the initializers that
are still reachable from it.

    ./tools/prune_face_model.py models/bisenet_resnet18.onnx \
                               models/bisenet_resnet18_main.onnx

Measured on a 512x451 portrait: 640 ms -> 491 ms, byte-identical class map.
"""

import argparse
import os
import sys

import onnx
from onnx import helper


def prune(src: str, dst: str) -> None:
    model = onnx.load(src)
    graph = model.graph
    if len(graph.output) < 2:
        print(f"{src}: already has a single output, nothing to do")
        return

    main = graph.output[0].name
    outputs = [o.name for o in graph.output]

    # Walk backwards from the main output to find every node that feeds it.
    needed = {main}
    for node in reversed(list(graph.node)):
        if any(out in needed for out in node.output):
            needed.update(i for i in node.input if i)

    keep = [n for n in graph.node if any(out in needed for out in n.output)]

    # Drop initializers (weights) no surviving node reads. These are the
    # auxiliary heads' convolutions.
    used = {i for n in keep for i in n.input}
    inits = [t for t in graph.initializer if t.name in used]
    dropped_inits = len(graph.initializer) - len(inits)

    new_graph = helper.make_graph(
        keep,
        graph.name,
        list(graph.input),
        [graph.output[0]],
        inits,
    )
    new_model = helper.make_model(
        new_graph,
        opset_imports=model.opset_import,
        producer_name="img2cycle-prune",
    )
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    onnx.save(new_model, dst)

    before, after = os.path.getsize(src), os.path.getsize(dst)
    print(f"outputs: {outputs} -> [{main}]")
    print(f"nodes:   {len(graph.node)} -> {len(keep)}")
    print(f"weights: {len(graph.initializer)} -> {len(inits)} ({dropped_inits} dropped)")
    print(f"size:    {before / 1e6:.2f} MB -> {after / 1e6:.2f} MB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="input ONNX model")
    parser.add_argument("dst", help="output ONNX model")
    args = parser.parse_args()
    try:
        prune(args.src, args.dst)
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
