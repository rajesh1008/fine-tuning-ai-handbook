"""ONNX graph helpers. Listings stay under 15 lines."""
import torch
import torch.nn as nn

# [listing: logits-wrap]
class LogitsWrapper(nn.Module):
    """Export a causal LM as a logits-only ONNX graph, with no KV cache."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return out.logits
# [/listing]


# [listing: export-logits]
def export_logits(wrapper, path, ids, mask, opset=17):
    """Write a dynamic-axis logits graph for input_ids and attention_mask."""
    torch.onnx.export(
        wrapper, (ids, mask), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch", 1: "seq"}},
        opset_version=opset, dynamo=False,
    )
    return path
# [/listing]


def summarise_ops(graph):
    ops = {}
    for n in graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return ops


# [listing: inspect-graph]
def inspect_graph(model):
    """Count nodes, initializers and operator types in a loaded ONNX model."""
    ops = summarise_ops(model.graph)
    n_init = len(model.graph.initializer)
    opset = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
    return {"ir_version": model.ir_version, "opset": opset,
            "nodes": len(model.graph.node), "initializers": n_init,
            "op_types": len(ops), "ops": ops}
# [/listing]
