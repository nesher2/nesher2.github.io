import onnx
from onnx import helper, TensorProto


def main() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    n1 = helper.make_node("AddScalar", ["x"], ["x1"], domain="cuda.simple", scalar=3.0)
    n2 = helper.make_node("MulScalar", ["x1"], ["y"], domain="cuda.simple", scalar=0.5)

    graph = helper.make_graph([n1, n2], "cuda_simple_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("cuda.simple", 1)])
    onnx.save(model, "cuda_simple_ops.onnx")


if __name__ == "__main__":
    main()
