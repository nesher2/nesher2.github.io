import numpy as np
import onnxruntime as ort


LIB_PATH = "../build/libonnx_cuda_simple_ops.so"
MODEL_PATH = "cuda_simple_ops.onnx"


def main() -> None:
    options = ort.SessionOptions()
    options.register_custom_ops_library(LIB_PATH)

    providers = [
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(MODEL_PATH, options, providers=providers)

    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    y = session.run(None, {"x": x})[0]

    print("input:", x)
    print("output:", y)


if __name__ == "__main__":
    main()
