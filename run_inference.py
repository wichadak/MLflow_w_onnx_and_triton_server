import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient("localhost:8000")

input_data = np.random.rand(1,3,32,32).astype(np.float32)

inputs = httpclient.InferInput("input__0", input_data.shape, "FP32")
inputs.set_data_from_numpy(input_data)

outputs = httpclient.InferRequestedOutput("output__0")

response = client.infer(
    model_name="cifar10_onnx",
    inputs=[inputs],
    outputs=[outputs]
)

result = response.as_numpy("output__0")
print(result)

classes = [
 "airplane","automobile","bird","cat","deer",
 "dog","frog","horse","ship","truck"
]

pred = result.argmax()
print(classes[pred])
