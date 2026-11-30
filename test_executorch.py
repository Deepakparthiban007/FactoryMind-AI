
import torch

from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner
)
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime


class TestModel(torch.nn.Module):
    def forward(self, x, y):
        return x + y


print("Creating test model...")

model = TestModel().eval()

inputs = (
    torch.ones(1),
    torch.ones(1)
)

print("Exporting to ExecuTorch...")

exported = torch.export.export(model, inputs)

et_program = to_edge_transform_and_lower(
    exported,
    partitioner=[XnnpackPartitioner()]
).to_executorch()

with open("test_model.pte", "wb") as f:
    f.write(et_program.buffer)

print("PTE model exported.")

print("Loading ExecuTorch runtime...")

runtime = Runtime.get()
program = runtime.load_program("test_model.pte")
method = program.load_method("forward")

output = method.execute(inputs)[0]

print("Output:", output)

torch.testing.assert_close(output, torch.tensor([2.]))

print("SUCCESS: ExecuTorch XNNPACK is working!")
