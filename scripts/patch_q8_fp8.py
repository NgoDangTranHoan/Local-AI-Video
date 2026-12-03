from __future__ import annotations

import sysconfig
from pathlib import Path


package_file = (
    Path(sysconfig.get_paths()["purelib"])
    / "q8_kernels"
    / "modules"
    / "linear.py"
)
source = package_file.read_text(encoding="utf-8")
marker = "# LOCAL COMPAT: accept Q8 integration's legacy linear arguments."
if marker in source:
    print(f"FP8Linear compatibility patch already applied: {package_file}")
    raise SystemExit(0)

class_marker = "class FP8Linear(nn.Module):"
if source.count(class_marker) != 1:
    raise RuntimeError(f"Cannot find FP8Linear class in {package_file}")

prefix, fp8_source = source.split(class_marker, 1)
old = """    def forward(self, x, x_scales=None, out_dtype=None):
        if out_dtype is None:
            out_dtype = x.dtype
        return fp8_linear_func(
            x,
            self.weight.data,
            self.bias.data if self.bias is not None else None,
            out_dtype,
            self.use_hadamard,
        )
"""
new = """    def forward(self, x, x_scales=None, *compat_args, out_dtype=None):
        # LOCAL COMPAT: accept Q8 integration's legacy linear arguments.
        # The integration passes optional bool switches and an output dtype;
        # this FP8 implementation only needs the dtype and ignores those switches.
        for argument in compat_args:
            if isinstance(argument, type(x.dtype)):
                out_dtype = argument
        if isinstance(out_dtype, bool):
            out_dtype = None
        if out_dtype is None:
            out_dtype = x.dtype
        return fp8_linear_func(
            x,
            self.weight.data,
            self.bias.data if self.bias is not None else None,
            out_dtype,
            self.use_hadamard,
        )
"""
if fp8_source.count(old) != 1:
    raise RuntimeError(f"Unexpected FP8Linear.forward implementation in {package_file}")

fp8_source = fp8_source.replace(old, new, 1)
package_file.write_text(prefix + class_marker + fp8_source, encoding="utf-8")
print(f"Patched FP8Linear compatibility in {package_file}")
