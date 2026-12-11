# Configuration for lit, the LLVM test runner. Every .mlir file in this folder
# is a test: lit runs its "// RUN:" lines, and the test passes if they exit 0.
#   lit -v compiler/rms-dialect/test
import os

import lit.formats

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)

config.name = "rms"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir"]
config.test_source_root = here
# lit writes temporary files next to the tests; keep them in the build folder.
config.test_exec_root = os.path.join(root, "build", "test")

# RUN lines call rms-opt and FileCheck by name, so put both on PATH: rms-opt
# from our build, FileCheck from the LLVM installation.
llvm_bin = os.environ.get("LLVM_TOOLS_DIR", "/opt/homebrew/opt/llvm/bin")
config.environment["PATH"] = os.pathsep.join(
    [os.path.join(root, "build", "rms-opt"), llvm_bin, os.environ["PATH"]]
)
