<div align="center">
  <img src="./icons/logo.png" alt="Luthier Logo" width="100">
</div>

# Luthier

Luthier is a dynamic binary instrumentation framework for writing tools targeting AMD GPU compute applications. It
supports:

- Discovering and analyzing device code that is about to be executed by the GPU.
- Removal/modification/addition of instructions.
- Inserting calls to device instrumentation functions before discovered instructions.
- Querying/modification of the GPU's ISA visible state.

Luthier supports any [ROCm](https://www.amd.com/en/products/software/rocm.html)-backed application 
on Linux. This includes any applications that uses HIP, OpenMP, OpenCL, or even the
[ROCM runtime](https://github.com/RadeonOpenCompute/ROCR-Runtime/) directly. Luthier currently
does not support graphics applications, Windows-based applications, or any application
that uses the `amdgpu` or the `kfd` kernel modules directly to launch work on AMD GPUs.

## How Can I get started?

For more information on how to build, get started, and contribute, see the [documentation](docs) folder.
To report bugs, feel free to file an issue. For feature requests, please open a discussion
in the discussions tab.
