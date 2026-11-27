# Import PyTorch.
# We use it to create GPU tensors, allocate memory, and verify the result.
import torch

# Import Triton.
# Provides the JIT compiler, kernel launch interface, and utilities such as cdiv().
import triton

# Import Triton's language module.
# This provides GPU programming primitives such as program_id, arange, load, and store.
import triton.language as tl


# @triton.jit tells Triton that the following function is a GPU kernel.
# Triton compiles this function into GPU machine code when it is first specialized
# and invoked (or explicitly compiled using warmup()).
@triton.jit
def vector_add(
    A,                  # Pointer to the first input tensor in GPU memory.
    B,                  # Pointer to the second input tensor in GPU memory.
    C,                  # Pointer to the output tensor in GPU memory.
    N: tl.constexpr,    # Total number of elements. constexpr = known at compile time.
    BLOCK_SIZE: tl.constexpr,  # Number of elements handled by each Triton program.
):
    # Obtain the ID of the current program along axis 0.
    # Each program receives a different ID: 0, 1, 2, 3, ...
    # This is conceptually similar to identifying a CUDA thread block.
    pid = tl.program_id(0)

    # Generate the element indices handled by this program.
    # For BLOCK_SIZE=256:
    #   pid=0 -> offsets 0..255
    #   pid=1 -> offsets 256..511
    #   pid=2 -> offsets 512..767
    #   pid=3 -> offsets 768..1023
    #
    # tl.arange() creates a Triton tensor of offsets, not a Python list.
    # Triton determines how these values are distributed across GPU lanes.
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Create a validity mask.
    # True means the index is inside the tensor.
    # False means the index is outside the tensor.
    #
    # This protects memory accesses when N is not divisible by BLOCK_SIZE.
    mask = offsets < N

    # Load elements from GPU memory at the calculated offsets.
    # Only positions where mask=True are accessed.
    # For masked-out positions, use 0 instead.
    a = tl.load(A + offsets, mask=mask, other=0)

    # Load corresponding elements from the second input tensor.
    # The same mask ensures that invalid positions are not accessed.
    b = tl.load(B + offsets, mask=mask, other=0)

    # Perform element-wise addition.
    # This is a Triton tensor operation.
    # The compiler maps the operation onto GPU execution lanes.
    c = a + b

    # Write the computed values back to GPU memory.
    # Only valid positions are written.
    tl.store(C + offsets, c, mask=mask)


# This is ordinary Python code, not GPU kernel code.
# It runs on the CPU and prepares the data and kernel launch.
def main():

    # Total number of elements in each input tensor.
    N = 1024

    # Each Triton program handles 256 elements.
    BLOCK_SIZE = 256

    # Create tensor A containing values [0, 1, 2, ..., 1023].
    # device="cuda" places the tensor in GPU memory.
    # dtype=torch.float32 means each element is a 32-bit floating-point value.
    A = torch.arange(N, device="cuda", dtype=torch.float32)

    # Create tensor B containing 1024 elements, all equal to 1.
    # This tensor is also allocated in GPU memory.
    B = torch.ones(N, device="cuda", dtype=torch.float32)

    # Allocate output tensor C on the GPU.
    # empty_like() creates storage with the same shape and dtype as A.
    # Its values are initially uninitialized.
    C = torch.empty_like(A)

    # Calculate the number of Triton programs required.
    #
    # triton.cdiv(1024, 256) = 4
    #
    # Therefore, the GPU will execute four program instances.
    # Each instance processes a different range of offsets.
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    # Compile the Triton kernel without executing it.
    #
    # warmup() specializes the kernel for the supplied arguments and launch grid.
    # It returns a compiled kernel object.
    #
    # We can inspect its generated intermediate representations and metadata.
    compiled = vector_add.warmup(
        A, B, C,          # Tensor arguments: their pointers and types inform compilation.
        N,                # Runtime argument value, specialized as constexpr.
        BLOCK_SIZE=BLOCK_SIZE,  # Compile-time block size.
        grid=grid,        # Defines the number of program instances.
    )

    # Print a heading before displaying compiler output.
    print("\n========== COMPILER STAGES ==========")

    # Iterate over the compiler representations we want to inspect.
    # These are different stages in the compilation pipeline.
    for stage in ["ttir", "ttgir", "llir", "ptx", "sass"]:

        # Print the name of the current compiler stage.
        print(f"\n\n========== {stage.upper()} ==========")

        # Try to retrieve and print the corresponding compiled representation.
        try:
            print(compiled.asm[stage])

        # Some stages may not be available in this environment or toolchain.
        # If the requested stage is missing, report that instead of crashing.
        except KeyError:
            print(f"{stage} is not available in this compilation.")

    # Now actually launch the compiled Triton kernel on the GPU.
    #
    # [grid] specifies the launch grid.
    # Triton executes one program instance for each grid position.
    vector_add[grid](
        A, B, C,
        N,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    # Wait for the GPU to finish executing the kernel.
    # GPU operations are generally asynchronous relative to CPU execution.
    torch.cuda.synchronize()

    # Compare the Triton result against PyTorch's own implementation.
    # This raises an error if the tensors do not match within the default tolerance.
    torch.testing.assert_close(C, A + B)

    # Print execution information after successful validation.
    print("\n========== EXECUTION ==========")

    # Identify the GPU used for execution.
    print("GPU:", torch.cuda.get_device_name(0))

    # Display the first ten output elements.
    # Expected output: [1.0, 2.0, 3.0, ..., 10.0]
    print("Result:", C[:10].tolist())

    # Report that the correctness check passed.
    print("Correctness: PASS")

    # Display the number of Triton program instances launched.
    print("Number of programs:", grid[0])

    # Display the number of registers used per GPU thread by the compiled kernel.
    print("Registers per thread:", compiled.n_regs)

    # Display the amount of shared memory used by the compiled kernel, in bytes.
    print("Shared memory:", compiled.metadata.shared)


# Python executes main() only when this file is run directly.
# Importing this file from another Python module will not automatically run main().
if __name__ == "__main__":
    main()