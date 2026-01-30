"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing - one operation per instruction bundle
        # PREFETCHING OPPORTUNITIES (not implemented due to dependency complexity):
        # 1. Use both load slots (limit: 2) to load 2 node values in parallel
        # 2. Use multiple ALU slots (limit: 12) to compute addresses in parallel
        # 3. Prefetch next chunk's indices/values during hash computation (double buffering)
        # 4. Overlap address computation with memory loads
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_hash_vector(self, val_hash_addr, tmp1, tmp2, hash_consts1, hash_consts3, round, base_i, chunk_size):
        """Vectorized version of build_hash for VLEN elements"""
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            # Vector operations using pre-allocated constants
            slots.append(("valu", (op1, tmp1, val_hash_addr, hash_consts1[val1])))
            slots.append(("valu", (op3, tmp2, val_hash_addr, hash_consts3[val3])))
            slots.append(("valu", (op2, val_hash_addr, tmp1, tmp2)))
            
            # Debug compares for each element
            for vi in range(chunk_size):
                slots.append(("debug", ("compare", val_hash_addr + vi, (round, base_i + vi, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Pause instructions are matched up with yield statements in the reference
        # kernel to let you debug at intermediate steps. The testing harness in this
        # file requires these match up to the reference kernel's yields, but the
        # submission harness ignores them.
        self.add("flow", ("pause",))
        # Any debug engine instruction is ignored by the submission simulator
        self.add("debug", ("comment", "Starting loop"))

        body = []  # array of slots

        # Vector scratch registers (VLEN elements each)
        vec_idx = self.alloc_scratch("vec_idx", VLEN)
        vec_val = self.alloc_scratch("vec_val", VLEN)
        vec_node_val = self.alloc_scratch("vec_node_val", VLEN)
        vec_addr = self.alloc_scratch("vec_addr", VLEN)
        vec_tmp1 = self.alloc_scratch("vec_tmp1", VLEN)
        vec_tmp2 = self.alloc_scratch("vec_tmp2", VLEN)
        vec_tmp3 = self.alloc_scratch("vec_tmp3", VLEN)
        
        # Scalar scratch for base addresses
        tmp_base_idx = self.alloc_scratch("tmp_base_idx")
        tmp_base_val = self.alloc_scratch("tmp_base_val")
        tmp_forest_base = self.alloc_scratch("tmp_forest_base")
        tmp_n_nodes = self.alloc_scratch("tmp_n_nodes")
        # Use separate temp addresses for each vector element to avoid conflicts
        tmp_addrs = [self.alloc_scratch(f"tmp_addr_{i}") for i in range(VLEN)]
        
        # Broadcast constants to vectors
        vec_zero = self.alloc_scratch("vec_zero", VLEN)
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)
        body.append(("valu", ("vbroadcast", vec_zero, zero_const)))
        body.append(("valu", ("vbroadcast", vec_one, one_const)))
        body.append(("valu", ("vbroadcast", vec_two, two_const)))
        
        # Pre-allocate hash constants as vectors
        hash_consts1 = {}
        hash_consts3 = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in hash_consts1:
                hash_consts1[val1] = self.alloc_scratch(f"hash_const1_{val1}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts1[val1], self.scratch_const(val1))))
            if val3 not in hash_consts3:
                hash_consts3[val3] = self.alloc_scratch(f"hash_const3_{val3}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts3[val3], self.scratch_const(val3))))

        for round in range(rounds):
            # Copy round-invariant values from scratch (they're already loaded in init)
            # Use alu to copy scratch values (add with zero)
            body.append(("alu", ("+", tmp_forest_base, self.scratch["forest_values_p"], zero_const)))
            body.append(("alu", ("+", tmp_n_nodes, self.scratch["n_nodes"], zero_const)))
            body.append(("valu", ("vbroadcast", vec_n_nodes, tmp_n_nodes)))
            
            # Process batch in chunks of VLEN
            for chunk_start in range(0, batch_size, VLEN):
                chunk_size = min(VLEN, batch_size - chunk_start)
                base_addr = self.scratch_const(chunk_start)
                
                # Load base addresses for this chunk
                body.append(("alu", ("+", tmp_base_idx, self.scratch["inp_indices_p"], base_addr)))
                body.append(("alu", ("+", tmp_base_val, self.scratch["inp_values_p"], base_addr)))
                
                # Load indices and values in vectors
                body.append(("load", ("vload", vec_idx, tmp_base_idx)))
                body.append(("load", ("vload", vec_val, tmp_base_val)))
                
                # Debug compares for loaded indices and values
                for vi in range(chunk_size):
                    body.append(("debug", ("compare", vec_idx + vi, (round, chunk_start + vi, "idx"))))
                    body.append(("debug", ("compare", vec_val + vi, (round, chunk_start + vi, "val"))))
                
                # Load node values - each has different address, so use scalar loads
                # Compute addresses: forest_values_p + idx for each element
                # PREFETCH OPPORTUNITY: Could compute all addresses first, then load 2 at a time
                # using both load slots (limit: 2), but requires careful dependency tracking
                for vi in range(chunk_size):
                    body.append(("alu", ("+", tmp_addrs[vi], tmp_forest_base, vec_idx + vi)))
                    body.append(("load", ("load", vec_node_val + vi, tmp_addrs[vi])))
                    body.append(("debug", ("compare", vec_node_val + vi, (round, chunk_start + vi, "node_val"))))
                
                # val = myhash(val ^ node_val) - vectorized
                body.append(("valu", ("^", vec_val, vec_val, vec_node_val)))
                body.extend(self.build_hash_vector(vec_val, vec_tmp1, vec_tmp2, hash_consts1, hash_consts3, round, chunk_start, chunk_size))
                
                # Debug compares for hashed values
                for vi in range(chunk_size):
                    body.append(("debug", ("compare", vec_val + vi, (round, chunk_start + vi, "hashed_val"))))
                
                # idx = 2*idx + (1 if val % 2 == 0 else 2) - vectorized
                body.append(("valu", ("%", vec_tmp1, vec_val, vec_two)))
                body.append(("valu", ("==", vec_tmp1, vec_tmp1, vec_zero)))
                body.append(("flow", ("vselect", vec_tmp3, vec_tmp1, vec_one, vec_two)))
                body.append(("valu", ("*", vec_idx, vec_idx, vec_two)))
                body.append(("valu", ("+", vec_idx, vec_idx, vec_tmp3)))
                
                # Debug compares for next indices
                for vi in range(chunk_size):
                    body.append(("debug", ("compare", vec_idx + vi, (round, chunk_start + vi, "next_idx"))))
                
                # idx = 0 if idx >= n_nodes else idx - vectorized
                body.append(("valu", ("<", vec_tmp1, vec_idx, vec_n_nodes)))
                body.append(("flow", ("vselect", vec_idx, vec_tmp1, vec_idx, vec_zero)))
                
                # Debug compares for wrapped indices
                for vi in range(chunk_size):
                    body.append(("debug", ("compare", vec_idx + vi, (round, chunk_start + vi, "wrapped_idx"))))
                
                # Store results back - vectorized
                body.append(("store", ("vstore", tmp_base_idx, vec_idx)))
                body.append(("store", ("vstore", tmp_base_val, vec_val)))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
