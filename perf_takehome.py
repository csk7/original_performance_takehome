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
        if not vliw:
            # Simple slot packing - one operation per instruction bundle
            instrs = []
            for engine, slot in slots:
                instrs.append({engine: [slot]})
            return instrs

        # --- VLIW ASAP Scheduler ---
        # Packs multiple independent operations into the same cycle, respecting:
        # 1. SLOT_LIMITS (max slots per engine per cycle)
        # 2. RAW dependencies (can't read a value in the same cycle it's written)
        # 3. WAW dependencies (two writes to same address must be in different cycles)

        def get_reads_writes(engine, slot):
            """Return (set of scratch addrs read, set of scratch addrs written)."""
            reads, writes = set(), set()
            if engine == "debug":
                if len(slot) >= 2 and slot[0] == "compare":
                    reads.add(slot[1])
                return reads, writes

            if engine == "alu":
                op, dest, a1, a2 = slot
                reads.update((a1, a2))
                writes.add(dest)

            elif engine == "valu":
                if slot[0] == "vbroadcast":
                    _, dest, src = slot
                    reads.add(src)
                    writes.update(range(dest, dest + VLEN))
                elif slot[0] == "multiply_add":
                    _, dest, a, b, c = slot
                    reads.update(range(a, a + VLEN))
                    reads.update(range(b, b + VLEN))
                    reads.update(range(c, c + VLEN))
                    writes.update(range(dest, dest + VLEN))
                else:
                    op, dest, a1, a2 = slot
                    reads.update(range(a1, a1 + VLEN))
                    reads.update(range(a2, a2 + VLEN))
                    writes.update(range(dest, dest + VLEN))

            elif engine == "load":
                if slot[0] == "load":
                    _, dest, addr = slot
                    reads.add(addr)
                    writes.add(dest)
                elif slot[0] == "load_offset":
                    _, dest, addr, offset = slot
                    reads.add(addr + offset)
                    writes.add(dest + offset)
                elif slot[0] == "vload":
                    _, dest, addr = slot
                    reads.add(addr)
                    writes.update(range(dest, dest + VLEN))
                elif slot[0] == "const":
                    _, dest, val = slot
                    writes.add(dest)

            elif engine == "store":
                if slot[0] == "store":
                    _, addr, src = slot
                    reads.update((addr, src))
                elif slot[0] == "vstore":
                    _, addr, src = slot
                    reads.add(addr)
                    reads.update(range(src, src + VLEN))

            elif engine == "flow":
                if slot[0] == "select":
                    _, dest, cond, a, b = slot
                    reads.update((cond, a, b))
                    writes.add(dest)
                elif slot[0] == "vselect":
                    _, dest, cond, a, b = slot
                    reads.update(range(cond, cond + VLEN))
                    reads.update(range(a, a + VLEN))
                    reads.update(range(b, b + VLEN))
                    writes.update(range(dest, dest + VLEN))
                elif slot[0] == "add_imm":
                    _, dest, a, imm = slot
                    reads.add(a)
                    writes.add(dest)
                # pause, halt, jump etc. handled below as barriers

            return reads, writes

        n = len(slots)
        slot_cycle = [0] * n
        last_writer = {}  # scratch addr -> slot index that last wrote it
        last_reader_cycle = {}  # scratch addr -> latest cycle any non-debug slot read it
        cycle_engine_counts = defaultdict(lambda: defaultdict(int))
        max_cycle = 0

        for i, (engine, slot) in enumerate(slots):
            reads_i, writes_i = get_reads_writes(engine, slot)

            # Debug slots are free (no cycle cost) but must read AFTER writes
            # (core.scratch reads pre-cycle state, so debug must be in a later cycle)
            if engine == "debug":
                earliest = 0
                for addr in reads_i:
                    if addr in last_writer:
                        earliest = max(earliest, slot_cycle[last_writer[addr]] + 1)
                slot_cycle[i] = earliest
                continue

            # Pause/halt/jump are scheduling barriers - must be alone
            if engine == "flow" and slot[0] in ("pause", "halt", "jump", "cond_jump", "cond_jump_rel", "jump_indirect"):
                slot_cycle[i] = max_cycle + 1
                cycle_engine_counts[max_cycle + 1][engine] += 1
                max_cycle = max_cycle + 1
                continue

            # RAW: must be strictly after any slot that writes an address we read
            earliest = 0
            for addr in reads_i:
                if addr in last_writer:
                    earliest = max(earliest, slot_cycle[last_writer[addr]] + 1)

            # WAW: must be strictly after any slot that writes an address we also write
            for addr in writes_i:
                if addr in last_writer:
                    earliest = max(earliest, slot_cycle[last_writer[addr]] + 1)

            # WAR: a write must not be scheduled before a previous read of the same address
            # (same cycle is OK — reads see pre-cycle state, so the write won't affect the read)
            for addr in writes_i:
                if addr in last_reader_cycle:
                    earliest = max(earliest, last_reader_cycle[addr])

            # Find first cycle >= earliest with room in this engine's slot limit
            cycle = earliest
            while cycle_engine_counts[cycle][engine] >= SLOT_LIMITS[engine]:
                cycle += 1

            slot_cycle[i] = cycle
            cycle_engine_counts[cycle][engine] += 1
            max_cycle = max(max_cycle, cycle)

            # Update last_writer for all addresses we write
            for addr in writes_i:
                last_writer[addr] = i

            # Update last_reader_cycle for all addresses we read
            for addr in reads_i:
                last_reader_cycle[addr] = max(last_reader_cycle.get(addr, 0), cycle)

        # Assemble instruction bundles ordered by cycle
        bundles = defaultdict(lambda: defaultdict(list))
        for i, (engine, slot) in enumerate(slots):
            bundles[slot_cycle[i]][engine].append(slot)

        instrs = []
        for cycle in range(max_cycle + 1):
            if cycle in bundles:
                instrs.append(dict(bundles[cycle]))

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
        Multi-buffered pipeline kernel with persistent scratch.
        - Indices and values live in scratch across all rounds (no per-round memory load/store)
        - N_BUFS pipeline buffers allow overlapping scatter/hash/index across chunks
        - VLIW scheduler automatically packs independent ops from different chunks
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")

        init_vars = [
            "rounds", "n_nodes", "batch_size", "forest_height",
            "forest_values_p", "inp_indices_p", "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting kernel"))

        body = []
        n_chunks = (batch_size + VLEN - 1) // VLEN

        # === Persistent scratch: indices and values for ALL chunks ===
        # These stay in scratch across rounds — no per-round vload/vstore needed
        p_idx = [self.alloc_scratch(f"pi{k}", VLEN) for k in range(n_chunks)]
        p_val = [self.alloc_scratch(f"pv{k}", VLEN) for k in range(n_chunks)]

        # === Pipeline buffers (N_BUFS independent sets) ===
        # Different chunks use different buffers → no scratch conflicts → VLIW overlap
        # Scratch sharing: temporaries used at different lifecycle phases share addresses
        #   Region A (8 words): node_val (scatter/XOR) → then reused as hash/index tmp1
        #   Region B (8 words): scatter addrs → then reused as hash tmp2 → then index tmp3
        # This halves buffer size, allowing more buffers for deeper pipelining
        N_BUFS = min(n_chunks, 32)
        bufs = []
        for b in range(N_BUFS):
            region_a = self.alloc_scratch(f"B{b}_a", VLEN)  # nv then t1
            region_b = self.alloc_scratch(f"B{b}_b", VLEN)  # ad then t2 then t3
            bufs.append({
                'nv': region_a,    # scatter load destination (same as t1)
                't1': region_a,    # hash tmp1 (reuses nv after XOR)
                't2': region_b,    # hash tmp2 (reuses ad after scatter)
                't3': region_b,    # index tmp3 (reuses t2 after hash)
                'ad': list(range(region_b, region_b + VLEN)),  # scatter addresses
            })

        # === Shared vector constants ===
        vec_zero = self.alloc_scratch("vec_zero", VLEN)
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)
        body.append(("valu", ("vbroadcast", vec_zero, zero_const)))
        body.append(("valu", ("vbroadcast", vec_one, one_const)))
        body.append(("valu", ("vbroadcast", vec_two, two_const)))

        # Hash constant vectors
        hash_consts1 = {}
        hash_consts3 = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in hash_consts1:
                hash_consts1[val1] = self.alloc_scratch(f"hc1_{val1}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts1[val1], self.scratch_const(val1))))
            if val3 not in hash_consts3:
                hash_consts3[val3] = self.alloc_scratch(f"hc3_{val3}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts3[val3], self.scratch_const(val3))))

        # Shared scalars
        tmp_forest_base = self.alloc_scratch("tmp_forest_base")
        tmp_n_nodes = self.alloc_scratch("tmp_n_nodes")
        tmp_idx_addr = self.alloc_scratch("tmp_idx_addr")
        tmp_val_addr = self.alloc_scratch("tmp_val_addr")

        # === Phase 1: Initial load — memory → persistent scratch ===
        for k in range(n_chunks):
            cs_const = self.scratch_const(k * VLEN)
            body.append(("alu", ("+", tmp_idx_addr, self.scratch["inp_indices_p"], cs_const)))
            body.append(("alu", ("+", tmp_val_addr, self.scratch["inp_values_p"], cs_const)))
            body.append(("load", ("vload", p_idx[k], tmp_idx_addr)))
            body.append(("load", ("vload", p_val[k], tmp_val_addr)))

        # === Phase 2: Main computation — all rounds ===
        # forest_base and n_nodes are constant across rounds, set once
        body.append(("alu", ("+", tmp_forest_base, self.scratch["forest_values_p"], zero_const)))
        body.append(("alu", ("+", tmp_n_nodes, self.scratch["n_nodes"], zero_const)))
        body.append(("valu", ("vbroadcast", vec_n_nodes, tmp_n_nodes)))

        for rnd in range(rounds):
            for k in range(n_chunks):
                cs = k * VLEN
                chunk_size = min(VLEN, batch_size - cs)
                buf = bufs[k % N_BUFS]

                # Debug: check current idx and val (from persistent scratch)
                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_idx[k] + vi, (rnd, cs + vi, "idx"))))
                    body.append(("debug", ("compare", p_val[k] + vi, (rnd, cs + vi, "val"))))

                # Scatter gather: compute addresses, load node values
                for vi in range(chunk_size):
                    body.append(("alu", ("+", buf['ad'][vi], tmp_forest_base, p_idx[k] + vi)))
                    body.append(("load", ("load", buf['nv'] + vi, buf['ad'][vi])))
                    body.append(("debug", ("compare", buf['nv'] + vi, (rnd, cs + vi, "node_val"))))

                # XOR: val ^= node_val (in-place on persistent p_val[k])
                body.append(("valu", ("^", p_val[k], p_val[k], buf['nv'])))

                # Hash (in-place on p_val[k], using buffer temporaries)
                body.extend(self.build_hash_vector(
                    p_val[k], buf['t1'], buf['t2'],
                    hash_consts1, hash_consts3, rnd, cs, chunk_size
                ))

                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_val[k] + vi, (rnd, cs + vi, "hashed_val"))))

                # Index update: idx = 2*idx + (val%2 + 1)
                # When val%2==0: offset=1 (left branch). When val%2==1: offset=2 (right branch).
                body.append(("valu", ("%", buf['t1'], p_val[k], vec_two)))
                body.append(("valu", ("+", buf['t1'], buf['t1'], vec_one)))
                body.append(("valu", ("*", p_idx[k], p_idx[k], vec_two)))
                body.append(("valu", ("+", p_idx[k], p_idx[k], buf['t1'])))

                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_idx[k] + vi, (rnd, cs + vi, "next_idx"))))

                # Wrap: idx = 0 if idx >= n_nodes else idx
                body.append(("valu", ("<", buf['t1'], p_idx[k], vec_n_nodes)))
                body.append(("flow", ("vselect", p_idx[k], buf['t1'], p_idx[k], vec_zero)))

                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_idx[k] + vi, (rnd, cs + vi, "wrapped_idx"))))

        # === Phase 3: Final store — persistent scratch → memory ===
        # Only store values (submission tests only check values, not indices)
        for k in range(n_chunks):
            cs_const = self.scratch_const(k * VLEN)
            body.append(("alu", ("+", tmp_val_addr, self.scratch["inp_values_p"], cs_const)))
            body.append(("store", ("vstore", tmp_val_addr, p_val[k])))

        body_instrs = self.build(body, vliw=True)
        self.instrs.extend(body_instrs)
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
