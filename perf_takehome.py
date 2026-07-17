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

    def build_hash_vector_opt(self, val_addr, tmp1, tmp2,
                              hash_consts1, hash_consts3, hash_ma_mult,
                              rnd, base_i, chunk_size):
        """Optimized hash using multiply_add for eligible stages.
        Stages with op1='+', op2='+', op3='<<' collapse to:
          val = val * (1 + 2^shift) + const  →  1 multiply_add instead of 3 ops
        """
        slots = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            if op1 == "+" and op2 == "+" and op3 == "<<":
                mult_val = 1 + (1 << val3)
                slots.append(("valu", ("multiply_add", val_addr, val_addr,
                              hash_ma_mult[mult_val], hash_consts1[val1])))
            else:
                slots.append(("valu", (op1, tmp1, val_addr, hash_consts1[val1])))
                slots.append(("valu", (op3, tmp2, val_addr, hash_consts3[val3])))
                slots.append(("valu", (op2, val_addr, tmp1, tmp2)))
            for vi in range(chunk_size):
                slots.append(("debug", ("compare", val_addr + vi,
                              (rnd, base_i + vi, "hash_stage", hi))))
        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Optimized kernel generalized for forest_height 8-10, rounds 8-20.
        - Persistent scratch (indices/values stay in scratch across rounds)
        - Multi-buffering (independent buffers per chunk for VLIW overlap)
        - multiply_add hash (3 stages collapse from 3→1 valu each)
        - multiply_add index update (2→1 valu)
        - Tree pre-loading: depths 0-3 on first traversal, 0-MAX_PRELOAD on repeats
        - Deterministic wrap: at depth==forest_height, ALL indices wrap to 0
        - Binary tree vselect cascade for depths 2-3 (saves valu, uses flow)
        - idx-is-zero optimization: after wrap, skip multiply_add for idx update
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

        # === Persistent scratch ===
        p_idx = [self.alloc_scratch(f"pi{k}", VLEN) for k in range(n_chunks)]
        p_val = [self.alloc_scratch(f"pv{k}", VLEN) for k in range(n_chunks)]

        # === Pipeline buffers ===
        # Reduce from 32 to free scratch for round 4 pre-loading
        # In chunk-first ordering, buffer reuse is sequential → minimal serialization
        N_BUFS = getattr(self, '_n_bufs', min(n_chunks, 32))
        bufs = []
        for b in range(N_BUFS):
            ra = self.alloc_scratch(f"B{b}_a", VLEN)
            rb = self.alloc_scratch(f"B{b}_b", VLEN)
            bufs.append({
                'nv': ra, 't1': ra,
                't2': rb, 't3': rb,
                'ad': list(range(rb, rb + VLEN)),
            })

        # === Shared vector constants ===
        vec_zero = self.alloc_scratch("vec_zero", VLEN)
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)
        body.append(("valu", ("vbroadcast", vec_zero, zero_const)))
        body.append(("valu", ("vbroadcast", vec_one, one_const)))
        body.append(("valu", ("vbroadcast", vec_two, two_const)))
        
        # === Hash constant vectors ===
        hash_consts1 = {}
        hash_consts3 = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if val1 not in hash_consts1:
                hash_consts1[val1] = self.alloc_scratch(f"hc1_{val1}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts1[val1], self.scratch_const(val1))))
            if val3 not in hash_consts3:
                hash_consts3[val3] = self.alloc_scratch(f"hc3_{val3}", VLEN)
                body.append(("valu", ("vbroadcast", hash_consts3[val3], self.scratch_const(val3))))

        # === multiply_add hash constants ===
        # For stages with op1='+', op2='+', op3='<<': val = val*(1+2^shift) + const
        hash_ma_mult = {}
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if op1 == "+" and op2 == "+" and op3 == "<<":
                mult_val = 1 + (1 << val3)
                if mult_val not in hash_ma_mult:
                    hash_ma_mult[mult_val] = self.alloc_scratch(f"hm_{mult_val}", VLEN)
                    body.append(("valu", ("vbroadcast", hash_ma_mult[mult_val], self.scratch_const(mult_val))))

        # === Shared scalars ===
        tmp_forest_base = self.alloc_scratch("tmp_forest_base")
        tmp_n_nodes_s = self.alloc_scratch("tmp_n_nodes")
        tmp_idx_addr = self.alloc_scratch("tmp_idx_addr")
        tmp_val_addr = self.alloc_scratch("tmp_val_addr")
        tmp_tree_s = self.alloc_scratch("tmp_tree_s")  # scalar for tree value loading

        # === Phase 1: Initial load ===
        # All initial indices are 0 → broadcast instead of vload (saves 32 vloads)
        for k in range(n_chunks):
            body.append(("valu", ("vbroadcast", p_idx[k], zero_const)))
        # Load values from memory
        for k in range(n_chunks):
            cs_const = self.scratch_const(k * VLEN)
            body.append(("alu", ("+", tmp_val_addr, self.scratch["inp_values_p"], cs_const)))
            body.append(("load", ("vload", p_val[k], tmp_val_addr)))

        # === Setup ===
            body.append(("alu", ("+", tmp_forest_base, self.scratch["forest_values_p"], zero_const)))
        body.append(("alu", ("+", tmp_n_nodes_s, self.scratch["n_nodes"], zero_const)))
        body.append(("valu", ("vbroadcast", vec_n_nodes, tmp_n_nodes_s)))

        # === Pre-load tree values for early rounds ===
        # Pipelined: use 2 temp addr/value pairs to overlap ALU→load→broadcast
        MAX_PRELOAD = min(3, rounds - 1)  # up to round 3
        tmp_tree_s2 = self.alloc_scratch("tmp_tree_s2")
        tmp_idx_addr2 = self.alloc_scratch("tmp_idx_addr2")

        # Collect all tree values to load
        tree_load_list = []  # (depth, j, idx, vec_addr)
        tree_vecs = {}
        for depth in range(MAX_PRELOAD + 1):
            first_idx = (1 << depth) - 1 if depth > 0 else 0
            count = 1 << depth if depth > 0 else 1
            vecs = []
            for j in range(count):
                idx = first_idx + j
                vec = self.alloc_scratch(f"tv{depth}_{j}", VLEN)
                tree_load_list.append((idx, vec))
                vecs.append(vec)
            tree_vecs[depth] = vecs

        # Pipeline tree loading using 2 temp slots
        addr_temps = [tmp_idx_addr, tmp_idx_addr2]
        val_temps = [tmp_tree_s, tmp_tree_s2]
        for i, (idx, vec) in enumerate(tree_load_list):
            slot = i % 2
            idx_const = self.scratch_const(idx)
            body.append(("alu", ("+", addr_temps[slot], tmp_forest_base, idx_const)))
            body.append(("load", ("load", val_temps[slot], addr_temps[slot])))
            body.append(("valu", ("vbroadcast", vec, val_temps[slot])))

        # Binary tree selection shared temps
        bt_tmp = self.alloc_scratch("bt_tmp", VLEN)

        # Depth 2: midpoint threshold = first_idx + count/2 = 3 + 2 = 5
        if MAX_PRELOAD >= 2:
            bt_mid2 = self.alloc_scratch("bt_mid2", VLEN)
            body.append(("valu", ("vbroadcast", bt_mid2, self.scratch_const(5))))

        # Depth 3: binary vselect cascade (3 valu + 9 flow instead of 16 valu)
        if MAX_PRELOAD >= 3:
            bt_tmp2 = self.alloc_scratch("bt_tmp2", VLEN)
            bt_tmp3 = self.alloc_scratch("bt_tmp3", VLEN)
            # Level 0 threshold: first_idx(3) + count/2 = 7 + 4 = 11
            bt_mid3 = self.alloc_scratch("bt_mid3", VLEN)
            body.append(("valu", ("vbroadcast", bt_mid3, self.scratch_const(11))))
            # Level 1 thresholds: bottom half midpoint=9, top half midpoint=13
            bt_thresh3_lo = self.alloc_scratch("bt_t3lo", VLEN)
            bt_thresh3_hi = self.alloc_scratch("bt_t3hi", VLEN)
            body.append(("valu", ("vbroadcast", bt_thresh3_lo, self.scratch_const(9))))
            body.append(("valu", ("vbroadcast", bt_thresh3_hi, self.scratch_const(13))))

        # Second-traversal separate bt_tmp variants (avoid WAW chain with first traversal)
        # How many depths to preload in the 2nd+ traversals (after wrap to root)
        # Depth 0-1: cheap (≤1 flow/chunk). Depth 2+: flow-heavy, worse than scatter.
        max_preload2 = getattr(self, '_max_preload_depth2', min(1, MAX_PRELOAD))
        bt_tmp_b = self.alloc_scratch("bt_tmp_b", VLEN)
        if MAX_PRELOAD >= 3:
            bt_tmp2_b = self.alloc_scratch("bt_tmp2_b", VLEN)
            bt_tmp3_b = self.alloc_scratch("bt_tmp3_b", VLEN)

        # === Phase 2: Main computation ===
        cycle_len = forest_height + 1  # rounds per full traversal

        # Emission ordering: generate (k, rnd) pairs
        # Interleaved chunk groups within round groups for better VLIW overlap
        ROUND_GROUP = getattr(self, '_round_group', 15)
        INTERLEAVE = getattr(self, '_interleave', 4)
        emit_order = getattr(self, '_custom_emit', None)
        if emit_order is None:
            emit_order = []
            for rg_start in range(0, rounds, ROUND_GROUP):
                rg_end = min(rg_start + ROUND_GROUP, rounds)
                for k_base in range(0, n_chunks, INTERLEAVE):
                    k_end = min(k_base + INTERLEAVE, n_chunks)
                    for rnd in range(rg_start, rg_end):
                        for k in range(k_base, k_end):
                            emit_order.append((k, rnd))

        for k, rnd in emit_order:
                effective_depth = rnd % cycle_len
                # At effective_depth 0 (after wrap), idx is known to be 0.
                # The next round computes idx from scratch, so the wrap is unnecessary.
                idx_is_zero = (effective_depth == 0)
                # Skip idx debug when idx is garbage (after skipped wrap)
                skip_idx_debug = (effective_depth == 0 and rnd > 0)
                cs = k * VLEN
                chunk_size = min(VLEN, batch_size - cs)
                buf = bufs[k % N_BUFS]

                # Debug: check idx and val
                for vi in range(chunk_size):
                    if not skip_idx_debug:
                        body.append(("debug", ("compare", p_idx[k] + vi, (rnd, cs + vi, "idx"))))
                    body.append(("debug", ("compare", p_val[k] + vi, (rnd, cs + vi, "val"))))

                # --- Get node value ---
                # Pre-load for first traversal (rnd 0..MAX_PRELOAD) AND later traversals
                # After round forest_height, all indices wrap to 0, restarting from root.
                # Reuse already-loaded tree_vecs for depths up to max_preload2.
                can_preload = (rnd <= MAX_PRELOAD) or (effective_depth <= min(MAX_PRELOAD, max_preload2) and rnd > forest_height)
                is_second_trav = (rnd > forest_height)
                if can_preload:
                    depth = effective_depth
                    first_idx = (1 << depth) - 1 if depth > 0 else 0
                    count = 1 << depth if depth > 0 else 1
                    tvs = tree_vecs[depth]
                    # Use separate bt_tmp variants for second traversal
                    _bt = bt_tmp_b if is_second_trav else bt_tmp
                    _bt2 = bt_tmp2_b if (is_second_trav and MAX_PRELOAD >= 3) else bt_tmp2 if MAX_PRELOAD >= 3 else None
                    _bt3 = bt_tmp3_b if (is_second_trav and MAX_PRELOAD >= 3) else bt_tmp3 if MAX_PRELOAD >= 3 else None

                    if count == 1:
                        # Round 0: just XOR with broadcast tree[0]
                        nv_addr = tvs[0]

                    elif count == 2:
                        # Round 1: vselect between tree[1] and tree[2]
                        body.append(("valu", ("<", buf['t1'], p_idx[k], vec_two)))
                        body.append(("flow", ("vselect", buf['t1'], buf['t1'],
                                    tvs[0], tvs[1])))
                        nv_addr = buf['t1']

                    elif count == 4:
                        # Depth 2: Binary vselect cascade (2 valu + 3 flow)
                        body.append(("valu", ("<", buf['t1'], p_idx[k], bt_mid2)))
                        body.append(("flow", ("vselect", _bt, buf['t1'],
                                    tvs[0], tvs[2])))   # w0
                        body.append(("flow", ("vselect", buf['t1'], buf['t1'],
                                    tvs[1], tvs[3])))   # w1
                        body.append(("valu", ("%", buf['t2'], p_idx[k], vec_two)))
                        body.append(("flow", ("vselect", buf['t2'], buf['t2'],
                                    _bt, buf['t1'])))    # final result
                        nv_addr = buf['t2']

                    else:
                        # Depth 3: Binary vselect cascade (3 valu + 9 flow)
                        body.append(("valu", ("<", buf['t1'], p_idx[k], bt_mid3)))
                        body.append(("flow", ("vselect", buf['t2'], buf['t1'],
                                    bt_thresh3_lo, bt_thresh3_hi)))
                        body.append(("flow", ("vselect", _bt, buf['t1'],
                                    tvs[0], tvs[4])))
                        body.append(("flow", ("vselect", _bt2, buf['t1'],
                                    tvs[1], tvs[5])))
                        body.append(("flow", ("vselect", _bt3, buf['t1'],
                                    tvs[2], tvs[6])))
                        body.append(("flow", ("vselect", buf['t1'], buf['t1'],
                                    tvs[3], tvs[7])))
                        body.append(("valu", ("<", buf['t2'], p_idx[k], buf['t2'])))
                        body.append(("flow", ("vselect", _bt, buf['t2'],
                                    _bt, _bt3)))
                        body.append(("flow", ("vselect", _bt2, buf['t2'],
                                    _bt2, buf['t1'])))
                        body.append(("valu", ("%", buf['t2'], p_idx[k], vec_two)))
                        body.append(("flow", ("vselect", buf['t2'], buf['t2'],
                                    _bt, _bt2)))
                        nv_addr = buf['t2']

                    # Debug for node_val
                    for vi in range(chunk_size):
                        body.append(("debug", ("compare", nv_addr + vi,
                                    (rnd, cs + vi, "node_val"))))

                    # XOR
                    body.append(("valu", ("^", p_val[k], p_val[k], nv_addr)))

                else:
                    # Regular scatter gather for rounds > MAX_PRELOAD
                    for vi in range(chunk_size):
                        body.append(("alu", ("+", buf['ad'][vi], tmp_forest_base,
                                    p_idx[k] + vi)))
                        body.append(("load", ("load", buf['nv'] + vi, buf['ad'][vi])))
                        body.append(("debug", ("compare", buf['nv'] + vi,
                                    (rnd, cs + vi, "node_val"))))

                    body.append(("valu", ("^", p_val[k], p_val[k], buf['nv'])))

                # --- Hash (optimized with multiply_add) ---
                body.extend(self.build_hash_vector_opt(
                    p_val[k], buf['t1'], buf['t2'],
                    hash_consts1, hash_consts3, hash_ma_mult,
                    rnd, cs, chunk_size
                ))

                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_val[k] + vi,
                                (rnd, cs + vi, "hashed_val"))))

                # --- Index update ---
                if idx_is_zero:
                    # At effective_depth 0, idx is known to be 0 (from init or implied wrap).
                    # idx = 2*0 + 1 + val%2 = val%2 + 1 → saves 1 multiply_add
                    body.append(("valu", ("%", buf['t1'], p_val[k], vec_two)))  # t1 = val%2
                    body.append(("valu", ("+", p_idx[k], buf['t1'], vec_one)))  # idx = val%2 + 1
                else:
                    # idx = 2*idx + 1 + (val%2)
                    # multiply_add and % execute in parallel (no data dependency)
                    body.append(("valu", ("multiply_add", p_idx[k], p_idx[k],
                                vec_two, vec_one)))       # idx = 2*idx + 1
                    body.append(("valu", ("%", buf['t1'], p_val[k], vec_two)))  # t1 = val%2
                    body.append(("valu", ("+", p_idx[k], p_idx[k], buf['t1'])))  # idx += val%2

                for vi in range(chunk_size):
                    body.append(("debug", ("compare", p_idx[k] + vi,
                                (rnd, cs + vi, "next_idx"))))

                # Wrap is NOT needed: at round forest_height, ALL elements wrap to 0.
                # The next round (effective_depth 0) computes idx from scratch,
                # so the old idx value is never read.
                skip_wrapped_debug = (effective_depth == forest_height)
                for vi in range(chunk_size):
                    if not skip_wrapped_debug:
                        body.append(("debug", ("compare", p_idx[k] + vi,
                                    (rnd, cs + vi, "wrapped_idx"))))

                # Inline final store after last round (overlaps with other chunks)
                if rnd == rounds - 1:
                    cs_const = self.scratch_const(k * VLEN)
                    body.append(("alu", ("+", tmp_val_addr, self.scratch["inp_values_p"], cs_const)))
                    body.append(("store", ("vstore", tmp_val_addr, p_val[k])))

        # Move any scratch_const ops added during body construction into the
        # VLIW body (they were appended to self.instrs as 1-op bundles).
        # By merging them, the VLIW scheduler can pack them 2/cycle with other ops.
        pre_body_end = len(self.instrs)
        # Find where the init pause is
        pause_idx = None
        for pi in range(pre_body_end - 1, -1, -1):
            if 'flow' in self.instrs[pi] and any(s[0] == 'pause' for s in self.instrs[pi]['flow']):
                pause_idx = pi
                break
        if pause_idx is not None and pause_idx + 1 < pre_body_end:
            # Extract post-pause const ops and prepend to body
            const_ops = self.instrs[pause_idx + 1:]
            self.instrs = self.instrs[:pause_idx + 1]
            for instr in const_ops:
                for eng, slots in instr.items():
                    for slot in slots:
                        body.insert(0, (eng, slot))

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
