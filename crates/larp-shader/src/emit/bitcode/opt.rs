//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, heap_view_slot,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Handle category for guarded same-BB `rawBufferLoad.i32(mask=1)` coalescing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceHandle {
    /// Host-managed fixed raw tables (`t252`, `t253`, `t255`): non-straddling.
    HostTable,
    /// `SLOT_MEMORY` (`t254`, 64 KiB pages) or a direct `heap_view_slot()`
    /// heap raw SRV: coalesce strictly inside one 16B-aligned granule.
    AlignedGranule16,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// Euler-tour entry/exit timestamps on the dominator tree for O(1) dominance queries.
    dom_in: Vec<u32>,
    dom_out: Vec<u32>,
}

impl Tree {
    #[inline]
    fn dominates(&self, a: usize, b: usize) -> bool {
        self.dom_in[a] != u32::MAX
            && self.dom_in[b] != u32::MAX
            && self.dom_in[a] <= self.dom_in[b]
            && self.dom_out[b] <= self.dom_out[a]
    }

    #[inline]
    fn strictly_dominates(&self, a: usize, b: usize) -> bool {
        a != b && self.dominates(a, b)
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg(test)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_with(passes, false);
    }

    /// Runs the clean-up passes named in `passes`, optionally enabling
    /// compute-shader-only demand-side `peel_guards`.
    pub(crate) fn optimise_with(&mut self, passes: u32, peel_guards: bool) {
        let effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DEAD) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            let effects = effects.as_deref().expect("effects computed");
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..8 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                }
                changed |= self.merge(passes, effects);
                if passes & LOADS != 0 {
                    changed |= self.coalesce_raw_loads(effects);
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    let pruned = self.prune();
                    changed |= pruned;
                    if peel_guards && passes & FACTS != 0 {
                        changed |= self.peel_guards();
                    }
                    if changed {
                        dead_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        reached = Some(self.drop_dead_insts(effects));
                        dead_clean = true;
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                } else if peel_guards && passes & FACTS != 0 {
                    changed |= self.peel_guards();
                    if changed {
                        dead_clean = false;
                    }
                } else if changed {
                    dead_clean = false;
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let effects = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(effects);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        let mut dom_in = vec![u32::MAX; n];
        let mut dom_out = vec![u32::MAX; n];
        if n > 0 {
            let mut time = 0u32;
            let mut tour = vec![(0usize, 0usize)];
            dom_in[0] = time;
            time += 1;
            while let Some(top) = tour.last_mut() {
                let (b, idx) = *top;
                if idx < children[b].len() {
                    top.1 += 1;
                    let c = children[b][idx];
                    dom_in[c] = time;
                    time += 1;
                    tour.push((c, 0));
                } else {
                    dom_out[b] = time;
                    tour.pop();
                }
            }
        }
        Tree {
            order,
            children,
            preds,
            idom,
            dom_in,
            dom_out,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                // If exactly one arm is a constant equal to `!holds`, the select
                // can evaluate to `holds` only by taking the other arm.
                let is_bool_k = |val: V, expected: bool| {
                    self.int_k(val) == Some((1, u64::from(expected)))
                };
                match (is_bool_k(t, !holds), is_bool_k(f, !holds)) {
                    (true, false) => {
                        self.learn(c, false, facts, depth - 1);
                        self.learn(f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(c, true, facts, depth - 1);
                        self.learn(t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if t == f {
                            self.learn(t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(c, false, facts, depth - 1);
                            self.learn(f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(c, true, facts, depth - 1);
                            self.learn(t, true, facts, depth - 1);
                        } else {
                            // Common-conjunct (`holds == true`, `Bin::And`) or
                            // common-disjunct (`holds == false`, `Bin::Or`) learning:
                            // any value implied by BOTH arms must equal `holds`
                            // regardless of `c`.
                            let want_op = if holds { Bin::And } else { Bin::Or };
                            let implied = |v: V| -> [Option<V>; 3] {
                                if let V::Inst(j) = v
                                    && let Op::Bin(op, x, y) = self.insts[j as usize].op
                                    && op == want_op
                                {
                                    [Some(v), Some(x), Some(y)]
                                } else {
                                    [Some(v), None, None]
                                }
                            };
                            let ts = implied(t);
                            let fs = implied(f);
                            for tv in ts.into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40),
    /// returning its two operands `(a, b)`.
    fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        if args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32"
        {
            Some((args[1], args[2]))
        } else {
            None
        }
    }

    /// Whether `v` is a `Const::Undef`.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// If `v` is an `i1` boolean NOT (`xor x, true`), returns `Some(x)`.
    fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    _ => {}
                }
                match op {
                    Bin::UDiv => {
                        if let Some(k) = kb
                            && k > 1
                            && k.is_power_of_two()
                        {
                            let shift = u64::from(k.trailing_zeros());
                            let ks = self.k(ty, bits, shift);
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, ks);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(k) = kb {
                            if k == 1 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if k > 1 && k.is_power_of_two() {
                                let km = self.k(ty, bits, k - 1);
                                self.insts[i as usize].op = Op::Bin(Bin::And, a, km);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::Xor => {
                        if a == b && !self.is_undef(a) {
                            return Some(self.k(ty, bits, 0));
                        }
                        let (other, k_outer) = match (ka, kb) {
                            (None, Some(k)) => (a, k),
                            (Some(k), None) => (b, k),
                            _ => return None,
                        };
                        if let V::Inst(j) = other
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k_inner))) => Some((x, k_inner)),
                                (Some((_, k_inner)), None) => Some((y, k_inner)),
                                _ => None,
                            };
                            if let Some((base, k_inner)) = inner {
                                let combined = (k_outer ^ k_inner) & all;
                                if combined == 0 {
                                    return Some(base);
                                }
                                let kc = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, base, kc);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::And => {
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::And, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_and_with(self, b, a) {
                            return Some(b);
                        }
                        if is_and_with(self, a, b) {
                            return Some(a);
                        }
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::Or, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_or_with(self, b, a) {
                            return Some(a);
                        }
                        if is_or_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, 0));
                        }
                        None
                    }
                    Bin::Or => {
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::Or, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_or_with(self, b, a) {
                            return Some(b);
                        }
                        if is_or_with(self, a, b) {
                            return Some(a);
                        }
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::And, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_and_with(self, b, a) {
                            return Some(a);
                        }
                        if is_and_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, all));
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (V::Const(x), V::Const(y)) = (a, b)
                    && let (Const::Float(x), Const::Float(y)) =
                        (&self.consts[x as usize].1, &self.consts[y as usize].1)
                {
                    let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    let holds = if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    };
                    return Some(self.bool(holds));
                }
                // `fcmp oeq x, 0.0` is unconditionally false when `x` is provably
                // normal, non-zero, and finite (e.g. `clamp(v, 1e-6, 1.0)`).
                if p == pred::OEQ {
                    let other = if self.float_k(b).is_some_and(|k| k == 0.0) {
                        Some(a)
                    } else if self.float_k(a).is_some_and(|k| k == 0.0) {
                        Some(b)
                    } else {
                        None
                    };
                    if other.is_some_and(|v| self.is_provably_nonzero_finite_f32(v)) {
                        return Some(self.bool(false));
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t) == Some((1, 1))
                    && self.int_k(f) == Some((1, 0))
                {
                    return Some(c);
                }
                let mut inner = false;
                // Invert `select(xor(c, true), t, f)` -> `select(c, f, t)` for any type.
                while let Some(inner_c) = self.is_i1_not(c) {
                    if inner_c == c {
                        break;
                    }
                    c = inner_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !self.is_undef(c) {
                        // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = t else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, t2, _) if c2 == c => Some(t2),
                                Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != t => {
                                    t = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = f else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, _, f2) if c2 == c => Some(f2),
                                Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != f => {
                                    f = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                        let t_implied_true = t == c
                            || matches!(
                                t,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::Or, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if t_implied_true {
                            t = self.bool(true);
                            inner = true;
                        }
                        // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                        let f_implied_false = f == c
                            || matches!(
                                f,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::And, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if f_implied_false {
                            f = self.bool(false);
                            inner = true;
                        }
                        if t == f {
                            return Some(t);
                        }
                    }
                    let t_true = self.int_k(t) == Some((1, 1));
                    let t_false = self.int_k(t) == Some((1, 0));
                    let f_true = self.int_k(f) == Some((1, 1));
                    let f_false = self.int_k(f) == Some((1, 0));
                    if t_true && f_false {
                        return Some(c);
                    }
                    if t_false && f_true {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if !self.is_undef(c) {
                        // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                        // (zero-alloc: `!c` already exists).
                        let t_not_c = if self.is_i1_not(t) == Some(c) {
                            Some(t)
                        } else if let V::Inst(x) = t
                            && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = t_not_c
                            && !self.is_undef(f)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, not_c, f);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                        // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                        // (zero-alloc: `!c` already exists).
                        let f_not_c = if self.is_i1_not(f) == Some(c) {
                            Some(f)
                        } else if let V::Inst(x) = f
                            && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = f_not_c
                            && !self.is_undef(t)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, t, not_c);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                    if f_false && !self.is_undef(t) {
                        if t == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if t_true && !self.is_undef(f) {
                        if f == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                }
                if self.types[ty.0 as usize] == TypeDef::Float
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && self.insts[m_id as usize].ty == ty
                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[m_id as usize].op
                {
                    let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                            return None;
                        };
                        if m.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    // Each rule below gives the select's own value, the sign of a zero
                    // product included: a finite or nonzero factor alone does not, as
                    // `-3 * 0` is -0 where the select gives +0.
                    if let Some(z_arg) = eq_zero_operand(self, c)
                        && (z_arg == ma || z_arg == mb)
                    {
                        // Half-finite legacy_mul: `select(fcmp oeq z_arg, 0.0, 0.0, fmul(ma, mb))`.
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                    } else if let V::Inst(oi) = c
                        && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        && let (Some(z1), Some(z2)) =
                            (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                        && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                    {
                        // Full legacy_mul: `select(or(fcmp oeq a, 0.0, fcmp oeq b, 0.0), 0.0, fmul(a, b))`.
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if nz_a && nz_b {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if nz_a {
                            c = c_mb;
                            inner = true;
                        } else if nz_b {
                            c = c_ma;
                            inner = true;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                let (a, b) = self.umin_args(f, args)?;
                if self.int_bits(ty) != Some(32) {
                    return None;
                }
                if a == b {
                    return Some(a);
                }
                let ka = self.int_k(a).map(|k| k.1 as u32);
                let kb = self.int_k(b).map(|k| k.1 as u32);
                if let (Some(x), Some(y)) = (ka, kb) {
                    return Some(self.k(ty, 32, u64::from(x.min(y))));
                }
                if kb == Some(0) {
                    return Some(b);
                }
                if ka == Some(0) {
                    return Some(a);
                }
                if let Some(k) = kb
                    && self.known_u32_max(a, 12) <= k
                {
                    return Some(a);
                }
                if let Some(k) = ka
                    && self.known_u32_max(b, 12) <= k
                {
                    return Some(b);
                }
                // UMin(UMin(x, const_a), const_b) -> UMin(x, min(const_a, const_b)).
                let inner_const = |m: &Self, v: V| -> Option<(V, u32)> {
                    let V::Inst(j) = v else { return None };
                    let Op::Call(jf, jargs) = &m.insts[j as usize].op else {
                        return None;
                    };
                    let (x, y) = m.umin_args(*jf, jargs)?;
                    if let Some((_, c)) = m.int_k(y) {
                        Some((x, c as u32))
                    } else if let Some((_, c)) = m.int_k(x) {
                        Some((y, c as u32))
                    } else {
                        None
                    }
                };
                if let Some(k) = kb
                    && let Some((x, kc)) = inner_const(self, a)
                    && k < kc
                {
                    if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                        args[1] = x;
                    }
                    *changed = true;
                    return None;
                }
                if let Some(k) = ka
                    && let Some((x, kc)) = inner_const(self, b)
                    && k < kc
                {
                    if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                        args[2] = x;
                    }
                    *changed = true;
                    return None;
                }
                None
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_MEMORY, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Extracts `((func_id, handle, index, elem_off), mask)` from a
    /// `dx.op.rawBufferLoad.*` (opcode 139) call with a valid constant mask `1..=15`.
    fn raw_buf_load_info(&self, i: u32, raw_buf_load_fn: &[bool]) -> Option<((u32, V, V, V), u8)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_buf_load_fn[*f as usize] || args.len() != 6 {
            return None;
        }
        if self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let m = m as u8;
        if m == 0 || m > 15 {
            return None;
        }
        Some(((*f, args[1], args[2], args[3]), m))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, effects: &[Effect]) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let raw_buf_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("rawBufferLoad.")
            })
            .collect();
        let has_raw_load = raw_buf_load_fn.iter().any(|&x| x);
        // A narrower `rawBufferLoad` may reuse an earlier wider-mask load only
        // when it has no `extractvalue(..., 4)` (residency/OOB status) or
        // non-extract use, because OOB status can differ across widths.
        let raw_load_unsafe_narrow: Vec<bool> = if has_raw_load {
            let mut flags = vec![false; self.insts.len()];
            for blk in &self.blocks {
                for &u in blk.phis.iter().chain(&blk.body) {
                    match &self.insts[u as usize].op {
                        Op::Extract(V::Inst(src), lane) => {
                            if *lane >= 4 {
                                flags[*src as usize] = true;
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(src) = v {
                                    flags[src as usize] = true;
                                }
                            });
                        }
                    }
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                    flags[src as usize] = true;
                }
            }
            flags
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        let mut known_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut known_raw_undo: Vec<((u32, V, V, V), Option<(u8, u32)>)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut read_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for (key, prev) in known_raw_undo.drain(raw_mark..).rev() {
                        match prev {
                            Some(val) => {
                                known_raw.insert(key, val);
                            }
                            None => {
                                known_raw.remove(&key);
                            }
                        }
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let raw_mark = known_raw_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 32);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            read_raw.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                let raw_info = if has_raw_load && class == Effect::Reads {
                    self.raw_buf_load_info(i, &raw_buf_load_fn)
                } else {
                    None
                };
                if unchanging {
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = known_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = known_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            known_raw.insert(rkey, (cur_mask, i));
                            known_raw_undo.push((rkey, prev));
                        }
                    }
                } else if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                    // Reads of memory, and wave operations (the same lanes run
                    // the whole block): the block's own earlier one.
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = read_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    if let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = read_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            read_raw.insert(rkey, (cur_mask, i));
                        }
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                    read_raw.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = resolve(&repl, c);
                if has_bits {
                    c = known_bit(&facts.bits, c);
                }
                if passes & FOLD != 0 {
                    while let Some(inner_c) = self.is_i1_not(c) {
                        let next_c = resolve(&repl, inner_c);
                        let next_c = if has_bits {
                            known_bit(&facts.bits, next_c)
                        } else {
                            next_c
                        };
                        if next_c == c {
                            break;
                        }
                        c = next_c;
                        std::mem::swap(&mut t, &mut f);
                        changed = true;
                    }
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Classifies handles provably safe from straddling for same-BB scalar
    /// `rawBufferLoad.i32(mask=1)` coalescing.
    fn coalesce_handle_kind(
        &self,
        h: V,
        ff: &FixedFuncs,
        heap_fn: Option<u32>,
    ) -> Option<CoalesceHandle> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h, ff.annotate)?;
        let raw_h = *annotated.get(1)?;
        if let Some(made) = call(raw_h, ff.binding) {
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
                return None;
            }
            let slot = field(0)?;
            if slot == u64::from(SLOT_TABLES)
                || slot == u64::from(SLOT_SHIFTS)
                || slot == u64::from(SLOT_STRIDES)
            {
                return Some(CoalesceHandle::HostTable);
            }
            if slot == u64::from(SLOT_MEMORY) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            return None;
        }
        if let Some(made) = call(raw_h, heap_fn) {
            // Must be view heap (`sampler == false`) and raw SRV (`props0 == 11`, not UAV).
            if self.int_k(*made.get(2)?) != Some((1, 0)) {
                return None;
            }
            let V::Const(props) = *annotated.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let props0 = match self.consts[*fields.first()? as usize].1 {
                Const::Int(x) => x as u64 & 0xffff_ffff,
                _ => return None,
            };
            if props0 != 11 {
                return None;
            }
            let heap_slot = u64::from(heap_view_slot());
            let mut idx = *made.get(1)?;
            // Unwrap optional `UMin(idx, VIEW_LIMIT)` clamp emitted by `Shader::heap_handle`.
            if let V::Inst(u) = idx
                && let Op::Call(uf, uargs) = &self.insts[u as usize].op
                && let Some((a, b)) = self.umin_args(*uf, uargs)
            {
                if self.int_k(b).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = a;
                } else if self.int_k(a).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = b;
                }
            }
            if self.int_k(idx) == Some((32, heap_slot)) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
        }
        None
    }

    /// Decomposes a post-clamp byte offset into `(base, delta)` by unwrapping
    /// only `Bin::Add` with a constant and `Bin::Or` with a constant strictly
    /// below the base's provable alignment (NEVER looking through `UMin` or
    /// `Select`/`shifted` clamps).
    fn decompose_raw_offset(&self, mut v: V) -> (Option<V>, u32) {
        let mut delta = 0u32;
        for _ in 0..8 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, delta.wrapping_add(k as u32));
            }
            let V::Inst(idx) = v else {
                return (Some(v), delta);
            };
            match self.insts[idx as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        delta = delta.wrapping_add(k as u32);
                        v = a;
                    } else if let Some((32, k)) = self.int_k(a) {
                        delta = delta.wrapping_add(k as u32);
                        v = b;
                    } else {
                        return (Some(v), delta);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        let k32 = k as u32;
                        if k32 < self.known_align(a, 12) {
                            delta = delta.wrapping_add(k32);
                            v = a;
                            continue;
                        }
                    } else if let Some((32, k)) = self.int_k(a) {
                        let k32 = k as u32;
                        if k32 < self.known_align(b, 12) {
                            delta = delta.wrapping_add(k32);
                            v = b;
                            continue;
                        }
                    }
                    return (Some(v), delta);
                }
                _ => return (Some(v), delta),
            }
        }
        (Some(v), delta)
    }

    /// Guarded same-BB post-clamp coalescing of adjacent scalar
    /// `rawBufferLoad.i32(mask=1)` calls on provably non-straddling handles
    /// into 2/3/4-dword vector loads (`mask = 3/7/15`) with true alignment.
    fn coalesce_raw_loads(&mut self, effects: &[Effect]) -> bool {
        let Some(raw_load_i32_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.rawBufferLoad.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let n_insts = self.insts.len();
        let mut unsafe_coalesce = vec![false; n_insts];
        let mut has_extract0 = vec![false; n_insts];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => has_extract0[*src as usize] = true,
                    Op::Extract(V::Inst(src), _) => unsafe_coalesce[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_coalesce[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_coalesce[src as usize] = true;
            }
        }

        const COALESCE_MAX_DIST: usize = 24;

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            handle: V,
            elem_off: V,
            off: V,
            base: Option<V>,
            delta: u32,
            orig_align: u32,
            kind: CoalesceHandle,
        }

        let reached = self.reached();
        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut seg: Vec<Cand> = Vec::new();

        let flush_seg = |m: &Self,
                         seg: &mut Vec<Cand>,
                         widened: &mut Vec<(u32, u8, u32)>,
                         rewrites: &mut [Option<(u32, u32)>]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut consumed = vec![false; seg.len()];
            for i in 0..seg.len() {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                if c0.kind == CoalesceHandle::AlignedGranule16
                    && c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                {
                    continue;
                }
                let mut lanes: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut n = 1usize;
                for k in 1..4usize {
                    if c0.kind == CoalesceHandle::AlignedGranule16
                        && (c0.delta % 16) + 4 * (k as u32 + 1) > 16
                    {
                        break;
                    }
                    let want_delta = c0.delta.wrapping_add(4 * (k as u32));
                    let mut found = false;
                    for j in (i + 1)..seg.len() {
                        if seg[j].pos - c0.pos > COALESCE_MAX_DIST {
                            break;
                        }
                        if !consumed[j]
                            && seg[j].handle == c0.handle
                            && seg[j].elem_off == c0.elem_off
                            && seg[j].base == c0.base
                            && seg[j].delta == want_delta
                        {
                            lanes[k - 1].push(j);
                            found = true;
                        }
                    }
                    if !found {
                        break;
                    }
                    n = k + 1;
                }
                if n >= 2 {
                    consumed[i] = true;
                    for k in 1..n {
                        for &j in &lanes[k - 1] {
                            consumed[j] = true;
                            rewrites[seg[j].id as usize] = Some((c0.id, k as u32));
                        }
                    }
                    let new_mask = (1u8 << n) - 1;
                    let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                    let new_align = if prov_align >= 16 {
                        16
                    } else if prov_align >= 8 {
                        8
                    } else {
                        4
                    };
                    widened.push((c0.id, new_mask, new_align));
                }
            }
            seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(effects, id) == Effect::Writes {
                    flush_seg(self, &mut seg, &mut widened, &mut rewrites);
                    continue;
                }
                if unsafe_coalesce[id as usize] || !has_extract0[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != raw_load_i32_fn
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
                let Some(kind) = self.coalesce_handle_kind(args[1], &ff, heap_fn) else {
                    continue;
                };
                let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                let (base, delta) = self.decompose_raw_offset(args[2]);
                seg.push(Cand {
                    id,
                    pos,
                    handle: args[1],
                    elem_off: args[3],
                    off: args[2],
                    base,
                    delta,
                    orig_align,
                    kind,
                });
            }
            flush_seg(self, &mut seg, &mut widened, &mut rewrites);
        }

        if widened.is_empty() {
            return false;
        }
        for (id, new_mask, new_align) in widened {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| rewrites[id as usize].is_none());
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &u in &blk.body {
                if let Op::Extract(V::Inst(src), 0) = insts[u as usize].op
                    && let Some((target, lane)) = rewrites[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), lane);
                }
            }
        }
        true
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // 4. Thread single-predecessor empty trampolines `p -> e -> t` into
            //    PHI-bearing target blocks `t` when all five safety preconditions hold:
            //    (1) `e` is a live, empty, phi-free `Br(t)` (`e != 0`, `t != 0`, `t != e`,
            //        `!t.phis.is_empty()`) with unique live predecessor `p != e` ending in `CondBr`.
            //    (2) `p` is not already a predecessor of `t` (other arm != `t` and no PHI in `t`
            //        already references `p`).
            //    (3) `t` does not dominate `p` (prevents back-edge / shared-latch creation).
            //    (4) `p -> e -> t` does not exit any natural loop `h` that does not dominate `t`
            //        (preserves dedicated loop exits into multi-predecessor blocks).
            //    (5) Rewrite `p`'s terminator, update `(v, e) -> (v, p)` in `t`'s PHIs, and reap `e`.
            let phi_trampolines: Vec<(usize, usize)> = (1..n)
                .filter_map(|e| {
                    if reached[e]
                        && pred_count[e] == 1
                        && self.blocks[e].phis.is_empty()
                        && self.blocks[e].body.is_empty()
                        && let Some(Term::Br(t)) = self.blocks[e].term
                        && t != 0
                        && t != e
                        && reached[t]
                        && !self.blocks[t].phis.is_empty()
                    {
                        Some((e, t))
                    } else {
                        None
                    }
                })
                .collect();

            if !phi_trampolines.is_empty() {
                let (rpo, preds, idom) = self.analyze();
                let dominates = |a: usize, mut b: usize| loop {
                    if a == b {
                        return true;
                    }
                    if b == 0 || idom[b] == usize::MAX {
                        return false;
                    }
                    b = idom[b];
                };
                let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
                for &h in &rpo {
                    for &u in &preds[h] {
                        if dominates(h, u) {
                            latches[h].push(u);
                        }
                    }
                }
                let mut vis_mark = vec![0u32; n];
                let mut vis_gen = 0u32;
                let mut stk: Vec<usize> = Vec::new();
                let mut exits_loop = |p: usize, t: usize| -> bool {
                    let mut h = p;
                    loop {
                        if dominates(h, t) {
                            return false;
                        }
                        if !latches[h].is_empty() {
                            if p == h {
                                return true;
                            }
                            vis_gen += 1;
                            vis_mark[h] = vis_gen;
                            stk.clear();
                            for &u in &latches[h] {
                                if u == p {
                                    return true;
                                }
                                if vis_mark[u] != vis_gen {
                                    vis_mark[u] = vis_gen;
                                    stk.push(u);
                                }
                            }
                            while let Some(cur) = stk.pop() {
                                for &pr in &preds[cur] {
                                    if pr == p {
                                        return true;
                                    }
                                    if vis_mark[pr] != vis_gen {
                                        vis_mark[pr] = vis_gen;
                                        stk.push(pr);
                                    }
                                }
                            }
                        }
                        if h == 0 || idom[h] == usize::MAX || idom[h] == h {
                            return false;
                        }
                        h = idom[h];
                    }
                };

                for (e, t) in phi_trampolines {
                    if !reached[e] || !reached[t] || preds[e].len() != 1 {
                        continue;
                    }
                    let p = preds[e][0];
                    if p == e || !reached[p] {
                        continue;
                    }
                    let Some(Term::CondBr(c, a, b)) = self.blocks[p].term else {
                        continue;
                    };
                    let (new_term, other) = if a == e && b != e {
                        (Term::CondBr(c, t, b), b)
                    } else if b == e && a != e {
                        (Term::CondBr(c, a, t), a)
                    } else {
                        continue;
                    };
                    if other == t {
                        continue;
                    }
                    let already_in_phi = self.blocks[t].phis.iter().any(|&phi| {
                        matches!(
                            &self.insts[phi as usize].op,
                            Op::Phi(inc) if inc.iter().any(|&(_, from)| from == p)
                        )
                    });
                    if already_in_phi {
                        continue;
                    }
                    if dominates(t, p) || exits_loop(p, t) {
                        continue;
                    }
                    self.blocks[p].term = Some(new_term);
                    for &phi in &self.blocks[t].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == e {
                                    *from = p;
                                }
                            }
                        }
                    }
                    reached[e] = false;
                    self.blocks[e].term = None;
                    pred_count[e] = 0;
                    round = true;
                    any_changed = true;
                }
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether a `dx.op.*` call is strictly pure, non-trapping, and lane-local
    /// (reads no memory, no other lane in the wave or quad, and has no side effects).
    fn is_lane_local_pure_call(&self, f: u32, args: &[V]) -> bool {
        let func = &self.funcs[f as usize];
        if func.attr != Some(Attr::ReadNone) {
            return false;
        }
        let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
        if name.starts_with("unary.") {
            // Exclude quad derivatives (`DerivCoarseX..DerivFineY`, opcodes 83..=86).
            let Some(&op_v) = args.first() else {
                return false;
            };
            let Some((_, op_code)) = self.int_k(op_v) else {
                return false;
            };
            return (6..=30).contains(&op_code);
        }
        name.starts_with("unaryBits.")
            || name.starts_with("binary.")
            || name.starts_with("binaryWithCarryOrBorrow.")
            || name.starts_with("tertiary.")
            || name.starts_with("isSpecialFloat.")
            || name.starts_with("dot")
            || matches!(
                name,
                "legacyF16ToF32" | "legacyF32ToF16" | "makeDouble.f64" | "splitDouble.f64"
            )
    }

    /// Whether instruction `i` is a pure, non-trapping, lane-local value computation
    /// whose output only matters in the lanes where its consumers observe it.
    fn is_pure_lane_local(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(bin, _, _) => {
                matches!(
                    self.types[inst.ty.0 as usize],
                    TypeDef::Float | TypeDef::Double
                ) || !matches!(bin, Bin::UDiv | Bin::SDiv | Bin::URem)
            }
            Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => true,
            Op::Call(f, args) => self.is_lane_local_pure_call(*f, args),
            _ => false,
        }
    }

    /// Normalizes a boolean predicate `(v, holds)` by peeling logical-not (`xor x, true`).
    fn norm_guard(&self, mut v: V, mut holds: bool) -> Option<(u32, bool)> {
        for _ in 0..4 {
            let V::Inst(i) = v else { return None };
            if let Op::Bin(Bin::Xor, a, b) = self.insts[i as usize].op {
                if self.int_k(b).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                    v = a;
                    holds = !holds;
                    continue;
                }
                if self.int_k(a).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                    v = b;
                    holds = !holds;
                    continue;
                }
            }
            return Some((i, holds));
        }
        match v {
            V::Inst(i) => Some((i, holds)),
            _ => None,
        }
    }

    /// Whether knowing `(have_id == have_holds)` mathematically implies `(want_id == want_holds)`.
    fn guard_implies(
        &self,
        have_id: u32,
        have_holds: bool,
        want_id: u32,
        want_holds: bool,
        depth: u32,
    ) -> bool {
        if have_id == want_id {
            return have_holds == want_holds;
        }
        if depth == 0 {
            return false;
        }
        match self.insts[have_id as usize].op {
            Op::Bin(Bin::And, a, b) if have_holds => {
                if let Some((ai, ah)) = self.norm_guard(a, true)
                    && self.guard_implies(ai, ah, want_id, want_holds, depth - 1)
                {
                    return true;
                }
                if let Some((bi, bh)) = self.norm_guard(b, true)
                    && self.guard_implies(bi, bh, want_id, want_holds, depth - 1)
                {
                    return true;
                }
                false
            }
            Op::Bin(Bin::Or, a, b) if have_holds => {
                let Some((ai, ah)) = self.norm_guard(a, true) else {
                    return false;
                };
                let Some((bi, bh)) = self.norm_guard(b, true) else {
                    return false;
                };
                self.guard_implies(ai, ah, want_id, want_holds, depth - 1)
                    && self.guard_implies(bi, bh, want_id, want_holds, depth - 1)
            }
            Op::Bin(Bin::Or, a, b) if !have_holds => {
                if let Some((ai, ah)) = self.norm_guard(a, false)
                    && self.guard_implies(ai, ah, want_id, want_holds, depth - 1)
                {
                    return true;
                }
                if let Some((bi, bh)) = self.norm_guard(b, false)
                    && self.guard_implies(bi, bh, want_id, want_holds, depth - 1)
                {
                    return true;
                }
                false
            }
            Op::Bin(Bin::And, a, b) if !have_holds => {
                let Some((ai, ah)) = self.norm_guard(a, false) else {
                    return false;
                };
                let Some((bi, bh)) = self.norm_guard(b, false) else {
                    return false;
                };
                self.guard_implies(ai, ah, want_id, want_holds, depth - 1)
                    && self.guard_implies(bi, bh, want_id, want_holds, depth - 1)
            }
            _ => false,
        }
    }

    /// Demand-side guard-select peeling (`FACTS`, CS-only via `LARP_PEEL_GUARDS`):
    /// eliminates redundant intermediate `select(g, new, old)` instructions and implied
    /// `i1` `and`/`or` guard checks inside predicated EXEC spans whose results are only
    /// consumed under the same (or strictly stronger) guard set.
    ///
    /// Exact for every input: no memory access, wave/quad op, or side effect is ever
    /// peeled or speculated.
    fn peel_guards(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Demand {
            Unvisited,
            Under(u32),
            Always,
        }

        struct FactInterner {
            sets: Vec<Vec<(u32, bool)>>,
            index: FxHashMap<Vec<(u32, bool)>, u32>,
        }

        impl FactInterner {
            fn new() -> Self {
                Self {
                    sets: Vec::new(),
                    index: FxHashMap::default(),
                }
            }

            fn intern(&mut self, mut items: Vec<(u32, bool)>) -> Demand {
                if items.is_empty() {
                    return Demand::Always;
                }
                items.sort_unstable();
                items.dedup();
                if let Some(&id) = self.index.get(&items) {
                    return Demand::Under(id);
                }
                let id = self.sets.len() as u32;
                self.index.insert(items.clone(), id);
                self.sets.push(items);
                Demand::Under(id)
            }

            fn set_implies(
                &self,
                this: &Module,
                set_id: u32,
                want_id: u32,
                want_holds: bool,
            ) -> bool {
                for &(hi, hh) in &self.sets[set_id as usize] {
                    if this.guard_implies(hi, hh, want_id, want_holds, 6) {
                        return true;
                    }
                }
                false
            }

            fn meet(&mut self, this: &Module, a: Demand, b: Demand) -> Demand {
                match (a, b) {
                    (Demand::Unvisited, x) | (x, Demand::Unvisited) => x,
                    (Demand::Always, _) | (_, Demand::Always) => Demand::Always,
                    (Demand::Under(sa), Demand::Under(sb)) if sa == sb => Demand::Under(sa),
                    (Demand::Under(sa), Demand::Under(sb)) => {
                        let mut out = Vec::new();
                        for &(ai, ah) in &self.sets[sa as usize] {
                            if self.set_implies(this, sb, ai, ah) {
                                out.push((ai, ah));
                            }
                        }
                        for &(bi, bh) in &self.sets[sb as usize] {
                            if self.set_implies(this, sa, bi, bh) {
                                out.push((bi, bh));
                            }
                        }
                        self.intern(out)
                    }
                }
            }

            fn narrow_and(&mut self, this: &Module, d: Demand, g: V, holds: bool) -> Demand {
                if d == Demand::Unvisited {
                    return Demand::Unvisited;
                }
                let Some((gi, gh)) = this.norm_guard(g, holds) else {
                    return d;
                };
                match d {
                    Demand::Unvisited => Demand::Unvisited,
                    Demand::Always => self.intern(vec![(gi, gh)]),
                    Demand::Under(sid) => {
                        if self.set_implies(this, sid, gi, gh) {
                            return Demand::Under(sid);
                        }
                        let mut out = self.sets[sid as usize].clone();
                        out.push((gi, gh));
                        self.intern(out)
                    }
                }
            }

            fn filter_dominating(
                &mut self,
                this: &Module,
                tree: &Tree,
                def_block: &[usize],
                b: usize,
                d: Demand,
            ) -> Demand {
                let Demand::Under(sid) = d else {
                    return d;
                };
                fn collect_dom(
                    this: &Module,
                    tree: &Tree,
                    def_block: &[usize],
                    b: usize,
                    gi: u32,
                    gh: bool,
                    depth: u32,
                    out: &mut Vec<(u32, bool)>,
                ) {
                    let db = def_block[gi as usize];
                    if db != usize::MAX && tree.strictly_dominates(db, b) {
                        out.push((gi, gh));
                        return;
                    }
                    if depth == 0 {
                        return;
                    }
                    match this.insts[gi as usize].op {
                        Op::Bin(Bin::And, x, y) if gh => {
                            if let Some((xi, xh)) = this.norm_guard(x, true) {
                                collect_dom(this, tree, def_block, b, xi, xh, depth - 1, out);
                            }
                            if let Some((yi, yh)) = this.norm_guard(y, true) {
                                collect_dom(this, tree, def_block, b, yi, yh, depth - 1, out);
                            }
                        }
                        Op::Bin(Bin::Or, x, y) if !gh => {
                            if let Some((xi, xh)) = this.norm_guard(x, false) {
                                collect_dom(this, tree, def_block, b, xi, xh, depth - 1, out);
                            }
                            if let Some((yi, yh)) = this.norm_guard(y, false) {
                                collect_dom(this, tree, def_block, b, yi, yh, depth - 1, out);
                            }
                        }
                        _ => {}
                    }
                }
                let src = self.sets[sid as usize].clone();
                let mut out = Vec::with_capacity(src.len());
                for (gi, gh) in src {
                    collect_dom(this, tree, def_block, b, gi, gh, 5, &mut out);
                }
                self.intern(out)
            }
        }

        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        let mut inst_rank = vec![u32::MAX; n_insts];
        let mut rank = 0u32;
        let mut has_select = false;
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
                inst_rank[i as usize] = rank;
                rank += 1;
                if matches!(self.insts[i as usize].op, Op::Select(..)) {
                    has_select = true;
                }
            }
        }
        if !has_select {
            return false;
        }

        let mut interner = FactInterner::new();
        let mut block_guard = vec![Demand::Always; self.blocks.len()];
        for &b in &tree.order {
            if b == 0 {
                block_guard[b] = Demand::Always;
                continue;
            }
            let base = block_guard[tree.idom[b]];
            if tree.preds[b].len() == 1 {
                let p = tree.preds[b][0];
                if let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                    && t != f
                {
                    let holds = b == t;
                    block_guard[b] = interner.narrow_and(self, base, c, holds);
                    continue;
                }
            }
            block_guard[b] = base;
        }

        let mut demand = vec![Demand::Unvisited; n_insts];
        let push = |this: &Self,
                    interner: &mut FactInterner,
                    demand: &mut [Demand],
                    v: V,
                    d: Demand,
                    changed: &mut bool| {
            if let V::Inst(idx) = v {
                let old = demand[idx as usize];
                let new = interner.meet(this, old, d);
                if new != old {
                    demand[idx as usize] = new;
                    *changed = true;
                }
            }
        };

        let is_lane_local_nonpure = |this: &Self, i: u32| -> bool {
            match &this.insts[i as usize].op {
                Op::Gep(..) | Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => {
                    if effects[*f as usize] == Effect::Lanes {
                        return false;
                    }
                    let name = this.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    !name.starts_with("wave")
                        && !name.starts_with("quad")
                        && !name.starts_with("sample")
                        && !name.starts_with("calculateLOD")
                        && !name.starts_with("deriv")
                        && !name.starts_with("unary.")
                }
                _ => false,
            }
        };

        let mut seed_changed = false;
        for &b in &tree.order {
            let bg = block_guard[b];
            let blk = &self.blocks[b];
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    let root_d = if is_lane_local_nonpure(self, i) {
                        bg
                    } else {
                        Demand::Always
                    };
                    push(
                        self,
                        &mut interner,
                        &mut demand,
                        V::Inst(i),
                        root_d,
                        &mut seed_changed,
                    );
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                push(self, &mut interner, &mut demand, c, bg, &mut seed_changed);
            }
        }

        let mut converged = false;
        for _ in 0..10 {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                let bg = block_guard[b];
                let blk = &self.blocks[b];
                for &i in blk.body.iter().rev() {
                    let d = demand[i as usize];
                    if d == Demand::Unvisited {
                        continue;
                    }
                    let is_i1 = self.types[self.insts[i as usize].ty.0 as usize] == TypeDef::Int(1);
                    match &self.insts[i as usize].op {
                        &Op::Select(g, t, f) => {
                            if let Demand::Under(sid) = d
                                && let Some((gi, gh)) = self.norm_guard(g, true)
                            {
                                if interner.set_implies(self, sid, gi, gh) {
                                    push(self, &mut interner, &mut demand, t, d, &mut changed);
                                    continue;
                                }
                                if interner.set_implies(self, sid, gi, !gh) {
                                    push(self, &mut interner, &mut demand, f, d, &mut changed);
                                    continue;
                                }
                            }
                            push(self, &mut interner, &mut demand, g, d, &mut changed);
                            let dt = interner.narrow_and(self, d, g, true);
                            let df = interner.narrow_and(self, d, g, false);
                            push(self, &mut interner, &mut demand, t, dt, &mut changed);
                            push(self, &mut interner, &mut demand, f, df, &mut changed);
                        }
                        &Op::Bin(Bin::And, a, b_op) if is_i1 => {
                            if let Demand::Under(sid) = d {
                                let a_t = self.norm_guard(a, true).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let a_f = self.norm_guard(a, false).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let b_t = self.norm_guard(b_op, true).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let b_f = self.norm_guard(b_op, false).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                if a_f || b_f || (a_t && b_t) {
                                    continue;
                                }
                                if a_t {
                                    push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                                    continue;
                                }
                                if b_t {
                                    push(self, &mut interner, &mut demand, a, d, &mut changed);
                                    continue;
                                }
                            }
                            let ra = self
                                .norm_guard(a, true)
                                .map_or(u32::MAX, |(gi, _)| inst_rank[gi as usize]);
                            let rb = self
                                .norm_guard(b_op, true)
                                .map_or(u32::MAX, |(gi, _)| inst_rank[gi as usize]);
                            if ra < rb && ra != u32::MAX {
                                push(self, &mut interner, &mut demand, a, d, &mut changed);
                                let db = interner.narrow_and(self, d, a, true);
                                push(self, &mut interner, &mut demand, b_op, db, &mut changed);
                            } else if rb < ra && rb != u32::MAX {
                                push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                                let da = interner.narrow_and(self, d, b_op, true);
                                push(self, &mut interner, &mut demand, a, da, &mut changed);
                            } else {
                                push(self, &mut interner, &mut demand, a, d, &mut changed);
                                push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                            }
                        }
                        &Op::Bin(Bin::Or, a, b_op) if is_i1 => {
                            if let Demand::Under(sid) = d {
                                let a_t = self.norm_guard(a, true).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let a_f = self.norm_guard(a, false).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let b_t = self.norm_guard(b_op, true).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                let b_f = self.norm_guard(b_op, false).is_some_and(|(gi, gh)| {
                                    interner.set_implies(self, sid, gi, gh)
                                });
                                if a_t || b_t || (a_f && b_f) {
                                    continue;
                                }
                                if a_f {
                                    push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                                    continue;
                                }
                                if b_f {
                                    push(self, &mut interner, &mut demand, a, d, &mut changed);
                                    continue;
                                }
                            }
                            let ra = self
                                .norm_guard(a, false)
                                .map_or(u32::MAX, |(gi, _)| inst_rank[gi as usize]);
                            let rb = self
                                .norm_guard(b_op, false)
                                .map_or(u32::MAX, |(gi, _)| inst_rank[gi as usize]);
                            if ra < rb && ra != u32::MAX {
                                push(self, &mut interner, &mut demand, a, d, &mut changed);
                                let db = interner.narrow_and(self, d, a, false);
                                push(self, &mut interner, &mut demand, b_op, db, &mut changed);
                            } else if rb < ra && rb != u32::MAX {
                                push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                                let da = interner.narrow_and(self, d, b_op, false);
                                push(self, &mut interner, &mut demand, a, da, &mut changed);
                            } else {
                                push(self, &mut interner, &mut demand, a, d, &mut changed);
                                push(self, &mut interner, &mut demand, b_op, d, &mut changed);
                            }
                        }
                        op if self.is_pure_lane_local(i) => {
                            for_each_operand(op, |v| {
                                push(self, &mut interner, &mut demand, v, d, &mut changed);
                            });
                        }
                        op => {
                            let op_d = if is_lane_local_nonpure(self, i) {
                                bg
                            } else {
                                Demand::Always
                            };
                            for_each_operand(op, |v| {
                                push(self, &mut interner, &mut demand, v, op_d, &mut changed);
                            });
                        }
                    }
                }
                for &p in &blk.phis {
                    let d = demand[p as usize];
                    if d == Demand::Unvisited {
                        continue;
                    }
                    let phi_d = interner.filter_dominating(self, &tree, &def_block, b, d);
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, _) in incoming {
                            push(self, &mut interner, &mut demand, v, phi_d, &mut changed);
                        }
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut any = false;
        let mut c_true: Option<V> = None;
        let mut c_false: Option<V> = None;
        for &b in &tree.order {
            for k in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[k];
                let Demand::Under(sid) = demand[i as usize] else {
                    continue;
                };
                let ty = self.insts[i as usize].ty;
                let is_i1 = self.types[ty.0 as usize] == TypeDef::Int(1);
                match self.insts[i as usize].op {
                    Op::Select(g, t, f) => {
                        let Some((gi, gh)) = self.norm_guard(g, true) else {
                            continue;
                        };
                        if interner.set_implies(self, sid, gi, gh) {
                            repl[i as usize] = Some(t);
                            any = true;
                        } else if interner.set_implies(self, sid, gi, !gh) {
                            repl[i as usize] = Some(f);
                            any = true;
                        }
                    }
                    Op::Bin(Bin::And, a, b_op) if is_i1 => {
                        let a_t = self
                            .norm_guard(a, true)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let a_f = self
                            .norm_guard(a, false)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let b_t = self
                            .norm_guard(b_op, true)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let b_f = self
                            .norm_guard(b_op, false)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        if a_f || b_f {
                            let z = *c_false.get_or_insert_with(|| self.bool(false));
                            repl[i as usize] = Some(z);
                            any = true;
                        } else if a_t && b_t {
                            let one = *c_true.get_or_insert_with(|| self.bool(true));
                            repl[i as usize] = Some(one);
                            any = true;
                        } else if a_t {
                            repl[i as usize] = Some(b_op);
                            any = true;
                        } else if b_t {
                            repl[i as usize] = Some(a);
                            any = true;
                        }
                    }
                    Op::Bin(Bin::Or, a, b_op) if is_i1 => {
                        let a_t = self
                            .norm_guard(a, true)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let a_f = self
                            .norm_guard(a, false)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let b_t = self
                            .norm_guard(b_op, true)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        let b_f = self
                            .norm_guard(b_op, false)
                            .is_some_and(|(gi, gh)| interner.set_implies(self, sid, gi, gh));
                        if a_t || b_t {
                            let one = *c_true.get_or_insert_with(|| self.bool(true));
                            repl[i as usize] = Some(one);
                            any = true;
                        } else if a_f && b_f {
                            let z = *c_false.get_or_insert_with(|| self.bool(false));
                            repl[i as usize] = Some(z);
                            any = true;
                        } else if a_f {
                            repl[i as usize] = Some(b_op);
                            any = true;
                        } else if b_f {
                            repl[i as usize] = Some(a);
                            any = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !any {
            return false;
        }

        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        // `z` is a single-predecessor empty trampoline to `t` and threads to `k.b -> t`.
        assert_eq!(inc, &[(x, b), (y, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    #[test]
    fn umin_folding_and_blackwell_hang_guard_safety() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let umin_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(umin_ty);
        let umin_fn = k.m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let op40 = k.m.i32(40);
        let k0 = k.m.i32(0);
        let k1 = k.m.i32(1);
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);

        let umin = |m: &mut Module, a: V, b: V| m.call(k.b, umin_fn, vec![op40, a, b]);

        // 1. UMin(const_a, const_b) -> min(a, b)
        let k500 = k.m.i32(500);
        let k100 = k.m.i32(100);
        let c_fold = umin(&mut k.m, k500, k100);

        // 2. UMin(UMin(x, 606782), 999999) -> UMin(x, 606782)
        let k606 = k.m.i32(606_782);
        let k999 = k.m.i32(999_999);
        let u1 = umin(&mut k.m, x, k606);
        let u1_outer = umin(&mut k.m, u1, k999);

        // 3. UMin(UMin(y, 999999), 606782) -> UMin(y, 606782) (inner dropped)
        let u2 = umin(&mut k.m, y, k999);
        let u2_outer = umin(&mut k.m, u2, k606);

        // 4. Provably in-range t252 offset: UMin((x >> 5) << 2, 0x7fffffc0) -> (x >> 5) << 2
        let guard = k.m.i32(0x7fff_ffc0);
        let k5 = k.m.i32(5);
        let k2 = k.m.i32(2);
        let sh5 = k.m.bin(k.b, Bin::LShr, x, k5);
        let t252_byte = k.m.bin(k.b, Bin::Shl, sh5, k2);
        let t252_clamped = umin(&mut k.m, t252_byte, guard);

        // 5. Provably in-range t253 offset: UMin(UMin(x, 2097151) << 2, 0x7fffffc0) -> UMin(x, 2097151) << 2
        let k2m = k.m.i32(2_097_151);
        let slot = umin(&mut k.m, x, k2m);
        let t253_byte = k.m.bin(k.b, Bin::Shl, slot, k2);
        let t253_clamped = umin(&mut k.m, t253_byte, guard);

        // 6. ZExt(i1) and Select of masked values <= guard
        let cmp = k.m.cmp(k.b, pred::NE, x, k0);
        let zx = k.m.cast(k.b, Cast::ZExt, cmp, i32t);
        let k32 = k.m.i32(32);
        let zx_clamped = umin(&mut k.m, zx, k32);

        // 7. NEGATIVE / BLACKWELL HANG-GUARD TESTS: MUST NOT BE REMOVED!
        let k4 = k.m.i32(4);
        // 7a. Unproven dynamic x
        let keep_dyn = umin(&mut k.m, x, guard);
        // 7b. `in_heap` `entry << 4` (unbounded shift)
        let sh4 = k.m.bin(k.b, Bin::Shl, x, k4);
        let keep_sh4 = umin(&mut k.m, sh4, guard);
        // 7c. `(x & 0x07FF_FFFF) << 4`: max is 0x7FFF_FFF0 > 0x7FFF_FFC0!
        let m27 = k.m.i32(0x07ff_ffff);
        let masked27 = k.m.bin(k.b, Bin::And, x, m27);
        let sh4_27 = k.m.bin(k.b, Bin::Shl, masked27, k4);
        let keep_27 = umin(&mut k.m, sh4_27, guard);
        // 7d. `x + 4` (can wrap past 2^32!)
        let add4 = k.m.bin(k.b, Bin::Add, x, k4);
        let keep_add4 = umin(&mut k.m, add4, guard);

        // Keep all results live via writes.
        let mut sink = c_fold;
        for v in [
            u1_outer,
            u2_outer,
            t252_clamped,
            t253_clamped,
            zx_clamped,
            keep_dyn,
            keep_sh4,
            keep_27,
            keep_add4,
        ] {
            sink = k.m.bin(k.b, Bin::Add, sink, v);
        }
        k.m.call(k.b, k.writes, vec![k0, sink]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);

        // Count remaining UMin calls:
        // Kept: u1 (x, 606782), u2_outer (y, 606782), slot (x, 2097151),
        //       keep_dyn, keep_sh4, keep_27, keep_add4 = 7 UMin calls total!
        // Folded away: c_fold, u1_outer, u2 (inner), t252_clamped, t253_clamped, zx_clamped = 6 removed!
        let umin_calls: Vec<(V, V)> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) => k.m.umin_args(*f, args),
                _ => None,
            })
            .collect();
        assert_eq!(
            umin_calls.len(),
            7,
            "expected exactly 7 remaining UMin calls (3 inner clamps + 4 hang guards), got {umin_calls:?}"
        );
        // Confirm all 4 Blackwell 0x7fffffc0 hang guards on unproven offsets survived!
        let guard_calls = umin_calls
            .iter()
            .filter(|&&(_, b)| k.m.int_k(b) == Some((32, 0x7fff_ffc0)))
            .count();
        assert_eq!(
            guard_calls, 4,
            "all 4 unproven 0x7fffffc0 hang guards must be preserved, got {umin_calls:?}"
        );
        // Confirm no 999_999 clamp survived.
        assert!(
            !umin_calls
                .iter()
                .any(|&(_, b)| k.m.int_k(b) == Some((32, 999_999))),
            "outer redundant 999999 clamp must be folded away"
        );
        k.m.write();
    }

    #[test]
    fn s1b_slot_memory_fixed_cse_across_store() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let slot_mem = m.i32(u32::from(SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);

        let h_mem_raw = m.call(b, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(b, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props]);

        let r1 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v1 = m.extract(b, r1, 0);
        m.call(b, f_store, vec![op_store, h_uav, c0, undef, v1, v1, v1, v1, mask15, c4]);
        let r2 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v2 = m.extract(b, r2, 0);
        let sum = m.bin(b, Bin::Add, v1, v2);
        m.call(b, f_store, vec![op_store, h_uav, c4, undef, sum, sum, sum, sum, mask15, c4]);
        m.terminate(b, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);
        let mem_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(mem_loads, 1, "SLOT_MEMORY (t254) loads must CSE across buffer stores under FIXED");
        m.write();
    }

    #[test]
    fn s2_select_i1_collapse_algebra_and_learn_select() {
        // 1. select i1 collapse, CondBr inversion, xor/and/or identities, pow2 udiv/urem.
        let mut k = kit();
        let i1t = k.m.int(1);
        let (k0, k1, k2, k8, k16) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(8), k.m.i32(16));
        let (bt, bf, bu) = (k.m.bool(true), k.m.bool(false), k.m.undef(i1t));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let z = k.m.call(k.b, k.reads, vec![k1, k0]);
        let c = k.m.cmp(k.b, pred::NE, x, k0);
        let t = k.m.cmp(k.b, pred::NE, y, k0);
        let f = k.m.cmp(k.b, pred::NE, z, k0);

        let s_not = k.m.select(k.b, c, bf, bt);
        let s_and = k.m.select(k.b, c, t, bf);
        let s_or = k.m.select(k.b, c, bt, f);
        let s_undef = k.m.select(k.b, c, bu, bf);
        let s_inv = k.m.select(k.b, s_not, x, y);
        let x_dbl = k.m.bin(k.b, Bin::Xor, s_not, bt);
        let a_abs = k.m.bin(k.b, Bin::And, c, s_and);
        let a_comp = k.m.bin(k.b, Bin::And, c, s_not);
        let udiv8 = k.m.bin(k.b, Bin::UDiv, x, k8);
        let urem16 = k.m.bin(k.b, Bin::URem, x, k16);

        let pick_dbl = k.m.select(k.b, x_dbl, k1, k0);
        let pick_abs = k.m.select(k.b, a_abs, k1, k0);
        let pick_comp = k.m.select(k.b, a_comp, k1, k2);
        let pick_or = k.m.select(k.b, s_or, k1, k0);
        let pick_undef = k.m.select(k.b, s_undef, k1, k0);
        k.m.call(k.b, k.writes, vec![s_inv, udiv8]);
        k.m.call(k.b, k.writes, vec![urem16, pick_dbl]);
        k.m.call(k.b, k.writes, vec![pick_abs, pick_comp]);
        k.m.call(k.b, k.writes, vec![pick_or, pick_undef]);

        let b_then = k.m.new_block();
        let b_else = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(s_not, b_then, b_else));
        k.m.call(b_then, k.writes, vec![k1, k0]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![k2, k0]);
        k.m.terminate(b_else, Term::Ret);

        k.m.optimise(FOLD | REUSE | FACTS | DEAD);

        let inst_op = |v: V| -> &Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &k.m.insts[id as usize].op
        };
        assert!(matches!(inst_op(s_and), Op::Bin(Bin::And, a, b) if *a == c && *b == t));
        assert!(matches!(inst_op(s_or), Op::Bin(Bin::Or, a, b) if *a == c && *b == f));
        assert!(
            matches!(inst_op(s_undef), Op::Select(cond, a, b) if *cond == c && *a == bu && *b == bf),
            "select(c, undef, false) must NOT be rewritten to and"
        );
        assert!(
            matches!(inst_op(s_inv), Op::Select(cond, a, b) if *cond == c && *a == y && *b == x),
            "select(xor(c, true), x, y) must invert to select(c, y, x)"
        );
        assert!(
            matches!(inst_op(udiv8), Op::Bin(Bin::LShr, a, s) if *a == x && k.m.int_k(*s) == Some((32, 3))),
            "udiv by 8 must fold to lshr by 3"
        );
        assert!(
            matches!(inst_op(urem16), Op::Bin(Bin::And, a, m) if *a == x && k.m.int_k(*m) == Some((32, 15))),
            "urem by 16 must fold to and with 15"
        );
        assert!(
            matches!(inst_op(pick_dbl), Op::Select(cond, ..) if *cond == c),
            "xor(xor(c, true), true) must collapse to c"
        );
        assert!(
            matches!(inst_op(pick_abs), Op::Select(cond, ..) if *cond == s_and),
            "and(c, and(c, t)) must collapse to inner and"
        );
        assert_eq!(stores(&k.m, k.b)[2][1], k2, "and(c, xor(c, true)) must fold to false -> k2");
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(cond, a, b)) if cond == c && a == b_else && b == b_then),
            "CondBr(xor(c, true), t, f) must invert to CondBr(c, f, t)"
        );
        k.m.write();

        // 2. learn(Op::Select) with FACTS only (no FOLD rewriting Select -> And/Or).
        let mut k2_kit = kit();
        let (z0, z1, z2) = (k2_kit.m.i32(0), k2_kit.m.i32(1), k2_kit.m.i32(2));
        let (y_true, y_false) = (k2_kit.m.bool(true), k2_kit.m.bool(false));
        let a = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z0]);
        let b_val = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z1]);
        let c1 = k2_kit.m.cmp(k2_kit.b, pred::NE, a, z0);
        let t1 = k2_kit.m.cmp(k2_kit.b, pred::NE, b_val, z0);
        // select(c1, t1, false): holds == true forces c1 = true and t1 = true;
        // holds == false forces NEITHER.
        let sel_and = k2_kit.m.select(k2_kit.b, c1, t1, y_false);
        let b_true = k2_kit.m.new_block();
        let b_false = k2_kit.m.new_block();
        k2_kit.m.terminate(k2_kit.b, Term::CondBr(sel_and, b_true, b_false));

        let use_c_in_true = k2_kit.m.select(b_true, c1, z1, z0);
        let use_t_in_true = k2_kit.m.select(b_true, t1, z2, z0);
        k2_kit.m.call(b_true, k2_kit.writes, vec![use_c_in_true, use_t_in_true]);
        k2_kit.m.terminate(b_true, Term::Ret);

        let use_c_in_false = k2_kit.m.select(b_false, c1, z1, z0);
        // Also test holds == false on select(c1, true, t1) -> forces c1 = false and t1 = false.
        let sel_or = k2_kit.m.select(b_false, c1, y_true, t1);
        let b_or_t = k2_kit.m.new_block();
        let b_or_f = k2_kit.m.new_block();
        k2_kit.m.call(b_false, k2_kit.writes, vec![use_c_in_false, z0]);
        k2_kit.m.terminate(b_false, Term::CondBr(sel_or, b_or_t, b_or_f));

        let use_c_or_t = k2_kit.m.select(b_or_t, c1, z1, z0);
        k2_kit.m.call(b_or_t, k2_kit.writes, vec![use_c_or_t, z1]);
        k2_kit.m.terminate(b_or_t, Term::Ret);

        let use_c_or_f = k2_kit.m.select(b_or_f, c1, z1, z0);
        let use_t_or_f = k2_kit.m.select(b_or_f, t1, z2, z0);
        k2_kit.m.call(b_or_f, k2_kit.writes, vec![use_c_or_f, use_t_or_f]);
        k2_kit.m.terminate(b_or_f, Term::Ret);

        k2_kit.m.optimise(FACTS | DEAD);
        let sel_cond = |v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match k2_kit.m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(use_c_in_true), y_true, "select(c, t, false)==true learns c=true");
        assert_eq!(sel_cond(use_t_in_true), y_true, "select(c, t, false)==true learns t=true");
        assert_eq!(sel_cond(use_c_in_false), c1, "select(c, t, false)==false must not learn c");
        assert_eq!(sel_cond(use_c_or_t), c1, "select(c, true, t)==true must not learn c");
        assert_eq!(sel_cond(use_c_or_f), y_false, "select(c, true, t)==false learns c=false");
        assert_eq!(sel_cond(use_t_or_f), y_false, "select(c, true, t)==false learns t=false");
        k2_kit.m.write();
    }

    #[test]
    fn s4_threads_single_pred_phi_trampoline_and_preserves_invariants() {
        // 1. Safe 1-pred empty trampoline into PHI join threads and rewrites PHI incoming block.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let other = k.m.new_block();
        let join = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, other));
        k.m.terminate(e, Term::Br(join));
        k.m.call(other, k.writes, vec![y, k1]);
        k.m.terminate(other, Term::Br(join));
        let phi = k.m.phi(join, i32t);
        k.m.set_phi(phi, vec![(x, e), (y, other)]);
        k.m.call(join, k.writes, vec![phi, k0]);
        k.m.terminate(join, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e], "safe 1-pred empty trampoline e into PHI block must thread");
        assert!(reached[k.b] && reached[other] && reached[join]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == join && b == other));
        let Op::Phi(inc) = &k.m.insts[match phi {
            V::Inst(id) => id as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(x, k.b), (y, other)]);
        k.m.write();

        // 2. Double trampoline `p -> (e1, e2) -> join` threads at most ONE arm so `p` is not duplicated.
        let mut k2 = kit();
        let i32t = k2.m.int(32);
        let (k0, k1) = (k2.m.i32(0), k2.m.i32(1));
        let x = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let y = k2.m.call(k2.b, k2.reads, vec![k0, k1]);
        let cond = k2.m.cmp(k2.b, pred::IULT, x, y);
        let (e1, e2, join) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(cond, e1, e2));
        k2.m.terminate(e1, Term::Br(join));
        k2.m.terminate(e2, Term::Br(join));
        let phi = k2.m.phi(join, i32t);
        k2.m.set_phi(phi, vec![(x, e1), (y, e2)]);
        k2.m.call(join, k2.writes, vec![phi, k0]);
        k2.m.terminate(join, Term::Ret);

        k2.m.optimise(ALL);
        let r2 = k2.m.reached();
        assert_eq!(
            usize::from(r2[e1]) + usize::from(r2[e2]),
            1,
            "exactly one of the two trampolines must survive to avoid duplicate pred in PHI"
        );
        k2.m.write();

        // 3. Dedicated loop exit into a multi-pred PHI target MUST NOT be threaded.
        let mut k3 = kit();
        let i32t = k3.m.int(32);
        let (k0, k1, k4) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(4));
        let init_v = k3.m.call(k3.b, k3.reads, vec![k0, k0]);
        let init_c = k3.m.cmp(k3.b, pred::IULT, init_v, k4);
        let h = k3.m.new_block();
        let exit_edge = k3.m.new_block();
        let other_arm = k3.m.new_block();
        let multi_exit = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(init_c, h, other_arm));
        let iv = k3.m.phi(h, i32t);
        let next = k3.m.bin(h, Bin::Add, iv, k1);
        let cont = k3.m.cmp(h, pred::IULT, next, k4);
        k3.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k3.m.set_phi(iv, vec![(k0, k3.b), (next, h)]);
        k3.m.terminate(exit_edge, Term::Br(multi_exit));
        k3.m.call(other_arm, k3.writes, vec![init_v, k1]);
        k3.m.terminate(other_arm, Term::Br(multi_exit));
        let exit_phi = k3.m.phi(multi_exit, i32t);
        k3.m.set_phi(exit_phi, vec![(next, exit_edge), (init_v, other_arm)]);
        k3.m.call(multi_exit, k3.writes, vec![exit_phi, k0]);
        k3.m.terminate(multi_exit, Term::Ret);

        k3.m.optimise(ALL);
        let r3 = k3.m.reached();
        assert!(r3[exit_edge], "dedicated loop exit into multi-pred PHI block must be preserved");
        assert!(matches!(k3.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k3.m.write();
    }

    #[test]
    fn known_u32_max_and_f32_finiteness_bounds() {
        let mut k = kit();
        let (i1t, i8t, i32t, f32t) = (k.m.int(1), k.m.int(8), k.m.int(32), k.m.float());
        let (k0, k1, k2, k4, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(5));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        // DXIL intrinsic helpers for known_u32_max.
        let bin_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(bin_i32_ty);
        let bin_i32 = k.m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let unary_bits_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(unary_bits_ty);
        let unary_bits =
            k.m.function("dx.op.unaryBits.i32", unary_bits_ty, Some(Attr::ReadNone), false);
        let id0_ty = k.m.func_ty(i32t, vec![i32t]);
        k.m.ptr(id0_ty);
        let flat_tid = k.m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            id0_ty,
            Some(Attr::ReadNone),
            false,
        );
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", id0_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(tid_ty);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let op96 = k.m.i32(96);
        let op95 = k.m.i32(95);
        let op111 = k.m.i32(111);
        let op31 = k.m.i32(31);
        let op32 = k.m.i32(32);
        let op39 = k.m.i32(39);
        let op40 = k.m.i32(40);
        let bt = k.m.bool(true);

        let v_flat = k.m.call(k.b, flat_tid, vec![op96]);
        let v_tid = k.m.call(k.b, tid_fn, vec![op95, k0]);
        let v_lane = k.m.call(k.b, lane_fn, vec![op111]);
        let v_cnt = k.m.call(k.b, unary_bits, vec![op31, x]);
        let v_fblo = k.m.call(k.b, unary_bits, vec![op32, x]);
        let v_umax = k.m.call(k.b, bin_i32, vec![op39, v_lane, v_cnt]);
        let v_umin = k.m.call(k.b, bin_i32, vec![op40, x, k4]);
        let v_or44 = k.m.bin(k.b, Bin::Or, v_umin, v_umin);
        let v_lshr_dyn = k.m.bin(k.b, Bin::LShr, v_lane, x);
        let v_mul_ok = k.m.bin(k.b, Bin::Mul, v_flat, k4);
        let v_mul_ovf = k.m.bin(k.b, Bin::Mul, x, k4);
        let v_zext_i1 = k.m.cast(k.b, Cast::ZExt, cond, i32t);
        let v_i8_k = k.m.i8(255);
        let v_zext_i8 = k.m.cast(k.b, Cast::ZExt, v_i8_k, i32t);
        let v_urem = k.m.bin(k.b, Bin::URem, x, k5);
        let v_udiv = k.m.bin(k.b, Bin::UDiv, v_flat, k2);
        let v_add_ok = k.m.bin(k.b, Bin::Add, v_lane, v_cnt);

        assert_eq!(k.m.known_u32_max(bt, 8), 1);
        assert_eq!(k.m.known_u32_max(v_i8_k, 8), 255);
        assert_eq!(k.m.known_u32_max(v_zext_i1, 8), 1);
        assert_eq!(k.m.known_u32_max(v_zext_i8, 8), 255);
        assert_eq!(k.m.known_u32_max(v_flat, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_tid, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_lane, 8), 127);
        assert_eq!(k.m.known_u32_max(v_cnt, 8), 32);
        assert_eq!(k.m.known_u32_max(v_fblo, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_umax, 8), 127);
        assert_eq!(k.m.known_u32_max(v_umin, 8), 4);
        // Critical soundness check: max(a)=4, max(b)=4 -> a|b can be 3|4 = 7, NOT 4!
        assert_eq!(k.m.known_u32_max(v_or44, 8), 7);
        assert_eq!(k.m.known_u32_max(v_lshr_dyn, 8), 127);
        assert_eq!(k.m.known_u32_max(v_mul_ok, 8), 1023 * 4);
        assert_eq!(k.m.known_u32_max(v_mul_ovf, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_urem, 8), 4);
        assert_eq!(k.m.known_u32_max(v_udiv, 8), 1023 / 2);
        assert_eq!(k.m.known_u32_max(v_add_ok, 8), 159);
        assert_eq!(k.m.known_u32_max(v_flat, 0), u32::MAX);

        // S5: f32 nonzero-finite & max_abs_f32 / is_provably_finite_f32 checks.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let ter_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(ter_f32_ty);
        let ter_f32 = k.m.function("dx.op.tertiary.f32", ter_f32_ty, Some(Attr::ReadNone), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f1_5 = k.m.f32(1.5f32.to_bits());
        let fn2 = k.m.f32((-2.0f32).to_bits());
        let f_sub = k.m.f32(1);
        let f_huge = k.m.f32(1.0e20f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let op6 = k.m.i32(6);
        let op7 = k.m.i32(7);
        let op13 = k.m.i32(13);
        let op35 = k.m.i32(35);
        let op36 = k.m.i32(36);
        let op46 = k.m.i32(46);

        let nz_sel_ok = k.m.select(k.b, cond, f1_5, fn2);
        let nz_sel_bad = k.m.select(k.b, cond, f1_5, f0);
        let nz_neg = k.m.bin(k.b, Bin::Sub, f0, f1_5);
        let nz_fabs = k.m.call(k.b, unary_f32, vec![op6, fn2]);
        let nz_fabs_zero = k.m.call(k.b, unary_f32, vec![op6, f0]);

        assert!(k.m.is_provably_nonzero_finite_f32(f1_5));
        assert!(!k.m.is_provably_nonzero_finite_f32(f0));
        assert!(!k.m.is_provably_nonzero_finite_f32(f_sub));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_sel_ok));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_sel_bad));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_neg));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_fabs));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_fabs_zero));

        let f_ui = k.m.cast(k.b, Cast::UiToFp, x, f32t);
        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_sin_ok = k.m.call(k.b, unary_f32, vec![op13, f_sat]);
        let f_sin_bad = k.m.call(k.b, unary_f32, vec![op13, f_unk]);
        let f_add = k.m.bin(k.b, Bin::Add, f_sat, f1_5);
        let f_mul_ok = k.m.bin(k.b, Bin::Mul, f_sat, fn2);
        let f_mul_ovf = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
        let f_mad_ok = k.m.call(k.b, ter_f32, vec![op46, f_sat, fn2, f1_5]);
        let f_clamp = {
            let lo = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
            k.m.call(k.b, bin_f32, vec![op36, lo, f1])
        };

        // Acyclic diamond PHI vs cyclic loop PHI.
        let b_l = k.m.new_block();
        let b_r = k.m.new_block();
        let b_j = k.m.new_block();
        let b_loop = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_l, b_r));
        k.m.terminate(b_l, Term::Br(b_j));
        k.m.terminate(b_r, Term::Br(b_j));
        let phi_acyc = k.m.phi(b_j, f32t);
        k.m.set_phi(phi_acyc, vec![(f_sat, b_l), (f1_5, b_r)]);
        k.m.terminate(b_j, Term::Br(b_loop));
        let phi_cyc = k.m.phi(b_loop, f32t);
        let cyc_next = k.m.bin(b_loop, Bin::Add, phi_cyc, f1);
        k.m.set_phi(phi_cyc, vec![(f0, b_j), (cyc_next, b_loop)]);
        k.m.terminate(b_loop, Term::Ret);

        let _ = (i1t, i8t);
        assert!(k.m.is_provably_finite_f32(f_ui, 6));
        assert!(k.m.is_provably_finite_f32(f_sat, 6));
        assert!(k.m.is_provably_finite_f32(f_sin_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sin_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_add, 6));
        assert!(k.m.is_provably_finite_f32(f_mul_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_mul_ovf, 6), "1e20 * 1e20 exceeds finite bound");
        assert!(k.m.is_provably_finite_f32(f_mad_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_clamp, 6));
        assert!(k.m.is_provably_finite_f32(phi_acyc, 6), "acyclic finite PHI must be finite");
        assert!(!k.m.is_provably_finite_f32(phi_cyc, 6), "cyclic loop PHI must be rejected");
    }

    #[test]
    fn p3c2_wider_mask_narrowing_cse_and_post_clamp_s3c_coalescing() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap =
            m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c12 = m.i32(12);
        let c16 = m.i32(16);
        let c255 = m.i32(255);
        let guard = m.i32(0x7fff_ffc0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props_srv = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_umin = m.i32(40);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let mask3 = m.i8(3);
        let mask15 = m.i8(15);

        let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_srv]);

        // 1. Wider-mask narrowing CSE: mask=15 followed by mask=1 and mask=3 (no status extract).
        let r_wide = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
        let v_w0 = m.extract(b, r_wide, 0);
        let r_n1 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_n1 = m.extract(b, r_n1, 0);
        let r_n3 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask3, c4]);
        let v_n3 = m.extract(b, r_n3, 1);
        // Negative: mask=1 WITH status extract (lane 4) must NOT narrow to mask=15!
        let r_status = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_st0 = m.extract(b, r_status, 0);
        let v_st4 = m.extract(b, r_status, 4);

        // 2. Post-clamp S3c coalescing on SLOT_TABLES (16B-aligned base -> mask=15, align=16).
        let dyn_idx = m.bin(b, Bin::And, v_w0, c255);
        let base16 = m.bin(b, Bin::Shl, dyn_idx, c4);
        let off_4 = m.bin(b, Bin::Add, base16, c4);
        let off_8 = m.bin(b, Bin::Or, base16, c8);
        let off_12 = m.bin(b, Bin::Add, base16, c12);
        let c_l0 = m.call(b, f_load, vec![op_load, h_tbl, base16, undef, mask1, c4]);
        let c_l1 = m.call(b, f_load, vec![op_load, h_tbl, off_4, undef, mask1, c4]);
        let c_l2 = m.call(b, f_load, vec![op_load, h_tbl, off_8, undef, mask1, c4]);
        let c_l3 = m.call(b, f_load, vec![op_load, h_tbl, off_12, undef, mask1, c4]);
        let cv0 = m.extract(b, c_l0, 0);
        let cv1 = m.extract(b, c_l1, 0);
        let cv2 = m.extract(b, c_l2, 0);
        let cv3 = m.extract(b, c_l3, 0);

        // 3a. POSITIVE: Post-clamp S3c coalescing on direct `heap_view_slot()` handle (2 dwords -> mask=3, align=16).
        let heap_slot = m.i32(heap_view_slot());
        let h_heap_raw = m.call(b, f_heap, vec![op_heap, heap_slot, b_false, b_false]);
        let h_heap = m.call(b, f_ann, vec![op_ann, h_heap_raw, props_srv]);
        let hd0 = m.call(b, f_load, vec![op_load, h_heap, base16, undef, mask1, c4]);
        let hd1 = m.call(b, f_load, vec![op_load, h_heap, off_4, undef, mask1, c4]);
        let hdv0 = m.extract(b, hd0, 0);
        let hdv1 = m.extract(b, hd1, 0);

        // 3b. NEGATIVE: `Op::Select(in_heap, heap_slot, dyn_idx)` MUST NOT coalesce
        //     (when `in_heap == false`, `dyn_idx` is an arbitrary title raw SRV whose
        //     byte length is not guaranteed 16B-aligned).
        let in_heap = m.cmp(b, pred::SLT, v_w0, c0);
        let slot_sel = m.select(b, in_heap, heap_slot, dyn_idx);
        let at_sel = m.select(b, in_heap, base16, c0);
        let h_const_raw = m.call(b, f_heap, vec![op_heap, slot_sel, b_false, b_false]);
        let h_const = m.call(b, f_ann, vec![op_ann, h_const_raw, props_srv]);
        let at_p4 = m.bin(b, Bin::Add, at_sel, c4);
        let tc0 = m.call(b, f_load, vec![op_load, h_const, at_sel, undef, mask1, c4]);
        let tc1 = m.call(b, f_load, vec![op_load, h_const, at_p4, undef, mask1, c4]);
        let tcv0 = m.extract(b, tc0, 0);
        let tcv1 = m.extract(b, tc1, 0);

        // 4. NEGATIVE: separately clamped UMin(x, 0x7fff_ffc0) and UMin(x + 4, 0x7fff_ffc0) MUST NOT coalesce!
        let x_plus4 = m.bin(b, Bin::Add, v_st0, c4);
        let cl0 = m.call(b, f_bin, vec![op_umin, v_st0, guard]);
        let cl1 = m.call(b, f_bin, vec![op_umin, x_plus4, guard]);
        let u_l0 = m.call(b, f_load, vec![op_load, h_tbl, cl0, undef, mask1, c4]);
        let u_l1 = m.call(b, f_load, vec![op_load, h_tbl, cl1, undef, mask1, c4]);
        let uv0 = m.extract(b, u_l0, 0);
        let uv1 = m.extract(b, u_l1, 0);

        // 5. NEGATIVE: reverse order in BB (off+4 before off+0) MUST NOT coalesce (dominance safety).
        let c32 = m.i32(32);
        let c36 = m.i32(36);
        let rev1 = m.call(b, f_load, vec![op_load, h_tbl, c36, undef, mask1, c4]);
        let rev0 = m.call(b, f_load, vec![op_load, h_tbl, c32, undef, mask1, c4]);
        let rv1 = m.extract(b, rev1, 0);
        let rv0 = m.extract(b, rev0, 0);

        // 6. NEGATIVE: adjacent SLOT_TABLES loads separated by > 24 body instructions MUST NOT coalesce!
        let c64 = m.i32(64);
        let c68 = m.i32(68);
        let far0 = m.call(b, f_load, vec![op_load, h_tbl, c64, undef, mask1, c4]);
        let fv0 = m.extract(b, far0, 0);
        let mut pad = fv0;
        for step in 0..26u32 {
            let (op, rhs) = if step.is_multiple_of(2) {
                (Bin::Add, v_w0)
            } else {
                (Bin::Xor, v_st0)
            };
            pad = m.bin(b, op, pad, rhs);
        }
        let far1 = m.call(b, f_load, vec![op_load, h_tbl, c68, undef, mask1, c4]);
        let fv1 = m.extract(b, far1, 0);

        // 7. NEGATIVE: UAV narrowing works before store, NOT across store.
        let uav_w = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask15, c4]);
        let uav_n_before = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v0 = m.extract(b, uav_w, 0);
        let uav_v1 = m.extract(b, uav_n_before, 0);
        let mut acc = v_w0;
        for v in [
            v_n1, v_n3, v_st0, v_st4, cv0, cv1, cv2, cv3, hdv0, hdv1, tcv0, tcv1, uv0, uv1, rv0,
            rv1, pad, fv1, uav_v0, uav_v1,
        ] {
            acc = m.bin(b, Bin::Add, acc, v);
        }
        m.call(b, f_store, vec![op_store, h_uav, c16, undef, acc, acc, acc, acc, mask15, c4]);
        let uav_n_after = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v2 = m.extract(b, uav_n_after, 0);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c0, undef, uav_v2, uav_v2, uav_v2, uav_v2, mask15, c4],
        );
        m.terminate(b, Term::Ret);

        m.optimise(ALL);

        let raw_loads: Vec<(V, V, u8, u32)> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        args[1],
                        args[2],
                        m.int_k(args[4]).unwrap().1 as u8,
                        m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();

        // Expected surviving rawBufferLoad.i32 calls (14 total):
        //  1) h_tbl @ c0 mask=15 (r_wide; r_n1 & r_n3 narrowed into it!)
        //  2) h_tbl @ c0 mask=1  (r_status; kept because lane 4 status is extracted!)
        //  3) h_tbl @ base16 mask=15 align=16 (4 scalar loads coalesced into 1!)
        //  4) h_heap @ base16 mask=3 align=16 (2 direct heap_view_slot scalar loads coalesced!)
        //  5-6) h_const @ at_sel mask=1 AND h_const @ at_p4 mask=1 (Select handle NOT coalesced!)
        //  7-8) h_tbl @ cl0 mask=1 AND h_tbl @ cl1 mask=1 (separately clamped UMin NOT coalesced!)
        //  9-10) h_tbl @ c36 mask=1 AND h_tbl @ c32 mask=1 (reverse order NOT coalesced!)
        // 11-12) h_tbl @ c64 mask=1 AND h_tbl @ c68 mask=1 (distance > 24 NOT coalesced!)
        // 13) h_uav @ c0 mask=15 (uav_n_before narrowed into it!)
        // 14) h_uav @ c0 mask=1  (after store, NOT narrowed across store!)
        assert_eq!(
            raw_loads.len(),
            14,
            "unexpected rawBufferLoad.i32 count: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == base16 && mk == 15 && al == 16),
            "4 adjacent SLOT_TABLES scalar loads must coalesce to mask=15, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == base16 && mk == 3 && al == 16),
            "2 adjacent direct heap_view_slot scalar loads must coalesce to mask=3, align=16: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, _, mk, _)| h == h_const && mk == 1).count(),
            2,
            "Select-wrapped heap handle must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, _, _)| h == h_tbl && (off == cl0 || off == cl1)).count(),
            2,
            "separately clamped UMin offsets must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, mk, _)| h == h_tbl && (off == c64 || off == c68) && mk == 1).count(),
            2,
            "loads separated by > 24 body instructions must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, ..)| h == h_uav).count(),
            2,
            "UAV load before store narrows, load after store stays separate: {raw_loads:?}"
        );
        m.write();
    }

    #[test]
    fn p4_3_select_i1_absorption_and_learn_common_conjunct() {
        // 1. learn(Op::Select) common-conjunct & common-disjunct (FACTS | DEAD only, no FOLD).
        let mut k1 = kit();
        let (z0, z1, z2, z3) = (k1.m.i32(0), k1.m.i32(1), k1.m.i32(2), k1.m.i32(3));
        let (bt, bf) = (k1.m.bool(true), k1.m.bool(false));
        let r0 = k1.m.call(k1.b, k1.reads, vec![z0, z0]);
        let r1 = k1.m.call(k1.b, k1.reads, vec![z0, z1]);
        let r2 = k1.m.call(k1.b, k1.reads, vec![z0, z2]);
        let r3 = k1.m.call(k1.b, k1.reads, vec![z0, z3]);
        let a = k1.m.cmp(k1.b, pred::NE, r0, z0);
        let b = k1.m.cmp(k1.b, pred::NE, r1, z0);
        let c = k1.m.cmp(k1.b, pred::NE, r2, z0);
        let d = k1.m.cmp(k1.b, pred::NE, r3, z0);

        // 1a: select(c, a, and(a, b)) -> holds=true learns a=true (not b/c); holds=false learns nothing.
        let ab_and = k1.m.bin(k1.b, Bin::And, a, b);
        let sel_cc1 = k1.m.select(k1.b, c, a, ab_and);
        let b1_t = k1.m.new_block();
        let b1_f = k1.m.new_block();
        k1.m.terminate(k1.b, Term::CondBr(sel_cc1, b1_t, b1_f));

        let t1_a = k1.m.select(b1_t, a, z1, z0);
        let t1_b = k1.m.select(b1_t, b, z1, z0);
        let t1_c = k1.m.select(b1_t, c, z1, z0);
        k1.m.call(b1_t, k1.writes, vec![t1_a, t1_b]);
        k1.m.call(b1_t, k1.writes, vec![t1_c, z0]);
        k1.m.terminate(b1_t, Term::Ret);

        // 1b: inside b1_f (where a is NOT learned), test select(c, and(a, d), and(b, a)).
        let f1_a = k1.m.select(b1_f, a, z1, z0);
        k1.m.call(b1_f, k1.writes, vec![f1_a, z0]);
        let ad_and = k1.m.bin(b1_f, Bin::And, a, d);
        let ba_and = k1.m.bin(b1_f, Bin::And, b, a);
        let sel_cc2 = k1.m.select(b1_f, c, ad_and, ba_and);
        let b2_t = k1.m.new_block();
        let b2_f = k1.m.new_block();
        k1.m.terminate(b1_f, Term::CondBr(sel_cc2, b2_t, b2_f));

        let t2_a = k1.m.select(b2_t, a, z1, z0);
        let t2_d = k1.m.select(b2_t, d, z1, z0);
        k1.m.call(b2_t, k1.writes, vec![t2_a, t2_d]);
        k1.m.terminate(b2_t, Term::Ret);

        // 1c: inside b2_f, test common disjunct select(c, a, or(a, b)) -> holds=false learns a=false.
        let ab_or = k1.m.bin(b2_f, Bin::Or, a, b);
        let sel_cd1 = k1.m.select(b2_f, c, a, ab_or);
        let b3_t = k1.m.new_block();
        let b3_f = k1.m.new_block();
        k1.m.terminate(b2_f, Term::CondBr(sel_cd1, b3_t, b3_f));

        let t3_a = k1.m.select(b3_t, a, z1, z0);
        k1.m.call(b3_t, k1.writes, vec![t3_a, z0]);
        // 1d: inside b3_t (where a is NOT learned), test select(c, or(d, a), or(a, b)).
        let da_or = k1.m.bin(b3_t, Bin::Or, d, a);
        let sel_cd2 = k1.m.select(b3_t, c, da_or, ab_or);
        let b4_t = k1.m.new_block();
        let b4_f = k1.m.new_block();
        k1.m.terminate(b3_t, Term::CondBr(sel_cd2, b4_t, b4_f));

        k1.m.call(b4_t, k1.writes, vec![z1, z0]);
        k1.m.terminate(b4_t, Term::Ret);

        let f4_a = k1.m.select(b4_f, a, z1, z0);
        let f4_d = k1.m.select(b4_f, d, z1, z0);
        k1.m.call(b4_f, k1.writes, vec![f4_a, f4_d]);
        k1.m.terminate(b4_f, Term::Ret);

        let f3_a = k1.m.select(b3_f, a, z1, z0);
        let f3_b = k1.m.select(b3_f, b, z1, z0);
        k1.m.call(b3_f, k1.writes, vec![f3_a, f3_b]);
        k1.m.terminate(b3_f, Term::Ret);

        k1.m.optimise(FACTS | DEAD);
        let sel_cond = |m: &Module, v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(&k1.m, t1_a), bt, "select(c, a, a&b)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t1_b), b, "select(c, a, a&b)==true must not learn b");
        assert_eq!(sel_cond(&k1.m, t1_c), c, "select(c, a, a&b)==true must not learn c");
        assert_eq!(sel_cond(&k1.m, f1_a), a, "select(c, a, a&b)==false must not learn a");
        assert_eq!(sel_cond(&k1.m, t2_a), bt, "select(c, a&d, b&a)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t2_d), d, "select(c, a&d, b&a)==true must not learn d");
        assert_eq!(sel_cond(&k1.m, t3_a), a, "select(c, a, a|b)==true must not learn a");
        assert_eq!(sel_cond(&k1.m, f3_a), bf, "select(c, a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f3_b), b, "select(c, a, a|b)==false must not learn b");
        assert_eq!(sel_cond(&k1.m, f4_a), bf, "select(c, d|a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f4_d), d, "select(c, d|a, a|b)==false must not learn d");
        k1.m.write();

        // 2. Zero-alloc simplify() select i1 rules (FOLD | DEAD, zero new inst allocations).
        let mut k2 = kit();
        let i1t = k2.m.int(1);
        let (q0, q1, q2, q3) = (k2.m.i32(0), k2.m.i32(1), k2.m.i32(2), k2.m.i32(3));
        let (qt, qu) = (k2.m.bool(true), k2.m.undef(i1t));
        let v0 = k2.m.call(k2.b, k2.reads, vec![q0, q0]);
        let v1 = k2.m.call(k2.b, k2.reads, vec![q0, q1]);
        let v2 = k2.m.call(k2.b, k2.reads, vec![q0, q2]);
        let v3 = k2.m.call(k2.b, k2.reads, vec![q0, q3]);
        let sc = k2.m.cmp(k2.b, pred::NE, v0, q0);
        let sa = k2.m.cmp(k2.b, pred::NE, v1, q0);
        let sb = k2.m.cmp(k2.b, pred::NE, v2, q0);
        let sx = k2.m.cmp(k2.b, pred::NE, v3, q0);
        let not_sc = k2.m.bin(k2.b, Bin::Xor, sc, qt);

        let and_cx = k2.m.bin(k2.b, Bin::And, sc, sx);
        let or_cx = k2.m.bin(k2.b, Bin::Or, sc, sx);
        let and_a_notc = k2.m.bin(k2.b, Bin::And, sa, not_sc);
        let or_a_c = k2.m.bin(k2.b, Bin::Or, sa, sc);
        let and_a_c = k2.m.bin(k2.b, Bin::And, sa, sc);

        let s_ccf = k2.m.select(k2.b, sc, sc, sb);
        let s_ctc = k2.m.select(k2.b, sc, sa, sc);
        let s_and_f = k2.m.select(k2.b, sc, sa, and_cx);
        let s_or_t = k2.m.select(k2.b, sc, or_cx, sb);
        let s_peel_t = k2.m.select(k2.b, sc, and_cx, sb);
        let s_peel_f = k2.m.select(k2.b, sc, sa, or_cx);
        let s_id_notc = k2.m.select(k2.b, sc, sa, and_a_notc);
        let s_id_orc = k2.m.select(k2.b, sc, sa, or_a_c);
        let s_id_andc = k2.m.select(k2.b, sc, and_a_c, sa);
        let s_undef_f = k2.m.select(k2.b, sc, sc, qu);
        let s_undef_t = k2.m.select(k2.b, sc, qu, and_cx);

        // Keep `and_a_notc` multi-use so `simplify()` (not `factor_select_i1`) collapses `s_id_notc`.
        let p_multi_notc = k2.m.select(k2.b, and_a_notc, q1, q0);
        let p_id_notc = k2.m.select(k2.b, s_id_notc, q1, q0);
        let p_id_orc = k2.m.select(k2.b, s_id_orc, q1, q0);
        let p_id_andc = k2.m.select(k2.b, s_id_andc, q1, q0);
        for v in [
            s_ccf,
            s_ctc,
            s_and_f,
            s_or_t,
            s_peel_t,
            s_peel_f,
            s_undef_f,
            s_undef_t,
        ] {
            let w = k2.m.select(k2.b, v, q1, q0);
            k2.m.call(k2.b, k2.writes, vec![w, q0]);
        }
        k2.m.call(k2.b, k2.writes, vec![p_multi_notc, p_id_notc]);
        k2.m.call(k2.b, k2.writes, vec![p_id_orc, p_id_andc]);
        k2.m.terminate(k2.b, Term::Ret);

        let insts_before = k2.m.insts.len();
        k2.m.optimise(FOLD | DEAD);
        assert_eq!(k2.m.insts.len(), insts_before, "simplify() must allocate zero instructions");

        fn op_of<'a>(m: &'a Module, v: V) -> &'a Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &m.insts[id as usize].op
        }
        assert!(matches!(op_of(&k2.m, s_ccf), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(op_of(&k2.m, s_ctc), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_and_f), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_or_t), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(
            op_of(&k2.m, s_peel_t),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sx && *ff == sb
        ));
        assert!(matches!(
            op_of(&k2.m, s_peel_f),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sa && *ff == sx
        ));
        assert_eq!(sel_cond(&k2.m, p_id_notc), sa, "select(c, a, a & !c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_orc), sa, "select(c, a, a | c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_andc), sa, "select(c, a & c, a) must collapse to a");
        assert!(
            matches!(op_of(&k2.m, s_undef_f), Op::Select(_, _, ff) if *ff == qu),
            "select(c, c, undef) must not rewrite to or"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_t), Op::Select(_, tt, _) if *tt == qu),
            "select(c, undef, and(c, x)) must not rewrite to and"
        );
        k2.m.write();

        // 3. factor_select_i1() single-use in-place rewrite + multi-use & dominance guards.
        let mut k3 = kit();
        let (p0, p1, p2, p3) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(2), k3.m.i32(3));
        let m0 = k3.m.call(k3.b, k3.reads, vec![p0, p0]);
        let m1 = k3.m.call(k3.b, k3.reads, vec![p0, p1]);
        let m2 = k3.m.call(k3.b, k3.reads, vec![p0, p2]);
        let m3 = k3.m.call(k3.b, k3.reads, vec![p0, p3]);
        let fa = k3.m.cmp(k3.b, pred::NE, m0, p0);
        let fb = k3.m.cmp(k3.b, pred::NE, m1, p0);
        let fc_early = k3.m.cmp(k3.b, pred::NE, m2, p0);

        // 3a. Single-use `and(a, b)` with dominating `c_early`: rewrites in place to `and(a, or(c, b))`.
        let u_and = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_and = k3.m.select(k3.b, fc_early, fa, u_and);

        // 3b. Multi-use `and(a, b)`: MUST NOT rewrite!
        let u_multi = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_multi = k3.m.select(k3.b, fc_early, fa, u_multi);

        // 3c. Single-use `and(a, b)` where `c_late` is defined AFTER `u_late`: MUST NOT rewrite!
        let u_late = k3.m.bin(k3.b, Bin::And, fa, fb);
        let fc_late = k3.m.cmp(k3.b, pred::NE, m3, p0);
        let sel_late = k3.m.select(k3.b, fc_late, fa, u_late);

        let w_u_multi = k3.m.select(k3.b, u_multi, p1, p0);
        let w_sel_multi = k3.m.select(k3.b, sel_multi, p1, p0);
        let w_sel_late = k3.m.select(k3.b, sel_late, p1, p0);
        k3.m.call(k3.b, k3.writes, vec![w_u_multi, w_sel_multi]);
        k3.m.call(k3.b, k3.writes, vec![w_sel_late, p0]);

        let bf_t = k3.m.new_block();
        let bf_f = k3.m.new_block();
        let bf2_t = k3.m.new_block();
        let bf2_f = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(sel_and, bf_t, bf_f));

        let check_a_t = k3.m.select(bf_t, fa, p1, p0);
        k3.m.call(bf_t, k3.writes, vec![check_a_t, p0]);
        k3.m.terminate(bf_t, Term::Ret);

        // 3d. Dual single-use `or(a, b)` with cross-block dominating `c_early`: rewrites to `or(a, and(c, b))`.
        let u_or = k3.m.bin(bf_f, Bin::Or, fa, fb);
        let sel_or = k3.m.select(bf_f, fc_early, u_or, fa);
        k3.m.terminate(bf_f, Term::CondBr(sel_or, bf2_t, bf2_f));

        k3.m.call(bf2_t, k3.writes, vec![p1, p0]);
        k3.m.terminate(bf2_t, Term::Ret);

        let check_a_f = k3.m.select(bf2_f, fa, p1, p2);
        k3.m.call(bf2_f, k3.writes, vec![check_a_f, p0]);
        k3.m.terminate(bf2_f, Term::Ret);

        let k3_insts_before = k3.m.insts.len();
        k3.m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(k3.m.insts.len(), k3_insts_before, "factor_select_i1 must allocate zero instructions");

        assert!(matches!(op_of(&k3.m, u_and), Op::Bin(Bin::Or, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_and), Op::Bin(Bin::And, x, y) if *x == fa && *y == u_and));
        assert_eq!(stores(&k3.m, bf_t), [[p1, p0]], "factored And unlocks learn(a=true)");

        assert!(matches!(op_of(&k3.m, u_or), Op::Bin(Bin::And, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_or), Op::Bin(Bin::Or, x, y) if *x == fa && *y == u_or));
        assert_eq!(stores(&k3.m, bf2_f), [[p2, p0]], "factored Or unlocks learn(a=false)");

        assert!(
            matches!(op_of(&k3.m, u_multi), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "multi-use and(a, b) must NOT be mutated in place"
        );
        assert!(
            matches!(op_of(&k3.m, sel_multi), Op::Select(cc, tt, ff) if *cc == fc_early && *tt == fa && *ff == u_multi),
            "select of multi-use and(a, b) must remain Select"
        );
        assert!(
            matches!(op_of(&k3.m, u_late), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "u_late must NOT be mutated when c_late does not dominate it"
        );
        assert!(
            matches!(op_of(&k3.m, sel_late), Op::Select(cc, tt, ff) if *cc == fc_late && *tt == fa && *ff == u_late),
            "select with non-dominating c_late must remain Select"
        );
        k3.m.write();
    }

    /// The legacy-multiply selects keep their compares for finite factors of unknown
    /// sign with every `LARP_HOST_FLOAT` bit: `select(b == 0, 0, a * b)` and
    /// `select(a == 0 || b == 0, 0, a * b)` give +0 for `a = -3, b = 0`, the plain
    /// product -0.
    #[test]
    fn legacy_mul_selects_of_signed_finite_factors_stay() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));
        for bits in [0, 2, 7] {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (z0, z1) = (k.m.i32(0), k.m.i32(1));
            let a_i = k.m.call(k.b, k.reads, vec![z0, z0]);
            let b_i = k.m.call(k.b, k.reads, vec![z0, z1]);
            // Finite (|x| <= 2^31) and of either sign.
            let a = k.m.cast(k.b, Cast::SiToFp, a_i, f32t);
            let b = k.m.cast(k.b, Cast::SiToFp, b_i, f32t);
            let f0 = k.m.f32(0.0f32.to_bits());
            let m_half = k.m.bin(k.b, Bin::Mul, a, b);
            let b_zero = k.m.cmp(k.b, pred::OEQ, b, f0);
            let half = k.m.select(k.b, b_zero, f0, m_half);
            let m_full = k.m.bin(k.b, Bin::Mul, a, b);
            let a_zero = k.m.cmp(k.b, pred::OEQ, a, f0);
            let b_zero2 = k.m.cmp(k.b, pred::OEQ, b, f0);
            let either = k.m.bin(k.b, Bin::Or, a_zero, b_zero2);
            let full = k.m.select(k.b, either, f0, m_full);
            let out0 = k.m.cast(k.b, Cast::Bitcast, half, i32t);
            let out1 = k.m.cast(k.b, Cast::Bitcast, full, i32t);
            k.m.call(k.b, k.writes, vec![out0, out1]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            let body = &k.m.blocks[k.b].body;
            let count = |f: fn(&Op) -> bool| body.iter().filter(|&&id| f(&k.m.insts[id as usize].op)).count();
            // (the two products and the zero compares of `b` may merge; each select stays)
            assert_eq!(count(|op| matches!(op, Op::Select(..))), 2, "bits={bits}: both selects must stay");
            assert!(count(|op| matches!(op, Op::Cmp(..))) >= 2, "bits={bits}: compares of a and b must stay");
            k.m.write();
        }
    }

    #[test]
    fn p3c3a_rsqrt_fmax_samplecmp_finiteness_and_post_fold_legacy_mul() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));

        // 1. Extended known_u32_max (Phi, Ubfe, Shl+LShr) & f32 finiteness/nonzero bounds.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k4, k6, k10, k24, k25, k255) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(6),
            k.m.i32(10),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(255),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        let ter_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        k.m.ptr(ter_i32_ty);
        let ter_i32 = k.m.function("dx.op.tertiary.i32", ter_i32_ty, Some(Attr::ReadNone), false);
        let op51 = k.m.i32(51);
        let ubfe6 = k.m.call(k.b, ter_i32, vec![op51, k6, k4, x]);
        let ubfe0 = k.m.call(k.b, ter_i32, vec![op51, k0, k4, x]);
        let shl24 = k.m.bin(k.b, Bin::Shl, x, k24);
        let shl_lshr = k.m.bin(k.b, Bin::LShr, shl24, k24);
        assert_eq!(k.m.known_u32_max(ubfe6, 12), 63);
        assert_eq!(k.m.known_u32_max(ubfe0, 12), 0);
        assert_eq!(k.m.known_u32_max(shl_lshr, 12), 255);

        // Acyclic vs cyclic integer PHI in known_u32_max.
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_j = k.m.new_block();
        let b_lp = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_a, b_b));
        k.m.terminate(b_a, Term::Br(b_j));
        k.m.terminate(b_b, Term::Br(b_j));
        let iphi_acyc = k.m.phi(b_j, i32t);
        k.m.set_phi(iphi_acyc, vec![(k10, b_a), (k25, b_b)]);
        k.m.terminate(b_j, Term::Br(b_lp));
        let iphi_cyc = k.m.phi(b_lp, i32t);
        let iphi_next = k.m.bin(b_lp, Bin::Add, iphi_cyc, k1);
        k.m.set_phi(iphi_cyc, vec![(k0, b_j), (iphi_next, b_lp)]);
        k.m.terminate(b_lp, Term::Ret);
        assert_eq!(k.m.known_u32_max(iphi_acyc, 12), 25);
        assert_eq!(k.m.known_u32_max(iphi_cyc, 12), u32::MAX);

        // Float bounds: Rsqrt, FDiv, Sqrt, Exp, Log, Dot3, SampleCmp, UiToFp tightening.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let dot3_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        k.m.ptr(dot3_ty);
        let dot3_fn = k.m.function("dx.op.dot3.f32", dot3_ty, Some(Attr::ReadNone), false);
        let res_ret_f32 = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let scmp_ty = k.m.func_ty(res_ret_f32, vec![i32t, f32t]);
        k.m.ptr(scmp_ty);
        let scmp_fn =
            k.m.function("dx.op.sampleCmpLevelZero.f32", scmp_ty, Some(Attr::ReadOnly), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let feps = k.m.f32(1e-6f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f10 = k.m.f32(10.0f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, x, f32t);
        let f_unk2 = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let (op7, op21, op23, op24, op25, op35, op36, op55, op65) = (
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(23),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(36),
            k.m.i32(55),
            k.m.i32(65),
        );

        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_fmax_eps = k.m.call(k.b, bin_f32, vec![op35, f_unk, feps]);
        let f_fmax_zero = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
        let f_clamp_pos = k.m.call(k.b, bin_f32, vec![op36, f_fmax_eps, f1]);
        let f_rsqrt_ok = k.m.call(k.b, unary_f32, vec![op25, f_fmax_eps]);
        let f_rsqrt_bad = k.m.call(k.b, unary_f32, vec![op25, f_fmax_zero]);
        let f_div_ok = k.m.bin(k.b, Bin::SDiv, f_sat, f_fmax_eps);
        let f_sqrt_ok = k.m.call(k.b, unary_f32, vec![op24, f_clamp_pos]);
        let f_sqrt_bad = k.m.call(k.b, unary_f32, vec![op24, f_unk]);
        let f_fmin10 = k.m.call(k.b, bin_f32, vec![op36, f_unk, f10]);
        let f_exp_ok = k.m.call(k.b, unary_f32, vec![op21, f_fmin10]);
        let f_exp_bad = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let f_log_ok = k.m.call(k.b, unary_f32, vec![op23, f_clamp_pos]);
        let f_dot3 = k.m.call(k.b, dot3_fn, vec![op55, f_sat, f_sat, f_sat, f1, f1, f1]);
        let scmp_ret = k.m.call(k.b, scmp_fn, vec![op65, f_unk]);
        let f_scmp = k.m.extract(k.b, scmp_ret, 0);
        let f_one_plus_sat = k.m.bin(k.b, Bin::Add, f1, f_sat);
        let u8_v = k.m.bin(k.b, Bin::And, x, k255);
        let f_ui_tight = k.m.cast(k.b, Cast::UiToFp, u8_v, f32t);

        assert!(k.m.is_provably_finite_f32(f_rsqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_rsqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_div_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_sqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_exp_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_exp_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_log_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_dot3, 6));
        assert!(k.m.is_provably_finite_f32(f_scmp, 6));
        assert_eq!(k.m.max_abs_f32(f_ui_tight, 4, &mut Vec::new()), Some(255.0));
        assert!(k.m.is_provably_nonzero_finite_f32(f_clamp_pos));
        assert!(k.m.is_provably_nonzero_finite_f32(f_one_plus_sat));
        assert!(
            !k.m.is_provably_nonzero_finite_f32(f_fmax_eps),
            "unbounded FMax(x, eps) can be +Inf and must not be nonzero-finite"
        );

        // 2. Post-fold legacy_mul cleanup in opt.rs simplify():
        let build_legacy_mul_case = |bits: u32| -> (Module, usize, usize) {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z0, z1]);
            let fa = k2.m.cast(k2.b, Cast::Bitcast, a_i, f32t);
            let fb = k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t);

            let unary_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            k2.m.ptr(unary_f32_ty);
            let unary_f32 =
                k2.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
            let bin_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k2.m.ptr(bin_f32_ty);
            let bin_f32 =
                k2.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
            let res_ret_f32 =
                k2.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let scmp_ty = k2.m.func_ty(res_ret_f32, vec![i32t, f32t]);
            k2.m.ptr(scmp_ty);
            let scmp_fn = k2.m.function(
                "dx.op.sampleCmpLevelZero.f32",
                scmp_ty,
                Some(Attr::ReadOnly),
                false,
            );

            let f0 = k2.m.f32(0.0f32.to_bits());
            let feps = k2.m.f32(1e-6f32.to_bits());
            let f1 = k2.m.f32(1.0f32.to_bits());
            let (op25, op35, op36, op65) =
                (k2.m.i32(25), k2.m.i32(35), k2.m.i32(36), k2.m.i32(65));

            // Half-finite legacy_mul with provably nonzero-finite factor `clamp(fa, 1e-6, 1.0)`:
            let cl_lo = k2.m.call(k2.b, bin_f32, vec![op35, fa, feps]);
            let cl = k2.m.call(k2.b, bin_f32, vec![op36, cl_lo, f1]);
            let m_half = k2.m.bin(k2.b, Bin::Mul, cl, fb);
            let c_half = k2.m.cmp(k2.b, pred::OEQ, cl, f0);
            let sel_half = k2.m.select(k2.b, c_half, f0, m_half);

            // Full legacy_mul with `rsqrt(FMax(fa, 1e-6))` * `sampleCmp`: both finite!
            let rsq = k2.m.call(k2.b, unary_f32, vec![op25, cl_lo]);
            let scmp_r = k2.m.call(k2.b, scmp_fn, vec![op65, fb]);
            let scmp = k2.m.extract(k2.b, scmp_r, 0);
            let m_full = k2.m.bin(k2.b, Bin::Mul, rsq, scmp);
            let c_a = k2.m.cmp(k2.b, pred::OEQ, rsq, f0);
            let c_b = k2.m.cmp(k2.b, pred::OEQ, scmp, f0);
            let c_or = k2.m.bin(k2.b, Bin::Or, c_a, c_b);
            let sel_full = k2.m.select(k2.b, c_or, f0, m_full);

            let out0 = k2.m.cast(k2.b, Cast::Bitcast, sel_half, i32t);
            let out1 = k2.m.cast(k2.b, Cast::Bitcast, sel_full, i32t);
            k2.m.call(k2.b, k2.writes, vec![out0, out1]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            let selects = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmps = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            k2.m.write();
            (k2.m, selects, cmps)
        };

        // At bits=0: half-finite nonzero-finite folds unconditionally (0 selects for it),
        // while finite*finite (rsqrt * sampleCmp) keeps its 1 select + 2 cmps.
        let (_, sel0, cmp0) = build_legacy_mul_case(0);
        assert_eq!(sel0, 1, "at bits=0, nonzero-finite half-finite folds, finite*finite stays guarded");
        assert_eq!(cmp0, 2);

        // At bits=2 the same: finite factors of unknown sign keep both compares, as
        // `-3 * 0` would be -0 where the select gives +0.
        let (_, sel2, cmp2) = build_legacy_mul_case(2);
        assert_eq!(sel2, 1, "at bits=2, finite*finite of unknown sign must stay guarded");
        assert_eq!(cmp2, 2);
        let _ = f_unk2;
    }

    fn eval_peel_test(m: &Module, inputs: &[u32]) -> Vec<(u32, u32)> {
        let mut vals: Vec<Option<u32>> = vec![None; m.insts.len()];
        let mut out = Vec::new();
        let eval = |vals: &[Option<u32>], v: V| -> u32 {
            match v {
                V::Inst(i) => vals[i as usize].expect("defined before use"),
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(x) => x as u32,
                    Const::Float(bits) => bits,
                    _ => 0,
                },
                _ => panic!("unexpected value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u32)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &m.insts[p as usize].op else {
                        panic!("expected phi")
                    };
                    let &(v, _) = inc.iter().find(|x| x.1 == from).expect("phi pred");
                    (p, eval(&vals, v))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let mask = if m.int_bits(inst.ty) == Some(1) { 1u32 } else { u32::MAX };
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        (match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            _ => panic!("unexpected bin {op:?}"),
                        }) & mask
                    }
                    Op::Cmp(p, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        u32::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IULT => x < y,
                            pred::IUGE => x >= y,
                            _ => panic!("unexpected cmp {p}"),
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u32> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        if name.contains("Load") {
                            inputs[a[0] as usize]
                        } else if name.contains("Store") {
                            out.push((a[0], a[1]));
                            0
                        } else {
                            a[0]
                        }
                    }
                    other => panic!("unexpected op {other:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            match blk.term.expect("terminated") {
                Term::Br(t) => b = t,
                Term::CondBr(c, t, f) => b = if eval(&vals, c) != 0 { t } else { f },
                Term::Ret => return out,
            }
        }
        panic!("did not terminate");
    }

    #[test]
    fn peel_guards_cs_only_and_keeps_sound_boundaries() {
        assert!(crate::emit::lower::parse_bool_default_on(None));
        assert!(crate::emit::lower::parse_bool_default_on(Some("1")));
        assert!(crate::emit::lower::parse_bool_default_on(Some("on")));
        assert!(!crate::emit::lower::parse_bool_default_on(Some("0")));
        assert!(!crate::emit::lower::parse_bool_default_on(Some("off")));
        assert!(!crate::emit::lower::parse_bool_default_on(Some("false")));
        assert!(!crate::emit::lower::parse_bool_default_on(Some("no")));

        let build = || {
            let Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(fty);
            let wave = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
            let (k0, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
            let x = m.call(b, reads, vec![k0, k0]);
            let old1 = m.call(b, reads, vec![k1, k1]);
            let old2 = m.call(b, reads, vec![k2, k2]);
            let y = m.call(b, reads, vec![k3, k3]);
            let g = m.cmp(b, pred::NE, x, k0);
            let inner_c = m.cmp(b, pred::EQ, y, k1);

            let t1 = m.bin(b, Bin::Add, x, k4);
            let sel_a = m.select(b, g, t1, old1);
            let cg = m.bin(b, Bin::And, inner_c, g);
            let s_inner = m.select(b, cg, y, sel_a);
            let sel_b = m.select(b, g, s_inner, old1);
            let t2 = m.bin(b, Bin::Mul, sel_b, k2);
            let s_out = m.select(b, g, t2, old2);
            m.call(b, writes, vec![k0, s_out]);

            // Cross-lane op inside `CondBr(g)` MUST NOT peel pre-branch `select(g, ...)`.
            let s_wave = m.select(b, g, x, old1);
            let then_b = m.new_block();
            let done_b = m.new_block();
            m.terminate(b, Term::CondBr(g, then_b, done_b));
            let w = m.call(then_b, wave, vec![s_wave, k0]);
            m.call(then_b, writes, vec![k1, w]);
            m.terminate(then_b, Term::Br(done_b));
            m.terminate(done_b, Term::Ret);
            (m, b)
        };

        let cases = [[0, 11, 22, 1], [5, 11, 22, 1], [5, 11, 22, 9], [0, 7, 3, 9]];
        // CS (`peel_guards = true`): peels `sel_a` and `sel_b`, keeping `s_inner`, `s_out`, `s_wave` (3 selects).
        let (mut m_cs, b_cs) = build();
        let expected: Vec<_> = cases.iter().map(|vals| eval_peel_test(&m_cs, vals)).collect();
        m_cs.optimise_with(DEAD | FOLD | FACTS, true);
        let cs_selects = m_cs.blocks[b_cs]
            .body
            .iter()
            .filter(|&&i| matches!(m_cs.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(cs_selects, 3, "CS peel_guards must peel sel_a and sel_b");
        for (vals, exp) in cases.iter().zip(&expected) {
            assert_eq!(*exp, eval_peel_test(&m_cs, vals));
        }
        m_cs.write();

        // Non-CS (`peel_guards = false`): does NOT run peel_guards (`sel_a` and `sel_b` remain).
        let (mut m_ps, b_ps) = build();
        m_ps.optimise_with(DEAD | FOLD | FACTS, false);
        let ps_selects = m_ps.blocks[b_ps]
            .body
            .iter()
            .filter(|&&i| matches!(m_ps.insts[i as usize].op, Op::Select(..)))
            .count();
        assert!(ps_selects > cs_selects, "non-CS must not peel guards ({ps_selects} vs {cs_selects})");
        m_ps.write();
    }

    #[test]
    fn peel_guards_respects_loop_carried_guard_phis() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (k0, k1, k3) = (m.i32(0), m.i32(1), m.i32(3));
        let init_v = m.call(b, reads, vec![k0, k0]);
        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(b, Term::Br(head));

        let cnt = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let g_iter = m.cmp(head, pred::NE, cnt, k0);
        let next_raw = m.bin(head, Bin::Add, acc, k1);
        let acc_next = m.select(head, g_iter, next_raw, acc);
        let out_iter = m.select(head, g_iter, acc, k0);
        m.call(head, writes, vec![cnt, out_iter]);
        let cnt_next = m.bin(head, Bin::Add, cnt, k1);
        let more = m.cmp(head, pred::IULT, cnt_next, k3);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(cnt, vec![(k0, b), (cnt_next, head)]);
        m.set_phi(acc, vec![(init_v, b), (acc_next, head)]);
        m.terminate(exit, Term::Ret);

        let cases = [[0], [10], [42]];
        let expected: Vec<_> = cases.iter().map(|vals| eval_peel_test(&m, vals)).collect();
        m.optimise_with(DEAD | FOLD | FACTS, true);
        for (vals, exp) in cases.iter().zip(expected) {
            assert_eq!(exp, eval_peel_test(&m, vals));
        }
        m.write();
    }
}
