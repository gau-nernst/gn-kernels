# TMA: SASS Notes

CUDA 13.4, sm_90a–sm_120a (`.GATHER4` sm_100+; `.2CTA`, `.SCATTER4` sm_100a–sm_110a). Listings are sm_100a.

TMA instructions run on the uniform datapath (`U*`, reading `UR`s) and bypass L1 — global transfers move directly between smem and L2, so only `.L2::cache_hint` applies (no L1 cache modifiers).

## Uniform datapath lowering (`elect.sync`, `R2UR`)

SASS `U*` instructions (`UTMALDG`, `UTMASTG`, `UTCHMMA`, `UTCBAR`) issue a single warp-wide operation from `UR`s, whereas in PTX `cp.async.bulk*` and `tcgen05.{mma,cp,commit,shift}` are per-thread (N active lanes must issue N operations). `elect.sync` bridges the two by statically proving to `ptxas` that at most one lane executes the PTX op.

### `elect.sync` + uniform operands

`elect.sync` always elects one active lane (even in a diverged warp), so `ptxas` emits a bare, unpredicated `UTMA*` and eliminates `ELECT` completely (`ELECT` only survives if you branch on it or guard per-lane work):

```
// PTX
     elect.sync _|%p0, 0xffffffff;
@%p0 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
        [%r0], [%rd0, {0, 0}], [%r1];

// SASS (no ELECT, no predicate, no peel loop)
UTMALDG.2D [UR4], [UR8]
```

### `%laneid == 0` + uniform operands

`ptxas` recognizes `SR_LANEID == 0` as at-most-one-lane (no peel loop), but lane 0 could be inactive under warp divergence, so it still checks whether lane 0 is active via `VOTEU.ALL`:

```
// PTX
     mov.u32 %r2, %laneid;
     setp.eq.u32 %p0, %r2, 0;
@%p0 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
        [%r0], [%rd0, {0, 0}], [%r1];

// SASS
S2R R5, SR_LANEID
ISETP.NE.U32.AND P0, PT, R5, RZ, PT        // P0 = (laneid != 0)
VOTEU.ALL UP0, P0                          // UP0 = true iff lane 0 is inactive
@!UP0 UTMALDG.2D [UR4], [UR8]
```

### Unprovable guard / non-uniform operands

When `ptxas` cannot prove at-most-one-lane (e.g. `(tid & 31) == 0`), it emits an `@P0 ELECT P1` / `PLOP3` / `@P0 BRA.U.ANY` peel loop (1 runtime iteration if 1 lane enters, up to 32 if unguarded). Non-uniform `R` operands add an `R2UR.BROADCAST` per `R` operand inside the loop:

```
// C: warp = tid >> 5; if ((tid & 31) == 0) tma_load(...);
// SASS (after branching out lanes where (tid & 31) != 0)
LEA R2, R0.reuse, UR6, 0x5
LEA R0, R0, UR8, 0x1
.L_peel:
@P0 ELECT P1, URZ, PT
@P1 R2UR.BROADCAST UR14, R0
@P1 R2UR.BROADCAST UR12, R2
@P1 PLOP3.LUT P0, PT, P1, PT, PT, 0x8, 0x80   // clear elected lane from P0
    PLOP3.LUT P1, PT, PT, PT, PT, 0x8, 0x80   // reset P1 = false
    UTMALDG.2D [UR12], [UR4]
@P0 BRA.U.ANY .L_peel                         // loop while any lane still in P0
```

### Warp-uniform derivation and hoisting

- **Uniform warp ID**: `ptxas` does not prove `threadIdx.x >> 5` warp-uniform on its own. Materializing it once via `__shfl_sync(0xffffffff, threadIdx.x >> 5, 0)` puts derived math in `UR`s (`ULEA`); seeing `R2UR` in a hot TMA/MMA loop means a uniform value fell back to `R`:

```
// C: warp = __shfl_sync(0xffffffff, tid >> 5, 0);
// SASS
SHFL.IDX PT, R0, R0, RZ, 0x1f
R2UR UR8, R0                               // warp id -> UR once
ULEA UR4, UR8, UR4, 0xa                    // uniform smem_addr + warp * 1024
ULEA UR6, UR8, UR6, 0x6                    // uniform coord0 + warp * 64
```

- **Hoisting `elect.sync`**: `ptxas` does not CSE or hoist surviving `ELECT` instructions because `elect.sync` depends on the active lane mask. Hoisting `const bool leader = elect_one();` out of a loop still lets `ptxas` eliminate `ELECT` for pure uniform `UTMA*` ops; add `__syncwarp()` after any in-loop op that can diverge lanes (e.g. a per-lane `try_wait` spin).

## Global → shared (`UTMALDG`, `UBLKCP.S.*`)

Both `[URx]` operands print only the base `UR`; the tuple width is implicit in the opcode and dimension. Unlike [LDG/STG](data_movement.md#ldg-and-stg), `desc[URx]` only appears when `.L2::cache_hint` is passed:

```
// Tensor loads (cp.async.bulk.tensor.{1d..5d})
// [UR4] -> UR4..UR7: {smem_addr, mbar_addr, coord0, coord1}  (2+D URs for .1D–.5D)
// [UR8] -> UR8..UR9: 64-bit tensormap pointer
UTMALDG.2D           [UR4], [UR8]
UTMALDG.2D           [UR8], [UR6], desc[UR4]       // + .L2::cache_hint (UR4..UR5)
UTMALDG.2D.MULTICAST [UR8], [UR6], UR4             // + 16-bit cluster mask in UR4
UTMALDG.2D.2CTA      [UR4], [UR8]                  // + .cta_group::2 (sm_100a–sm_110a)
UTMALDG.2D.GATHER4   [UR8], [UR16]                 // [UR8]: 7 URs {smem_addr, mbar_addr, col, row0..row3}

// 1D bulk loads (cp.async.bulk: [dst], [src], size_ur)
// [UR6]: {smem_addr, mbar_addr}
// [UR8]: 64-bit gmem ptr
//  UR4 : (mask << 16) | (bytes >> 4)
UBLKCP.S.G           [UR6], [UR8], UR4
UBLKCP.S.G           [UR6], [UR8], UR4, desc[UR2]  // + .L2::cache_hint
UBLKCP.S.G.MULTICAST [UR6], [UR8], UR4             // runtime size/mask packed via USHF.R.U32.HI + UPRMT
UBLKCP.S.S           [UR6], [UR2], UR4             // smem -> DSMEM ([UR2]: 1 UR src smem_addr)
```

`.2CTA` keeps the same operand tuple as plain `UTMALDG`, but `mbar_addr` can be in either CTA of the destination's pair (so either CTA's load can signal the leader CTA's `mbarrier`; see [below](#loading-into-other-ctas-multicast-2cta)).

### Completion (`mbarrier`)

G2S loads complete via `mbarrier::complete_tx::bytes` paired with `mbarrier.arrive.expect_tx` (`SYNCS.ARRIVE.TRANS64`, a **per-lane** op where each lane adds 1 arrival and its `tx_bytes`). Unlike `UTMALDG`, `SYNCS.ARRIVE` does not need `elect.sync` specifically — a single-lane guard (`elect.sync` or `laneid == 0`) is recommended, or all 32 lanes can arrive unpredicated (`count = 32`, `bytes / 32`) when converged:

```
// 1) Recommended: single-lane arrive (mbar count = 1; elect.sync or laneid == 0)
    ELECT P0, URZ, PT
@P0 SYNCS.ARRIVE.TRANS64 RZ, [UR7], R2     // per-lane: predicate survives (hoistable)
    UTMALDG.2D [UR8], [UR4]                // warp-wide: stays unpredicated

// 2) Predicate-free alternative (mbar count = 32, tx_bytes = bytes / 32; converged warp)
    SYNCS.ARRIVE.TRANS64 RZ, [UR7], R2     // unpredicated; 32 lanes update the same mbar
    UTMALDG.2D [UR8], [UR4]
```

- **`.relaxed` arrive is enough**: the issuer is not publishing generic writes — TMA's `complete_tx` and the consumer's `.acquire` wait establish visibility (`.release.cluster` adds an unnecessary `MEMBAR`).
- **Order of `arrive.expect_tx` vs. `UTMALDG` does not matter**: `tx_count` is signed and the phase only flips when both `pending_arrivals == 0` and `tx_count == 0`, so TMA completing early (`+bytes`) cannot flip the phase before `arrive.expect_tx` (`-bytes`, `arrivals += 1`). If `expect_tx` and `arrive` are separate instructions, `expect_tx` must precede the final `arrive`.

Consumers wait with `mbarrier.try_wait.parity` (see [`mbarrier`](sync.md#mbarrier-syncs)), which makes TMA smem writes visible to subsequent `LDS`/`LDSM`.

### Loading into other CTAs (`.MULTICAST`, `.2CTA`)

The destination can be any CTA in the cluster (`shared::cluster`), with or without `.2CTA`. `shared::cta` and `shared::cluster` destinations compile to the same instruction; the target CTA is part of the address. What differs is which `mbarrier` gets the `complete_tx`. CTAs `(0,1)`, `(2,3)`, ... form pairs:

| Form                   | Data lands in         | `complete_tx` lands in             |
| ---------------------- | --------------------- | ---------------------------------- |
| plain                  | CTA of `smem_addr`    | CTA of `smem_addr`                 |
| `.2CTA`                | CTA of `smem_addr`    | CTA of `mbar_addr`                 |
| `.MULTICAST`           | every CTA in the mask | every CTA in the mask              |
| `.2CTA` + `.MULTICAST` | every CTA in the mask | one CTA of each destination's pair |

- **Which CTA `mbar_addr` may point to**:
  - plain, `.MULTICAST`: only the offset bits are used. The CTA bits are silently ignored, so the signal goes to each destination's own CTA.
  - `.2CTA`: the CTA bits pick the destination or its pair peer. Any other CTA faults (illegal instruction).
  - `.2CTA` + `.MULTICAST`: the CTA bits only pick even or odd. The signal goes to that CTA of each destination's pair.
- **Multicast takes its CTAs from the mask alone**: mask bit `i` is `%cluster_ctarank` `i`, whichever CTA issues the load. The CTA bits of `smem_addr` are ignored, not combined with the mask; its offset bits apply in every destination. The issuing CTA is not included unless its bit is set.
- **The signal follows the destination, not the issuer**: if CTA 0 loads into CTA 2, only CTA 2 (or CTA 3 with `.2CTA`) can get the `complete_tx`.

### Smem handoff after generic reads

Generic reads (`LDS`, `LDSM`) of a slot must have completed before the next TMA G2S overwrites it. There is no data to make visible, so waiting for the reads is enough. PTX does not order generic-proxy reads before async-proxy writes without a proxy fence, so `ptxas` could even reorder the two. What it emits:

```
LDS R0, [UR4]                  // wr=SB0
UBLKCP.S.G [UR4], [UR6], UR10  // no wait on SB0
```

In SASS, making `UBLKCP` wait on `SB0` is enough (`SB0` clears once the `LDS` data is back). `ptxas` does not emit that, so we need a cross-proxy fence. The **smem read-only fence** (PTX 9.4 / CUDA 13.4) is sufficient, lowering to effectively the same scoreboard wait (`ptxas` 13.4):

```
// fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster
LDS R0, [UR4]                  // wr=SB0
NOP                            // wait=SB0-SB5
UBLKCP.S.G [UR4], [UR6], UR10
```

Note: Using the loaded registers before the TMA issue can give the same wait as a side effect. Don't rely on it: `ptxas` can move that use below the TMA issue.

A more common option (and the usual one before PTX 9.4) is `fence.proxy.async.shared::cta`, but it's heavier than needed here, since it covers prior generic smem writes too:

```
LDS R0, [UR4]                  // wr=SB0
MEMBAR.ALL.CTA                 // rd=SB4
FENCE.VIEW.ASYNC.S             // wait=SB4, wr=SB4
UBLKCP.S.G [UR4], [UR6], UR10  // wait=SB4
```

Here nothing waits on `SB0`. `MEMBAR.ALL.CTA` only orders generic accesses, so it is not enough alone. `UBLKCP` waits on the scoreboard set by `FENCE.VIEW.ASYNC.S`, which clears only once earlier generic smem accesses in the CTA have completed, with writes visible to the async proxy (see [What the proxy fence does](memory_ordering.md#what-the-proxy-fence-does)).

**Across warps**, the sync (an "empty" `mbarrier` or `bar.sync`) does not replace the fence: neither `SYNCS.ARRIVE` (even `.release.cta`) nor `BAR.SYNC` waits for earlier `LDS` to finish. The fence can go on either side:

- **Reader, before the sync**: either fence.
- **Issuer, between the sync and the TMA issue**: only `fence.proxy.async.shared::cta`. The smem read-only fence does not cover another warp's `LDS` (in SASS, scoreboards are per warp).

## Shared → global (`UTMASTG`, `UTMAREDG`, `UBLKCP.G.S`)

Stores and reduces drop `mbar_addr` from the smem operand:

```
// Tensor stores & reduces ([UR4]: 1+D URs {smem_addr, coord0, coord1})
UTMASTG.2D             [UR4], [UR8]
UTMASTG.2D.SCATTER4    [UR8], [UR14]       // [UR8]: 6 URs {smem_addr, col, row0..row3} (sm_100a–sm_110a)
UTMAREDG.2D.ADD        [UR4], [UR8]

// 1D bulk stores & reduces ([UR8]: gmem dst, [UR6]: 1 UR smem src)
UBLKCP.G.S             [UR8], [UR6], UR4
UBLKRED.G.S.ADD.F32.RN [UR8], [UR6], UR4
```

### Smem handoff after generic writes

Generic smem writes must first be made visible to the async TMA proxy with `fence.proxy.async.shared::cta`:

```
STS [R2], R0
MEMBAR.ALL.CTA                 // rd=SB4
FENCE.VIEW.ASYNC.S             // wait=SB4, wr=SB4
UBLKCP.G.S [UR8], [UR6], UR4   // wait=SB4
```

`STS` has no scoreboard for its data being in smem: its `rd` clears once `R2` (address) and `R0` (data) are read. The TMA issue waits on the scoreboard of `FENCE.VIEW.ASYNC.S` instead, which clears only once the data is in smem and visible to the async proxy (see [What the proxy fence does](memory_ordering.md#what-the-proxy-fence-does)).

**Across warps**, the sync does not replace the fence here either. `fence.proxy.async.shared::cta` can go in each producer before the sync, or in the issuer between the sync and the TMA issue.

### Completion (`bulk_group`)

Completion is tracked via `bulk_group` on scoreboard `SB0`:

```
UTMACMDFLUSH          // cp.async.bulk.commit_group
DEPBAR.LE SB0, 0x1    // cp.async.bulk.wait_group 1
CCTL.IVALL            // omitted by wait_group.read 1
```

- **Only `UTMASTG` needs `elect.sync`**: calling `commit_group` and `wait_group[.read]` from all lanes emits a single unpredicated `UTMACMDFLUSH` / `DEPBAR.LE SB0` (no peel loop); guarding them with `elect.sync` keeps `ELECT` + `@!P0 BRA`. (Formally, PTX `bulk_group` is per-thread, though `SB0` is warp-wide in SASS.)
- **`DEPBAR.LE SB0, N`**: `UTMACMDFLUSH` (and `cp.async`'s `LDGDEPBAR`) implicitly commit onto `SB0` with no scoreboard operand printed; `DEPBAR.LE SB0, N` explicitly waits for `SB0 <= N` (control-word waits only test `== 0`), allowing `N` groups in flight. While groups are live, `SB0` is reserved for async groups (and shared if `cp.async` and TMA stores are mixed); otherwise `SB0`–`SB5` are general-purpose.
- **Why `.read` omits `CCTL.IVALL`**: both forms emit the exact same `DEPBAR.LE SB0, N` (no `MEMBAR`), so on current hardware `SB0` already tracks completion to L2; full `wait_group` only adds `CCTL.IVALL` (local L1 global-data invalidate, see [memory_ordering.md](memory_ordering.md)) because TMA stores bypass L1. In PTX, `.read` only promises smem-read completion (no global-visibility guarantee), letting `ptxas` drop `CCTL.IVALL`. This matters if the same SM reads the data back: with the region already in L1, `LDG` after `.read` can return old data.

## Shared → peer shared (`UBLKCP.S.S`)

`cp.async.bulk.shared::cluster.shared::cta` pushes from this CTA's smem to a peer's.

```
// [UR8]: {dst smem_addr, mbar_addr}, [UR5]: src smem_addr, UR7: size
UBLKCP.S.S [UR8], [UR5], UR7
```

Each side follows the rules above:

- **Sender, before issuing `UBLKCP.S.S`**: data written by `STS` needs `fence.proxy.async.shared::cta`, as for S2G (see [Smem handoff after generic writes](#smem-handoff-after-generic-writes)).
- **Receiver, waiting for the data**: wait on an `mbarrier`, as for G2S (see [Completion](#completion-mbarrier)). It must be in the *receiving* CTA. One in the sender never completes, even if the CTA bits of `mbar_addr` point to it.
- **Sender, reusing its source buffer**: nothing local tells the sender that `UBLKCP.S.S` has finished reading it. Before overwriting it, wait for the receiver to arrive back after its `try_wait`.
- **Receiver, exiting**: wait for the data first (see [sync.md](sync.md#exiting-with-remote-operations-in-flight)).

## Prefetch (`UTMAPF`, `UBLKPF`, `UTMACCTL.PF`)

Fire-and-forget prefetches drop `smem_addr` and `mbar_addr`:

```
UTMAPF.L2.2D [UR6], [UR4]    // cp.async.bulk.prefetch.tensor ([UR6]: {coord0, coord1})
UBLKPF.L2    [UR8], UR4      // cp.async.bulk.prefetch ([UR8]: gmem ptr, UR4: size)
UTMACCTL.PF  [UR4]           // prefetch.tensormap ([UR4]: tensormap ptr)
```

Prefetches with uniform operands do **not** need `elect.sync`: `ptxas` emits a single bare `UTMAPF` / `UBLKPF` / `UTMACCTL.PF` across all 32 lanes (no peel loop), whereas guarding them with `elect.sync` keeps a surviving `ELECT` + branch.

## Tensormap

### Memory backing

A tensormap is 128 bytes (64-byte aligned) and `UTMA*` always addresses it via a 64-bit pointer in `[URx]`. Where those 128 bytes live depends on how it is passed (probed on B300, `sm_103a`):

| Form | Probed address | Where the 128 B tensormap lives |
|---|---|---|
| `const __grid_constant__ CUtensorMap` | `0x00000100_04280380` | Kernel param buffer (`c[0x0]` at arg offset `0x380`), mapped into a dedicated VA window |
| `__constant__ CUtensorMap` | `0x000076b8_dd200000` | Module constant-memory allocation in HBM (same VA range as `cudaMalloc`) |
| `const CUtensorMap*` (`cudaMalloc`) | `0x000076b8_dd000200` | Regular HBM (the only form writable from device code) |

### Encoding (H200 `sm_90` / B300 `sm_103a`)

A `CUtensorMap` is 1024 bits (128 B; probed via `cuTensorMapEncodeTiled`, undocumented and subject to change across architectures). Every field below is identical on H200 and B300 except bit `[85]` (`0` on H200, `1` on B300):

| Bits | Field | Encoding |
|---|---|---|
| `[63:0]` | `global_address` | 64-bit base pointer |
| `[70:68]` | `rank` | `rank - 1` |
| `[74:71]` | `data_type` | enum (`U8=0`, `F16=6`, `F32=7`, `BF16=10`, ...) |
| `[76:75]` | `interleave` | `0=none`, `1=16B`, `2=32B` |
| `[78:77]` | `swizzle` | `0=none`, `1=32B`, `2=64B`, `3=128B` |
| `[79]` | `oob_fill` | `0=zero`, `1=NaN` |
| `[82:81]` | `l2_promotion` | `0=none`, `1=64B`, `2=128B`, `3=256B` |
| `[223:96]` | `global_stride[0..3]` lo | 4 × 32-bit low bits of `stride >> 4` |
| `[239:224]` | `global_stride[0..3]` hi | 4 × 4-bit upper nibbles of `stride >> 4` |
| `[415:256]` | `global_dim[0..4]` | 5 × 32-bit `dim - 1` |
| `[430:416]` | `element_stride[0..4]` | 5 × 3-bit `estride - 1` |
| `[447:440]` | `box_dim[0]` | `box_dim[0] - 1` |
| `[479:448]` | `box_dim[1..4]` | 4 × 8-bit `box_dim[i] - 1` |
| `[543:512]` | `tile_bytes` | `prod(box_dim) * sizeof(dtype)` (written by `cuTensorMapEncodeTiled`, untouched by `tensormap.replace`) |
| `[511:480]`, `[1023:544]` | reserved | zero except `[607:576] = 0x10` on H200/B300 |

### Device-side updates and fences

`tensormap.replace` lowers directly to per-field generic stores into these fields (`STG`/`STS`, coalescing adjacent full words like `global_dim[0..1]` into `STG.E.64`, and emitting `LDG`/`LDS` + bit-insert + `STG`/`STS` RMWs for packed fields like `box_dim`). Because it is a plain generic store (no `U*` peel loop), 1 lane should execute it to avoid redundant stores or RMW races — and editing a copy in `.shared::cta` before publishing 128 B once (`tensormap.cp_fenceproxy`) avoids global RMWs.

Release/acquire fences flush the generic store and invalidate both the constant cache and TMA's tensormap cache:

```
// tensormap.replace.tile.global_address.global.b1024.b64 [tmap], addr
STG.E.64 desc[UR4][R2.64], R4    // plain STG (.global) or STS (.shared::cta)

// fence.proxy.tensormap::generic.release.gpu
MEMBAR.ALL.GPU
ERRBAR
CGAERRBAR

// fence.proxy.tensormap::generic.acquire.gpu [tmap], 128
DEPBAR {5,4,3,2,1,0}
CCTL.E.C.LDCU.IV.DEEP [UR4]      // invalidate constant cache for tensormap
UTMACCTL.IV [UR4]                // invalidate TMA tensormap cache
UTMACMDFLUSH
```
