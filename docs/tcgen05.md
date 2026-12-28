# `tcgen05` (Blackwell Tensor Memory & MMA): SASS Notes

CUDA 13.4, sm_100a / sm_103a / sm_107a. Listings are sm_100a unless noted.

Blackwell's 5th-gen Tensor Core (`tcgen05`) operates on dedicated per-SM Tensor Memory (TMEM) and issues warp-wide (`UTC*`) instructions on the uniform datapath.

## TMEM lifecycle (`UTCATOMSWS`)

Each SM has a bitmap of allocated TMEM columns, one bit per block of 32 columns. `tcgen05.alloc` and `tcgen05.dealloc` update it atomically with `UTCATOMSWS`.

`ptxas` also keeps each CTA's own state in 32 bytes of reserved smem at `0x40` (`__nv_reservedSMEM_tcgen05_partition`):

| Offset  | Contents                                                | Used by                              |
| ------- | ------------------------------------------------------- | ------------------------------------ |
| `+0x08` | `mbarrier` for the `.cta_group::2` handshake            | `alloc`                              |
| `+0x10` | parity to wait for on that `mbarrier`                   | `alloc`                              |
| `+0x14` | mask of the blocks this CTA holds                       | set by `alloc`, cleared by `dealloc` |
| `+0x18` | mask of the first block of each allocation              | set by `alloc`, cleared by `dealloc` |
| `+0x1c` | flag: 1 = relinquished, 2 = allocated with `.exclusive` | debug checks only                    |

The two masks are only for error checking: `dealloc` traps if its arguments do not match them, and bits still set when the kernel ends give `cudaErrorTensorMemoryLeak`. The SM's bitmap is what decides which columns are free.

The listings below leave out how addresses, masks and predicates are computed, and give their values in comments.

### Allocating (`UTCATOMSWS.FIND_AND_SET`)

```
// tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [taddr], 128
     ELECT P0, URZ, PT
@!P0 BRA .L_done
     DEPBAR.LE SB1, 0x36                           // not emitted on sm_107a
     // .ALIGN: the first block is a multiple of the requested size
     UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR4, UR6   // UR6 = 4 blocks -> UP0 = success, UR4 = first block
     BRA.U UP0, .L_found
.L_retry:
     NANOSLEEP 0x64
     DEPBAR.LE SB0, 0x36
     UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR4, UR4   // input UR4 = 4 blocks
     BRA.U !UP0, .L_retry
.L_found:
     ATOMS.OR RZ, [UR5+0x14], R2                   // UR5 = reserved smem, R2 = blocks taken
     ATOMS.OR RZ, [UR5+0x18], R3                   // R3 = first block
     STS [UR7], R0                                 // taddr = UR4 * 32
.L_done:
     WARPSYNC.ALL
```

- **Blocking is a software loop**: `UTCATOMSWS.FIND_AND_SET` itself returns at once, with `UP0` false if there is no room. The warp then sleeps and tries again.
- **The branch is `ptxas`'s choice**: only `ATOMS.OR` and `STS` are per-lane, while `UTCATOMSWS` runs once per warp however many lanes are active. Patching the SASS to drop the branch and put `@P0` on just those three also works, and cuts an uncontended `alloc` from 198 to 126 cycles (GB200 / GB300), or 114 if the masks are dropped too. Moving the branch to just those three saves nothing, so the cost is the branch itself.

**`.cta_group::2`**: the even-rank CTA is the leader of its pair. It runs the loop above with `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN`, then sends the TMEM base address to its peer with `st.async` (`STAS`).

The handshake uses the `mbarrier` in each CTA's reserved smem:

- **The peer's `mbarrier`** signals that the base address has arrived.
- **The leader's `mbarrier`** signals that the peer has read it, so the leader's next `alloc` can send another one.

The kernel's SASS initializes neither the `mbarrier`s nor the parity. Every CTA starts with them already set, even when it reuses the smem of an earlier CTA: the `mbarrier` has a count of 1 and is in phase 0, and the parity to wait for is 1 in the leader and 0 in the peer. The leader's first wait therefore passes at once. Each `alloc` then flips the parity in both CTAs (not shown, like the mask updates).

```
// leader (even rank), after the loop; R0 = own reserved smem
     (spin on SYNCS.PHASECHK.TRANS64.TRYWAIT [R0+URZ+0x8])   // peer has read the previous base address
     SYNCS.ARRIVE.TRANS64.RED RZ, [R7+URZ], R8     // R7 = peer's mbarrier: arrive, expect R8 = 4 bytes
     STS [UR4], R10                                // own taddr
     STAS [R6.64], R4                              // R4 = base address / 32 -> peer's taddr, completes 4 bytes

// peer (odd rank); R0 = own reserved smem
     (spin on SYNCS.PHASECHK.TRANS64.TRYWAIT [R0+URZ+0x8])   // base address has arrived
     LDS R4, [UR6]
     STS [UR6], R6                                 // own taddr = R4 * 32
     SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [R2+URZ], RZ  // R2 = leader's mbarrier: base address read
```

With a single `alloc` in the kernel, the leader's wait and the peer's arrive are not needed, but `ptxas` still emits them. With more, a missing arrive hangs the leader's next `alloc`.

**`.exclusive`** (PTX 9.4, `sm_100f+`) uses the same sequences with two changes: `FIND_AND_SET` has no `.ALIGN` and always requests all of TMEM (512 columns on `sm_100f`, 576 on `sm_107f`), and the flag at `+0x1c` is set to 2.

### Deallocating (`UTCATOMSWS.AND`)

```
// tcgen05.dealloc.cta_group::1.sync.aligned.b32 taddr, 128 (same for ::2, no handshake)
     LDS R3, [UR4+0x14]                            // UR4 = reserved smem
@P0  BRA .L_trap_not_allocated                     // P0 = the CTA does not hold all these blocks
     LDS R3, [UR4+0x18]
@P0  BRA .L_trap_not_from_alloc                    // P0 = taddr is not the start of an allocation
     UTCATOMSWS.AND URZ, UR5                       // UR5 = ~blocks to free; clear the SM's bits
@P0  ATOMS.AND RZ, [UR4+0x14], R2                  // P0 = one lane; clear the CTA's masks
@P0  ATOMS.AND RZ, [UR4+0x18], R3
```

- **The address checks are always on**: unlike the other `tcgen05` checks, they do not need `-g`. Freeing too few columns passes them, and shows up as the leak error instead.
- **`dealloc` does not wait for TMEM accesses in flight**, so a later CTA could reuse the columns while they are still being accessed. Before it, finish the accesses in every warp (`wait::ld` / `wait::st`, or `commit` and its `mbarrier` for `UTC*` ops), then use a barrier (a cluster barrier for `.cta_group::2`). Any warp of the CTA can deallocate.

### Letting the next CTA launch (`UVIRTCOUNT.DEALLOC`)

From Blackwell on, each SM has a launch budget of 128 units, shared by all kernels. `EIATTR_VRC_CTA_INIT_COUNT` in a kernel's metadata is the number of units each of its CTAs takes, and a CTA launches only when the SM has that many left.

`ptxas` uses this budget to keep `tcgen05` CTAs apart. It sets the count to 128 if the kernel contains any `tcgen05` instruction other than `relinquish_alloc_permit`, and to 0 otherwise. By default, an SM therefore runs one `tcgen05` CTA at a time, whichever kernel it comes from, while CTAs of other kernels can run next to it.

A CTA returns its units when it exits. `dealloc` does not return them, but `relinquish_alloc_permit` does:

```
// tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned (same for ::2)
     UVIRTCOUNT.DEALLOC.SMPOOL 0x80                // return 128 units, once per CTA
     ELECT P0, URZ, PT
@P0  STS.U8 [UR4+0x1c], R0                         // UR4 = reserved smem, R0 = 1 (relinquished)
```

Nothing in `UVIRTCOUNT` is tied to TMEM, but we found no other PTX instruction that emits it.

Where to relinquish depends on whether `tcgen05` CTAs should share an SM:

- **To share**, relinquish right after the last `alloc`. The next CTA can then launch while this one is still running, if there is also room for its smem and registers. An allocation smaller than 512 columns may no longer start at column 0, so read its address from `taddr`. After `alloc.exclusive`, the next CTA can launch, but its `alloc` spins until this one deallocates.
- **To not share**, relinquish after `dealloc` or not at all. If all `tcgen05` kernels do this, each CTA has the SM's TMEM to itself, and its first allocation starts at column 0.

`cudaOccupancyMaxActiveBlocksPerMultiprocessor` ignores the relinquish and returns 1 either way.
