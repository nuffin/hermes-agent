---
title: "State DB Recovery"
description: "Design proposal for recovering a single profile's state.db through the running host gateway without interrupting other profiles"
---

# State database recovery

This page currently documents a design proposal for profile-scoped recovery of
a profile's SQLite state database (`state.db`). It is a documentation update,
not a description of shipped behavior: the store still fails closed whenever
`state.db` or its WAL generation is replaced under a live holder, and the only
supported repair remains the documented stop-the-gateway procedure.

## Profile-scoped recovery through the running gateway

> **Status: proposal.** Everything in this section is a design proposal for a
> future change. Nothing described here is implemented or verified at runtime
> today, and it does not change current fail-closed behavior.

### Observed phenomenon

A profile can become unavailable with `storage_unavailable` after `state.db`
(or its WAL generation) is replaced or deleted — for example by a snapshot
restore, a forensic capture that moves the file aside, or an operator
recreating the database — while a shared host gateway still holds the retired
generation open. The store then fails closed for that profile: opening it
raises `StateDbReplacedError` (or the equivalent retired-generation refusal),
and every CLI, gateway, and doctor path that needs the profile's store
reports the profile as unavailable rather than risk writing through a stale
handle.

The current documented guidance for this state is to stop the host gateway
before replacing or repairing the file. On a host where one gateway serves
multiple profiles, that requirement is the real operational cost: stopping the
gateway interrupts every profile's sessions, message delivery, and spool
processing, so repairing one profile takes all profiles down with it.

### Investigation: what the failure actually is

The `StateDbReplacedError` / retired-WAL fail-closed behavior is
safety-critical and must not be weakened. An open SQLite connection together
with its `-wal` and `-shm` sidecars is one live database image; a file that
appears at the same path afterwards is a different generation (in practice a
different inode), and letting holders of both generations write produces
interleaved WAL frames and divergent databases.

That said, a persistent SQLite connection is not itself a permanent exclusive
lock. WAL (and rollback-journal) locking serializes writers only for the
duration of each write transaction; between transactions other processes may
open, read, and write the same file. There is no enduring global read lock
that makes replacement impossible or inherently corrupting — the hazard is
*lifecycle*, not locking.

The actual defect this proposal targets is therefore lifecycle/recovery
coupling: the retired generation stays alive only because the gateway holds a
long-lived store handle for the profile, and the only supported way to retire
that handle today is stopping the whole process. The seams a scoped fix needs
already exist: the gateway's control socket (the one `gateway stop`/status
commands use) and the doctor/admin command paths that already diagnose a
profile's store state.

### Rejected unsafe workarounds

These must all stay out of any fix, and operators must not do them by hand:

- **`touch`ing or truncating a replacement `state.db` in place** to satisfy a
  file-identity check. It makes two different database images share one path:
  the gateway can keep writing through its old descriptor into the retired
  inode while new opens see the new file. The result is split-brain writes and
  interleaved WAL frames that can corrupt both images.
- **Copying another profile's database** over the broken profile's file. It
  imports foreign sessions, leases, and receipts into the profile — silent
  cross-profile data corruption, and it destroys the evidence of what the
  damaged profile actually held.
- **Deleting `state.db-wal` / `state.db-shm` sidecars while a holder is
  live.** The sidecars are part of the live database image; removing them
  discards committed-but-not-checkpointed transactions and the shared-memory
  index, and the next open can lose or corrupt data. It also destroys the WAL
  evidence needed to reconstruct what the retired generation contained.
- **Bypassing the generation/replaced-file checks** (forcing the store open).
  This converts a detected, contained failure — profile unavailable, data
  preserved — into undetected divergence: lost sessions, broken lease and
  receipt ownership, duplicated or dropped transcripts.

Each of these trades an explicit, recoverable condition for a silent,
uncontained one.

### Proposed smallest safe change

A **profile-targeted doctor-to-gateway control request**: when `hermes doctor`
(or the equivalent admin path) finds a profile in the replaced/retired-
generation state, it sends one scoped request over the gateway's existing
control socket, naming exactly that profile. The gateway — not the operator —
then performs the lifecycle transition for that profile only:

1. **Admission/drain of the selected profile only.** The gateway stops
   admitting new sessions and messages for the named profile and lets
   in-flight work for it finish or spill to the profile's fallbacks. Other
   profiles are not drained and keep serving.
2. **Close and verify.** The gateway closes the profile's `StoreHandle` and
   verifies that no descriptor or handle in the process still references the
   retired generation, recording the retired generation's identity (device/
   inode and generation marker) for the repair audit trail.
3. **Preserve evidence and pending data.** Pending transcripts go to the
   profile's per-session JSONL fallback and the gateway pending-message spool,
   exactly as they do today for quarantined handles; the retired `state.db`
   and its `-wal`/`-shm` sidecars are renamed aside, never deleted, so WAL
   evidence survives for forensics and offline recovery.
4. **Reopen or initialize only after old handles are gone.** The re-admission
   path re-checks the file identity/generation and only then opens the
   replacement file — or initializes a fresh database when the operator
   explicitly requested re-initialization.
5. **Fail closed.** If safe ownership cannot be established — an unknown or
   stale holder, a drain that exceeds its bound, a generation mismatch after
   close, or a requester not authorized for that profile — the gateway refuses
   the repair and reports an explicit blocked / manual-intervention status.
   The documented whole-gateway stop remains the fallback.

The request itself is scoped and authorized like other admin control
commands: a request naming a profile the requester may not touch, or whose
target identity does not match the store's actual identity, is rejected and
logged.

### Required tests

The change would need, at minimum:

- **No-holder initialization:** repair/re-init succeeds when no gateway or
  other holder has the profile's store open.
- **Replaced/deleted generation recovery:** the full retire → close → verify →
  reopen sequence with a live gateway holding the old generation, for both a
  replaced and a deleted file.
- **Repeated/idempotent repair:** running the doctor repair twice converges
  without double-spooling or reopening twice.
- **Unauthorized / mismatched profile target:** a control request for a
  profile the requester is not authorized for, or whose target identity does
  not match, is refused.
- **Concurrent active other profile continuity:** another profile with live
  sessions during the repair never drops a message or loses its handle.
- **Stale-holder refusal:** a holder that fails to drain or close within its
  bound leaves the profile blocked with an explicit status and no forced
  reopen.
- **Pending spool/transcript preservation:** messages arriving during the
  drain land in the spool/JSONL fallbacks and are replayed after reopen
  without loss or duplication.
- **No cross-profile shutdown:** the gateway process and every other
  profile's store stay up throughout (no regression to whole-process stop).
- **SQLite lock/performance regression checks:** the added admission and
  drain steps do not lengthen write transactions or introduce lock contention
  for healthy profiles.

### Compatibility and rollout

- **Fail-closed first.** Current behavior is preserved exactly until the
  gateway-owned operation completes: detection and refusal
  (`storage_unavailable`, `StateDbReplacedError`) remain the default, and the
  new path is an additional, explicitly requested transition — not a
  relaxation of the checks.
- **Offline repair stays supported.** Where the gateway is unavailable,
  unresponsive, or its control socket cannot be reached, the existing direct
  offline procedure (stop the gateway, repair, restart) remains the documented
  recovery route.
- **Exact status and audit logging.** The gateway and doctor would surface a
  documented status vocabulary (for example `blocked-foreign-holder`,
  `draining`, `retired-preserved`, `reopened`, `manual-intervention-required`)
  and write an audit record for every transition — requester, profile,
  retired generation identity, preserved file locations, outcome — without
  logging message contents or credentials.
