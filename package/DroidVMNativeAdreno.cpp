// SPDX-License-Identifier: BSD-2-Clause-Patent
// NativeAdreno's own user-client ABI (NativeAdrenoABI.h, open type 0x4147) on the guest's virtio GPU. It is what upstream's NativeMetal
// speaks, and Turnip's Darwin backend with TU_DARWIN_VIRTGPU=0; on sheng NativeAdreno serves it by driving the GPU's ring and SMMU. Here
// each method becomes the msm ccmds of a DRM native context, which the host's drm2kgsl serves as it does the 0x4149 clients' and Linux's:
// nothing on the host knows this ABI. The context, its blobs, submissions and fences are DroidVMVirtioGpu3D.cpp's (droidvm_virtgpu_call),
// so the display waits for these clients' work as for the others'.
//
//   BoAlloc, BoImport  the pages (new ones in the task, or the caller's own, wired), which the client may map before BoMap
//   BoMap              GEM_NEW at the address the client chose, and a guest blob over the pages
//   Submit             GEM_SUBMIT: each buffer as its BO and the offset in it
//   WaitFence          the submission's fence on the context's ring
//   GetStatus          the msm shmem's async_error and global_faults
//   GetDeviceInfo      the DRM capset
//   SetPriority        a submitqueue at the host priority nearest to it
//
// The host imports guest pages IO-coherent and the CPU's views are write-back, so no method maintains caches; the ABI's methods for that
// (SubmitManifest and its kin, 19 on) are neither offered in Query's flags nor served.
#include "DroidVMVirtioGpu.h"
#include <IOKit/IOUserClient.h>
#include <kern/clock.h>
#include <stddef.h>
#include <string.h>
#include "NativeAdrenoABI.h"
#include "DroidVMVirtgpuABI.h"

extern "C" IOReturn droidvm_virtgpu_call(void *connection, uint32_t op, task_t task, const void *in, size_t inSize, void *out, size_t outSize);
extern "C" void droidvm_virtgpu_close(void *connection);
extern "C" {
// For peek.py. Connections now, opened, BOs allocated, imported, given a GPU address, submissions, queues moved to another priority,
// refusals; then the last refusal's method, status and input size.
volatile uint64_t droidvm_adreno_stats[8], droidvm_adreno_last_refusal[3];
// Each method's calls and the microseconds spent in them, by its number ([0]: numbers beyond the table).
volatile uint64_t droidvm_adreno_methods[24][2];
}

namespace {
enum : uint32_t {
    CapsetDrmId = 6, ShmemBytes = 16384, Rings = 64,
    CcmdIoctlSimple = 2, CcmdGemNew = 3, CcmdGemSubmit = 7,
    MsmGetParam = 0xc0186440, MsmSubmitqueueNew = 0xc00c644a, MsmSubmitqueueClose = 0x4004644b, MsmPipe3D0 = 0x10,
    MsmParamFaults = 0x09, MsmParamVaStart = 0x0e, MsmParamVaSize = 0x0f,
    MsmBoCachedCoherent = 0x00080000, MsmBoGuestAlloc = 0x80000000u, MsmSubmitCmdBuf = 1, MsmSubmitBoReadWrite = 3,
    // The host drm2kgsl's flag beyond msm's: the queue's work has a deadline (a compositor's frames), run at full clock.
    MsmSubmitqueueDeadline = 0x80000000u,
    // The ABI's methods and flags after this checkout's NativeAdrenoABI.h, as upstream numbers them.
    MethodSetPriority = 17, MethodNote = 18, ParamsMemoryPressure = 4, ParamsImportRwCoherent = 128,
    // A submission whose `reserved` says so describes host imports after its buffers, for the cache maintenance this board needs none of;
    // its record has room for more of them.
    SubmitScopedImports = 0x80000000u, SubmitScopedMask = 0xffff, ScopedBuffers = 160,
    // CPU view tokens (IOConnectMapMemory64's memory types), apart from the user client's own types ('SC', 0xC0DE).
    TokenBase = 0x40000000,
    MaxBos = 1u << 20,
};
struct Capset {   // virgl_renderer_capset_drm, its msm part
    uint32_t wireFormat, major, minor, patch, contextType, pad, hasCachedCoherent, priorities;
    uint64_t vaStart, vaSize;
    uint32_t gpuId, gmemSize;
    uint64_t gmemBase, chipId;
    uint32_t maxFreq, highestBankBit;
    uint64_t ubwcSwizzle, macrotileMode;
    uint32_t hasRaytracing, hasPreemption;
    uint64_t ucheTrapBase;
};
static_assert(sizeof(Capset) == 112, "virgl_renderer_capset_drm");
struct Priority { uint32_t foreground, background; };                       // NativeAdrenoAbiPriority
struct CcmdHeader { uint32_t cmd, len, seqno, responseOffset; };            // vdrm_ccmd_req
struct GemNew { CcmdHeader h; uint64_t iova, size; uint32_t flags, blobId; };
struct SubmitHead { CcmdHeader h; uint32_t flags, queue, bos, commands, fence; };
struct __attribute__((packed, aligned(4))) SubmitBo { uint32_t flags, handle; uint64_t presumed; };   // after a head of 36 bytes
struct __attribute__((packed, aligned(4))) SubmitCommand { uint32_t type, bo, offset, size, pad, relocs; uint64_t relocsAt; };
static_assert(sizeof(GemNew) == 40 && sizeof(SubmitHead) == 36 && sizeof(SubmitBo) == 16 && sizeof(SubmitCommand) == 32, "msm_proto.h");
struct Queue { uint32_t flags, priority, id; };                             // drm_msm_submitqueue
enum : uint32_t { ExecBytes = sizeof(droidvm_virtgpu_execbuffer) + sizeof(SubmitHead) + ScopedBuffers * (sizeof(SubmitBo) + sizeof(SubmitCommand)) };

struct Bo {
    uint64_t bytes, iova;
    DroidVMBlobPages pages;            // until BoMap makes the blob over them
    IOMemoryDescriptor *view;          // the same pages, for the client's CPU views; null for an import, which has its own
    char *metadata;
    uint32_t handle, resource;         // the blob, once BoMap made it
    uint32_t metadataBytes, leases;
    bool used;
};
struct Connection {
    IOUserClient *client;              // the key of its DRM context (droidvm_virtgpu_call)
    IOLock *lock;                      // everything below; held across calls to the device (a BO freed waits for its answer)
    // What a fence wait and GetStatus look at, with which they need not wait for a method that holds `lock`: closed, waiters, ring and
    // the fences' numbers. Written with both locks held. Never held across a call.
    IOLock *fenceLock;
    bool closed;
    uint32_t waiters;                  // calls that use the context without `lock`; a close waits for them
    uint32_t ring;                     // the queue's
    volatile uint8_t *shmem;           // msm_shmem: the host's sequence number, where it answers, and its error counters
    uint32_t seqno, submitFence, nextBlob;
    Queue queue;
    uint32_t wantPriority, wantFlags;  // SetPriority's, taken up once the queue is idle (moveQueue)
    // The ABI's fences are one rising sequence, a ring's too, but each ring has its own: the queue's ring fence plus fenceOffset is the
    // ABI's, and every fence up to fenceBase is of an earlier queue, idle when the queue moved.
    uint64_t lastFence, fenceBase, fenceOffset, ringLast[Rings];
    uint64_t vaStart, vaSize;
    Capset caps;
    Bo *bos;
    uint32_t boCapacity, boHint;       // no free handle is below boHint
    uint8_t *exec;                     // ExecBytes, for an EXECBUFFER
};
// The system could not give the last BO its pages: Query says so, and clients give cached BOs back.
volatile uint32_t gPressure;

void count(unsigned index) { __atomic_add_fetch(&droidvm_adreno_stats[index], 1, __ATOMIC_RELAXED); }
IOReturn virtgpu(Connection *c, uint32_t op, const void *in, size_t inSize, void *out, size_t outSize) {
    return droidvm_virtgpu_call(c->client, op, kernel_task, in, inSize, out, outSize);
}
uint32_t shmemWord(Connection *c, uint32_t offset) { return *reinterpret_cast<volatile uint32_t *>(c->shmem + offset); }

// One ccmd with a response in the shmem (IOCTL_SIMPLE, IOC_INOUT): the response's length goes first, for the host copies back at most that
// much; then the host's sequence number reaches the ccmd's in the same command's processing.
IOReturn ioctlSimple(Connection *c, uint32_t ioctl, void *payload, uint32_t bytes) {
    struct { droidvm_virtgpu_execbuffer e; uint8_t ccmd[sizeof(CcmdHeader) + 4 + 32]; } request = {};
    const uint32_t size = uint32_t(sizeof(CcmdHeader)) + 4 + bytes, answer = 8 + bytes;   // msm_ccmd_ioctl_simple_rsp: length, return value
    if (bytes > 32) return kIOReturnBadArgument;
    const uint32_t at = shmemWord(c, 4);
    if ((at & 3) || at > ShmemBytes - answer) return kIOReturnDeviceError;
    const CcmdHeader header = {CcmdIoctlSimple, size, ++c->seqno, 0};
    memcpy(request.ccmd, &header, sizeof header);
    memcpy(request.ccmd + sizeof header, &ioctl, 4);
    memcpy(request.ccmd + sizeof header + 4, payload, bytes);
    request.e.size = size;
    *reinterpret_cast<volatile uint32_t *>(c->shmem + at) = answer;
    droidvm_virtgpu_execbuffer_reply reply = {};
    const IOReturn status = virtgpu(c, DROIDVM_VIRTGPU_EXECBUFFER, &request, sizeof request.e + size, &reply, sizeof reply);
    if (status) return status;
    for (unsigned i = 0; int32_t(shmemWord(c, 0) - c->seqno) < 0; ++i) {
        if (i == 1000) return kIOReturnTimeout;
        IOSleep(1);
    }
    __asm__ volatile("dmb ishld" ::: "memory");
    int32_t result;
    memcpy(&result, const_cast<const uint8_t *>(c->shmem) + at + 4, 4);
    memcpy(payload, const_cast<const uint8_t *>(c->shmem) + at + 8, bytes);
    return result ? kIOReturnError : kIOReturnSuccess;
}
IOReturn getParam(Connection *c, uint32_t param, uint64_t *value) {
    struct { uint32_t pipe, param; uint64_t value; uint32_t length, pad; } p = {MsmPipe3D0, param, 0, 0, 0};
    const IOReturn status = ioctlSimple(c, MsmGetParam, &p, sizeof p);
    *value = p.value;
    return status;
}
uint32_t priorities(const Connection *c) { return c->caps.priorities ? c->caps.priorities : 1; }

// The DRM context, its msm shmem and its submitqueue.
IOReturn start(Connection *c) {
    const droidvm_virtgpu_get_caps getCaps = {CapsetDrmId, 0};
    IOReturn status = virtgpu(c, DROIDVM_VIRTGPU_GET_CAPS, &getCaps, sizeof getCaps, &c->caps, sizeof c->caps);
    if (status) return status;
    const droidvm_virtgpu_context_init init = {CapsetDrmId, Rings};
    droidvm_virtgpu_context_init_reply context = {};
    if ((status = virtgpu(c, DROIDVM_VIRTGPU_CONTEXT_INIT, &init, sizeof init, &context, sizeof context))) return status;
    const droidvm_virtgpu_create_blob blob = {DROIDVM_VIRTGPU_BLOB_MEM_HOST3D, DROIDVM_VIRTGPU_BLOB_FLAG_MAPPABLE, ShmemBytes, 0, 0, 0};
    droidvm_virtgpu_create_blob_reply made = {};
    if ((status = virtgpu(c, DROIDVM_VIRTGPU_CREATE_BLOB, &blob, sizeof blob, &made, sizeof made))) return status;
    const droidvm_virtgpu_handle handle = {made.handle, 0};
    droidvm_virtgpu_map_reply map = {};
    if ((status = virtgpu(c, DROIDVM_VIRTGPU_MAP, &handle, sizeof handle, &map, sizeof map))) return status;   // in kernel_task
    if (map.size < ShmemBytes) return kIOReturnNoMemory;
    c->shmem = reinterpret_cast<volatile uint8_t *>(map.address);
    if ((status = getParam(c, MsmParamVaStart, &c->vaStart)) || (status = getParam(c, MsmParamVaSize, &c->vaSize))) return status;
    // Asked for the fault count, the host counts the context's GPU resets in the shmem's global_faults; one that does not says so.
    uint64_t faults;
    (void)getParam(c, MsmParamFaults, &faults);
    c->queue = {0, priorities(c) - 1, 0};   // the lowest priority is the host's default
    if ((status = ioctlSimple(c, MsmSubmitqueueNew, &c->queue, sizeof c->queue))) return status;
    c->wantPriority = c->queue.priority;
    c->ring = c->queue.priority + 1;
    return kIOReturnSuccess;
}

// With the connection's lock held: the queue goes to the priority asked for once nothing is in flight on it. Two rings do not order each
// other's work, and the ABI's submissions run in order.
void moveQueue(Connection *c) {
    if (c->wantPriority == c->queue.priority && c->wantFlags == c->queue.flags) return;
    const uint32_t next = c->wantPriority + 1;
    if (c->lastFence > c->fenceBase) {
        const droidvm_virtgpu_wait_fence idle = {c->ring, 0, c->lastFence - c->fenceOffset, 0};
        if (virtgpu(c, DROIDVM_VIRTGPU_WAIT_FENCE, &idle, sizeof idle, nullptr, 0)) return;
    }
    Queue made = {c->wantFlags, c->wantPriority, 0};
    if (ioctlSimple(c, MsmSubmitqueueNew, &made, sizeof made)) {   // the host has no such queue to give: stay
        c->wantPriority = c->queue.priority; c->wantFlags = c->queue.flags;
        return;
    }
    uint32_t old = c->queue.id;
    (void)ioctlSimple(c, MsmSubmitqueueClose, &old, sizeof old);
    c->queue = {c->wantFlags, c->wantPriority, made.id};
    IOLockLock(c->fenceLock);
    c->ring = next;
    c->fenceBase = c->lastFence;
    c->fenceOffset = c->lastFence - c->ringLast[next];
    IOLockUnlock(c->fenceLock);
    count(6);
}

Bo *lookup(Connection *c, uint64_t handle) { return handle && handle < c->boCapacity && c->bos[handle].used ? &c->bos[handle] : nullptr; }
// The lowest free handle (Turnip indexes its BOs by it), 0 where there is none.
uint32_t newHandle(Connection *c) {
    for (uint32_t h = c->boHint ? c->boHint : 1; h < c->boCapacity; ++h) if (!c->bos[h].used) { c->boHint = h + 1; return h; }
    const uint32_t capacity = c->boCapacity ? c->boCapacity * 2 : 256, h = c->boCapacity ? c->boCapacity : 1;
    Bo *grown = capacity <= MaxBos ? IONewZero(Bo, capacity) : nullptr;
    if (!grown) return 0;
    if (c->bos) { memcpy(grown, c->bos, sizeof(Bo) * c->boCapacity); IODelete(c->bos, Bo, c->boCapacity); }
    c->bos = grown; c->boCapacity = capacity; c->boHint = h + 1;
    return h;
}
// The user client's mappings of a BO's pages go (it keeps those IOConnectMapMemory64 made): one the client left, or never took back.
void unmapViews(Connection *c, IOMemoryDescriptor *view) {
    while (IOMemoryMap *map = view ? c->client->removeMappingForDescriptor(view) : nullptr) { map->unmap(); map->release(); }
}
// A BO taken out of the table: its GPU side (the pages stay until the submissions made so far have finished), then what is left of it.
void dropBo(Connection *c, Bo &bo) {
    if (bo.view) bo.view->release();
    droidvm_virtgpu_pages_drop(&bo.pages);
    if (bo.metadata) IOFreeData(bo.metadata, NativeAdrenoAbiMetadataBytes);
    bo = {};
}

IOReturn boNew(Connection *c, task_t task, uint64_t user, uint64_t bytes, NativeAdrenoAbiBoAllocReply &out) {
    if (!bytes || (bytes & 4095) || bytes > uint64_t(1) << NativeAdrenoAbiMaxBoBytesShift) return kIOReturnBadArgument;
    Bo bo = {};
    bo.used = true; bo.bytes = bytes;
    const IOReturn status = droidvm_virtgpu_pages(task, user, bytes, &bo.pages);   // without the lock: large ones take long
    if (!user) gPressure = status == kIOReturnNoMemory;
    if (status) return status;
    if (!user) { bo.view = bo.pages.memory; bo.view->retain(); }
    IOLockLock(c->lock);
    const uint32_t handle = c->closed ? 0 : newHandle(c);
    if (handle) c->bos[handle] = bo;
    IOLockUnlock(c->lock);
    if (!handle) { dropBo(c, bo); return kIOReturnNoResources; }
    out.handle = handle;
    count(user ? 3 : 2);
    return kIOReturnSuccess;
}
// The permissions and cache attributes asked for are the SMMU's on sheng. The host maps a guest blob readable, writable and IO-coherent.
IOReturn boMap(Connection *c, const NativeAdrenoAbiBoMap &in, NativeAdrenoAbiBoMapReply &out) {
    Bo *bo = lookup(c, in.handle);
    if (!bo || (in.iova & 4095) || !(in.permissions & 1) || (in.permissions & ~3u) || in.reserved) return kIOReturnBadArgument;
    if (bo->resource) return kIOReturnBusy;
    if (in.iova < c->vaStart || in.iova - c->vaStart > c->vaSize || bo->bytes > c->vaSize - (in.iova - c->vaStart)) return kIOReturnBadArgument;
    const uint32_t blobId = ++c->nextBlob;
    const GemNew ccmd = {{CcmdGemNew, sizeof ccmd, ++c->seqno, 0}, in.iova, bo->bytes, MsmBoGuestAlloc | MsmBoCachedCoherent, blobId};
    const droidvm_virtgpu_create_blob blob = {DROIDVM_VIRTGPU_BLOB_MEM_HOST3D_GUEST,
                                              DROIDVM_VIRTGPU_BLOB_FLAG_MAPPABLE | DROIDVM_VIRTGPU_BLOB_FLAG_CREATE_GUEST_HANDLE,
                                              bo->bytes, blobId, sizeof ccmd, 0};
    droidvm_virtgpu_create_blob_reply made = {};
    const IOReturn status = droidvm_virtgpu_blob_over(c->client, &blob, &ccmd, &bo->pages, &made);
    if (status) return status;
    bo->handle = made.handle; bo->resource = made.resource_id; bo->iova = in.iova;
    out.iova = in.iova;
    count(4);
    return kIOReturnSuccess;
}
IOReturn submit(Connection *c, const uint8_t *record, uint32_t room, NativeAdrenoAbiSubmitReply &out) {
    struct { uint32_t buffer_count, reserved; uint64_t queue, wait_fence, wait_timeout_ns; } in;   // NativeAdrenoAbiSubmit before its buffers
    static_assert(sizeof in == offsetof(NativeAdrenoAbiSubmit, buffers), "ABI submit layout");
    memcpy(&in, record, sizeof in);
    auto buffer = [&](uint32_t i) {
        NativeAdrenoAbiSubmitBuffer b;
        memcpy(&b, record + sizeof in + i * sizeof b, sizeof b);
        return b;
    };
    const uint32_t imports = in.reserved & SubmitScopedImports ? in.reserved & SubmitScopedMask : 0;
    if (!in.buffer_count || in.buffer_count > room || imports > room - in.buffer_count || (in.reserved && !(in.reserved & SubmitScopedImports)))
        return kIOReturnBadArgument;
    // An earlier fence of this client to wait for is before this submission on its ring already.
    if (in.wait_fence > c->lastFence) return kIOReturnBadArgument;
    moveQueue(c);
    uint8_t *ccmd = c->exec + sizeof(droidvm_virtgpu_execbuffer);
    auto *bos = reinterpret_cast<SubmitBo *>(ccmd + sizeof(SubmitHead));
    uint32_t boCount = 0;
    for (uint32_t i = 0; i < in.buffer_count; ++i) {   // the BOs, each once
        const NativeAdrenoAbiSubmitBuffer b = buffer(i);
        const Bo *bo = lookup(c, b.handle);
        const uint64_t offset = bo ? b.iova - bo->iova : 0;
        if (!bo || !bo->resource || b.iova < bo->iova || !b.bytes || (b.bytes & 3) || offset > bo->bytes || b.bytes > bo->bytes - offset)
            return kIOReturnBadArgument;
        uint32_t index = 0;
        while (index < boCount && bos[index].handle != bo->resource) ++index;
        if (index == boCount) bos[boCount++] = {MsmSubmitBoReadWrite, bo->resource, bo->iova};
    }
    auto *commands = reinterpret_cast<SubmitCommand *>(bos + boCount);
    for (uint32_t i = 0; i < in.buffer_count; ++i) {
        const NativeAdrenoAbiSubmitBuffer b = buffer(i);
        const Bo *bo = lookup(c, b.handle);
        uint32_t index = 0;
        while (bos[index].handle != bo->resource) ++index;
        commands[i] = {MsmSubmitCmdBuf, index, uint32_t(b.iova - bo->iova), uint32_t(b.bytes), 0, 0, 0};
    }
    const uint32_t size = uint32_t(sizeof(SubmitHead) + boCount * sizeof(SubmitBo) + in.buffer_count * sizeof(SubmitCommand));
    const SubmitHead head = {{CcmdGemSubmit, size, ++c->seqno, 0}, 0, c->queue.id, boCount, in.buffer_count, ++c->submitFence};
    const droidvm_virtgpu_execbuffer exec = {DROIDVM_VIRTGPU_EXEC_FENCE, c->ring, size, 0};
    memcpy(ccmd, &head, sizeof head);
    memcpy(c->exec, &exec, sizeof exec);
    droidvm_virtgpu_execbuffer_reply reply = {};
    const IOReturn status = virtgpu(c, DROIDVM_VIRTGPU_EXECBUFFER, c->exec, sizeof exec + size, &reply, sizeof reply);
    if (status) return status;
    c->ringLast[c->ring] = reply.fence;
    out.fence = reply.fence + c->fenceOffset;
    IOLockLock(c->fenceLock);
    c->lastFence = out.fence;
    IOLockUnlock(c->fenceLock);
    count(5);
    return kIOReturnSuccess;
}
// The use of the context without the connection's lock (Connection::waiters): between them it is not closed.
bool enter(Connection *c) {
    IOLockLock(c->fenceLock);
    const bool open = !c->closed;
    if (open) ++c->waiters;
    IOLockUnlock(c->fenceLock);
    return open;
}
void leaveLocked(Connection *c) { if (!--c->waiters && c->closed) IOLockWakeup(c->fenceLock, &c->waiters, false); }
// msm_shmem's async_error (a submission the host refused) and global_faults, where the host's shmem has them.
IOReturn faults(Connection *c, uint64_t &count) {
    if (!enter(c)) return kIOReturnNotReady;
    const uint32_t fields = shmemWord(c, 4);
    count = (fields > 8 ? uint64_t(shmemWord(c, 8)) : 0) + (fields > 12 ? shmemWord(c, 12) : 0);
    IOLockLock(c->fenceLock);
    leaveLocked(c);
    IOLockUnlock(c->fenceLock);
    return kIOReturnSuccess;
}
// Sleeps without a lock, at most 100 ms at a time so that a close need not wait for the whole of it.
IOReturn waitFence(Connection *c, const NativeAdrenoAbiWaitFence &in) {
    uint64_t now, begin, left = in.timeout_ns;
    absolutetime_to_nanoseconds(mach_absolute_time(), &begin);
    IOLockLock(c->fenceLock);
    ++c->waiters;
    IOReturn status;
    for (;;) {
        status = c->closed ? kIOReturnNotReady : in.fence > c->lastFence ? kIOReturnBadArgument : kIOReturnSuccess;
        if (status || in.fence <= c->fenceBase) break;
        const uint64_t slice = left < 100000000 ? left : 100000000;
        const droidvm_virtgpu_wait_fence wait = {c->ring, slice < left, in.fence - c->fenceOffset, slice}; // pad: the wait goes on after it
        IOLockUnlock(c->fenceLock);
        status = virtgpu(c, DROIDVM_VIRTGPU_WAIT_FENCE, &wait, sizeof wait, nullptr, 0);
        absolutetime_to_nanoseconds(mach_absolute_time(), &now);
        IOLockLock(c->fenceLock);
        left = now - begin < in.timeout_ns ? in.timeout_ns - (now - begin) : 0;
        if (status != kIOReturnTimeout || !left) break;
    }
    leaveLocked(c);
    IOLockUnlock(c->fenceLock);
    return status;
}
// The UBWC version the part's memory controller is set to, which the host does not report: UBWC 4 on the A7xx, 5 on the first A8xx (the
// 830), 6 on the second (the 840). A chip id's bytes from the top are generation, core, major and patch.
uint32_t ubwcVersion(uint32_t chipId) {
    return chipId >> 24 < 0x44 ? 4 : (chipId >> 8 & 0xff) < 0x0a ? 5 : 6;
}
void deviceInfo(const Connection *c, NativeAdrenoAbiDeviceInfo &out) {
    out = {};
    out.chip_id = uint32_t(c->caps.chipId);
    out.gmem_bytes = c->caps.gmemSize;
    out.gmem_base = c->caps.gmemBase;
    out.uche_trap_base = c->caps.ucheTrapBase;
    out.va_start = c->vaStart;
    out.va_size = c->vaSize;
    out.highest_bank_bit = c->caps.highestBankBit;
    // KGSL has no property for these two and drm2kgsl answers 0; KGSL programs the part as msm's sm8650 configuration: swizzle levels 2
    // and 3, eight-channel macrotiles (Turnip's tu_knl_darwin_virtgpu.cc has the same).
    out.ubwc_swizzle = c->caps.ubwcSwizzle ? uint32_t(c->caps.ubwcSwizzle) : 6;
    out.macrotile_mode = c->caps.macrotileMode ? uint32_t(c->caps.macrotileMode) : 1;
    out.ubwc_version = ubwcVersion(uint32_t(c->caps.chipId));
    out.flags = NativeAdrenoDeviceClientIova | (c->caps.hasCachedCoherent ? NativeAdrenoDeviceCachedCoherent : 0);
}
// MTLGPUPriority (0 high, 1 normal, 2 low, 3 disabled, 4 normal-high, 5 real-time) as a submitqueue priority (0 highest, the last the
// host's default). The background one is for a process that shows nothing, which this guest does not tell apart.
IOReturn setPriority(Connection *c, const Priority &in) {
    if (in.foreground > 5 || in.foreground == 3 || in.background > 5) return kIOReturnBadArgument;
    const uint32_t last = priorities(c) - 1;
    const bool high = in.foreground == 0 || in.foreground == 5;
    c->wantPriority = high ? 0 : in.foreground == 4 && last ? last - 1 : last;
    c->wantFlags = high ? uint32_t(MsmSubmitqueueDeadline) : 0;
    return kIOReturnSuccess;
}

IOReturn call(Connection *c, uint32_t method, task_t task, const void *in, size_t inSize, void *out, size_t outSize) {
    // The records are copied: a caller's memory is not aligned for them.
    auto fixed = [&](size_t inBytes, size_t outBytes) { return inSize == inBytes && outSize == outBytes && (!inBytes || in) && (!outBytes || out); };
    switch (method) {   // without the connection's lock
    case NativeAdrenoMethodQuery: {
        if (!fixed(0, sizeof(NativeAdrenoAbiParams))) return kIOReturnBadArgument;
        const uint32_t coherent = c->caps.hasCachedCoherent ? uint32_t(NativeAdrenoParamsOwnedCoherent) | uint32_t(ParamsImportRwCoherent) : 0;
        const NativeAdrenoAbiParams params = {NativeAdrenoAbiVersion, 48, 48,
                                              uint32_t(NativeAdrenoParamsHostImport) | coherent | (gPressure ? uint32_t(ParamsMemoryPressure) : 0),
                                              uint64_t(1) << NativeAdrenoAbiMaxBoBytesShift};
        memcpy(out, &params, sizeof params);
        return kIOReturnSuccess;
    }
    case NativeAdrenoMethodGetDeviceInfo: {
        if (!fixed(0, sizeof(NativeAdrenoAbiDeviceInfo))) return kIOReturnBadArgument;
        NativeAdrenoAbiDeviceInfo info;
        deviceInfo(c, info);
        memcpy(out, &info, sizeof info);
        return kIOReturnSuccess;
    }
    case NativeAdrenoMethodGetTimestamp: {
        if (!fixed(0, sizeof(NativeAdrenoAbiTimestamp))) return kIOReturnBadArgument;
        // The host has no GPU timestamp to give; the always-on counter runs at 19.2 MHz, and this is where it would be.
        uint64_t ns;
        absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
        const NativeAdrenoAbiTimestamp stamp = {ns / 1000 * 192 / 10};
        memcpy(out, &stamp, sizeof stamp);
        return kIOReturnSuccess;
    }
    case NativeAdrenoMethodWaitFence: {
        if (!fixed(sizeof(NativeAdrenoAbiWaitFence), 0)) return kIOReturnBadArgument;
        NativeAdrenoAbiWaitFence wait;
        memcpy(&wait, in, sizeof wait);
        return waitFence(c, wait);
    }
    case NativeAdrenoMethodBoAlloc: {
        if (!fixed(sizeof(NativeAdrenoAbiBoAlloc), sizeof(NativeAdrenoAbiBoAllocReply))) return kIOReturnBadArgument;
        NativeAdrenoAbiBoAlloc alloc;
        memcpy(&alloc, in, sizeof alloc);
        if (alloc.align_log2 < 12 || alloc.align_log2 > 24 || alloc.contiguous > 1) return kIOReturnBadArgument;
        if (alloc.contiguous && alloc.bytes > 4096) return kIOReturnUnsupported;
        NativeAdrenoAbiBoAllocReply reply = {};
        const IOReturn status = boNew(c, task, 0, alloc.bytes, reply);
        if (!status) memcpy(out, &reply, sizeof reply);
        return status;
    }
    case NativeAdrenoMethodBoImport: {
        if (!fixed(sizeof(NativeAdrenoAbiBoImport), sizeof(NativeAdrenoAbiBoAllocReply))) return kIOReturnBadArgument;
        NativeAdrenoAbiBoImport import;
        memcpy(&import, in, sizeof import);
        if (!import.address) return kIOReturnBadArgument;
        NativeAdrenoAbiBoAllocReply reply = {};
        const IOReturn status = boNew(c, task, import.address, import.bytes, reply);
        if (!status) memcpy(out, &reply, sizeof reply);
        return status;
    }
    case NativeAdrenoMethodGetStatus: {
        if (!fixed(0, sizeof(NativeAdrenoAbiStatus))) return kIOReturnBadArgument;
        NativeAdrenoAbiStatus reply = {};
        const IOReturn status = faults(c, reply.faults);
        if (!status) memcpy(out, &reply, sizeof reply);
        return status;
    }
    case MethodNote: return kIOReturnSuccess;   // a line for sheng's boot log
    default: break;
    }

    IOReturn status = kIOReturnBadArgument;
    IOMemoryDescriptor *views = nullptr;        // user mappings to take down once the lock is released
    Bo gone = {};
    IOLockLock(c->lock);
    if (c->closed) { IOLockUnlock(c->lock); return kIOReturnNotReady; }
    switch (method) {
    case NativeAdrenoMethodBoMap:
        if (fixed(sizeof(NativeAdrenoAbiBoMap), sizeof(NativeAdrenoAbiBoMapReply))) {
            NativeAdrenoAbiBoMap map;
            NativeAdrenoAbiBoMapReply reply = {};
            memcpy(&map, in, sizeof map);
            status = boMap(c, map, reply);
            if (!status) memcpy(out, &reply, sizeof reply);
        }
        break;
    case NativeAdrenoMethodBoFree:
        if (fixed(sizeof(NativeAdrenoAbiBoFree), 0)) {
            NativeAdrenoAbiBoFree request;
            memcpy(&request, in, sizeof request);
            Bo *bo = lookup(c, request.handle);
            if (!bo) break;
            const droidvm_virtgpu_handle handle = {bo->handle, 0};
            status = bo->resource ? virtgpu(c, DROIDVM_VIRTGPU_GEM_CLOSE, &handle, sizeof handle, nullptr, 0) : kIOReturnSuccess;
            if (status) break;
            gone = *bo; *bo = {};
            views = gone.view;
            if (request.handle < c->boHint) c->boHint = uint32_t(request.handle);
        }
        break;
    case NativeAdrenoMethodSubmit:
        if (outSize == sizeof(NativeAdrenoAbiSubmitReply) && out && in &&
            (inSize == sizeof(NativeAdrenoAbiSubmit) || inSize == offsetof(NativeAdrenoAbiSubmit, buffers) + ScopedBuffers * sizeof(NativeAdrenoAbiSubmitBuffer))) {
            NativeAdrenoAbiSubmitReply reply = {};
            status = submit(c, static_cast<const uint8_t *>(in),
                            uint32_t((inSize - offsetof(NativeAdrenoAbiSubmit, buffers)) / sizeof(NativeAdrenoAbiSubmitBuffer)), reply);
            if (!status) memcpy(out, &reply, sizeof reply);
        }
        break;
    case NativeAdrenoMethodSetMetadata:
    case NativeAdrenoMethodGetMetadata: {
        const bool set = method == NativeAdrenoMethodSetMetadata;
        if (!fixed(sizeof(NativeAdrenoAbiMetadata), set ? 0 : sizeof(NativeAdrenoAbiMetadata))) break;
        NativeAdrenoAbiMetadata record;
        memcpy(&record, in, sizeof record);
        Bo *bo = lookup(c, record.handle);
        if (!bo || record.bytes > NativeAdrenoAbiMetadataBytes) break;
        if (set) {
            if (!bo->metadata) bo->metadata = static_cast<char *>(IOMallocData(NativeAdrenoAbiMetadataBytes));
            if (!bo->metadata) { status = kIOReturnNoMemory; break; }
            memcpy(bo->metadata, record.text, record.bytes);
            bo->metadataBytes = record.bytes;
        } else {
            NativeAdrenoAbiMetadata reply = {};
            reply.handle = record.handle; reply.bytes = bo->metadataBytes;
            if (bo->metadata) memcpy(reply.text, bo->metadata, bo->metadataBytes);
            memcpy(out, &reply, sizeof reply);
        }
        status = kIOReturnSuccess;
        break;
    }
    case NativeAdrenoMethodCreateQueue:   // every queue is the one submitqueue, whose work runs in order
        if (fixed(sizeof(NativeAdrenoAbiQueue), sizeof(NativeAdrenoAbiQueueReply))) {
            const NativeAdrenoAbiQueueReply reply = {1};
            memcpy(out, &reply, sizeof reply);
            status = kIOReturnSuccess;
        }
        break;
    case NativeAdrenoMethodCloseQueue:
        if (fixed(sizeof(NativeAdrenoAbiQueue), 0)) status = kIOReturnSuccess;
        break;
    case NativeAdrenoMethodBoCpuMap:
        if (fixed(sizeof(NativeAdrenoAbiBoCpuMap), sizeof(NativeAdrenoAbiBoCpuMapReply))) {
            NativeAdrenoAbiBoCpuMap map;
            memcpy(&map, in, sizeof map);
            Bo *bo = lookup(c, map.handle);
            if (!bo || !bo->view) break;
            ++bo->leases;
            const NativeAdrenoAbiBoCpuMapReply reply = {TokenBase | uint32_t(map.handle), 0, bo->bytes};
            memcpy(out, &reply, sizeof reply);
            status = kIOReturnSuccess;
        }
        break;
    case NativeAdrenoMethodBoCpuUnmap:
        if (fixed(sizeof(NativeAdrenoAbiBoCpuUnmap), 0)) {
            NativeAdrenoAbiBoCpuUnmap unmap;
            memcpy(&unmap, in, sizeof unmap);
            Bo *bo = lookup(c, unmap.handle);
            if (!bo || !bo->leases || unmap.token != (TokenBase | uint32_t(unmap.handle))) break;
            // The BO's CPU views share one mapping: only the last lease takes down what the client left of it.
            if (!--bo->leases) { views = bo->view; views->retain(); }
            status = kIOReturnSuccess;
        }
        break;
    case MethodSetPriority:
        if (fixed(sizeof(Priority), 0)) {
            Priority priority;
            memcpy(&priority, in, sizeof priority);
            status = setPriority(c, priority);
        }
        break;
    default: status = kIOReturnUnsupported; break;
    }
    IOLockUnlock(c->lock);
    unmapViews(c, views);
    if (gone.used) dropBo(c, gone);
    else if (views) views->release();
    return status;
}
}

// The user client's hooks (NativeAdrenoPublish.cpp). A connection's state lives until droidvm_adreno_free, from the client object's
// free(), so a call that raced the close finds it closed.
extern "C" IOReturn droidvm_adreno_open(IOUserClient *client, void **state) {
    *state = nullptr;
    if (!DroidVMVirtioGpu::ready()) return kIOReturnNotReady;
    Connection *c = IONewZero(Connection, 1);
    if (!c) return kIOReturnNoMemory;
    c->client = client;
    c->lock = IOLockAlloc();
    c->fenceLock = IOLockAlloc();
    c->exec = static_cast<uint8_t *>(IOMallocData(ExecBytes));
    const IOReturn status = c->lock && c->fenceLock && c->exec ? start(c) : kIOReturnNoMemory;
    if (status) {
        droidvm_virtgpu_close(client);   // what start() made
        if (c->lock) IOLockFree(c->lock);
        if (c->fenceLock) IOLockFree(c->fenceLock);
        if (c->exec) IOFreeData(c->exec, ExecBytes);
        IODelete(c, Connection, 1);
        count(7);
        droidvm_adreno_last_refusal[0] = 0; droidvm_adreno_last_refusal[1] = uint32_t(status);
        return status;
    }
    *state = c;
    count(0); count(1);
    return kIOReturnSuccess;
}
extern "C" IOReturn droidvm_adreno_call(void *state, uint32_t method, task_t task, const void *in, size_t inSize, void *out, size_t outSize) {
    auto *c = static_cast<Connection *>(state);
    IOReturn status;
    const uint64_t began = mach_absolute_time();
    if (method >= DROIDVM_VIRTGPU_METHOD) {
        // The board's own ops (the display hold, the IOSurface accesses) go to the context as they do on a 0x4149 connection; the
        // virtgpu methods would reach under this file's handles and its shmem.
        if (!enter(c)) return kIOReturnNotReady;
        status = method >= DROIDVM_VIRTGPU_METHOD + DROIDVM_VIRTGPU_OPS
            ? droidvm_virtgpu_call(c->client, method - DROIDVM_VIRTGPU_METHOD, task, in, inSize, out, outSize) : kIOReturnUnsupported;
        IOLockLock(c->fenceLock);
        leaveLocked(c);
        IOLockUnlock(c->fenceLock);
    } else {
        status = call(c, method, task, in, inSize, out, outSize);
    }
    uint64_t ns;
    absolutetime_to_nanoseconds(mach_absolute_time() - began, &ns);
    volatile uint64_t *spent = droidvm_adreno_methods[method < 24 ? method : 0];
    __atomic_add_fetch(&spent[0], 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&spent[1], ns / 1000, __ATOMIC_RELAXED);
    if (status && status != kIOReturnTimeout) {
        count(7);
        droidvm_adreno_last_refusal[0] = method; droidvm_adreno_last_refusal[1] = uint32_t(status); droidvm_adreno_last_refusal[2] = inSize;
    }
    return status;
}
// A BO's pages for IOConnectMapMemory64, and again for its unmap, which finds the mapping by the descriptor.
extern "C" IOReturn droidvm_adreno_memory(void *state, uint32_t token, IOOptionBits *options, IOMemoryDescriptor **memory) {
    auto *c = static_cast<Connection *>(state);
    IOLockLock(c->lock);
    Bo *bo = !c->closed && (token & TokenBase) ? lookup(c, token & ~uint32_t(TokenBase)) : nullptr;
    IOMemoryDescriptor *view = bo ? bo->view : nullptr;
    if (view) view->retain();
    IOLockUnlock(c->lock);
    if (!view) return kIOReturnNotFound;
    *memory = view;
    *options = kIOMapAnywhere;
    return kIOReturnSuccess;
}
// The connection closed: its fence waits end, its context goes with every blob (after the submissions in flight), and the BOs' records.
extern "C" void droidvm_adreno_close(void *state) {
    auto *c = static_cast<Connection *>(state);
    IOLockLock(c->lock);
    if (c->closed) { IOLockUnlock(c->lock); return; }
    IOLockLock(c->fenceLock);
    c->closed = true;
    while (c->waiters) IOLockSleep(c->fenceLock, &c->waiters, THREAD_UNINT);
    IOLockUnlock(c->fenceLock);
    IOLockUnlock(c->lock);
    droidvm_virtgpu_close(c->client);
    c->shmem = nullptr;
    for (uint32_t h = 1; h < c->boCapacity; ++h) if (c->bos[h].used) {
        unmapViews(c, c->bos[h].view);
        dropBo(c, c->bos[h]);
    }
    if (c->bos) IODelete(c->bos, Bo, c->boCapacity);
    c->bos = nullptr; c->boCapacity = 0;
    __atomic_sub_fetch(&droidvm_adreno_stats[0], 1, __ATOMIC_RELAXED);
}
extern "C" void droidvm_adreno_free(void *state) {
    auto *c = static_cast<Connection *>(state);
    droidvm_adreno_close(c);
    IOLockFree(c->lock);
    IOLockFree(c->fenceLock);
    IOFreeData(c->exec, ExecBytes);
    IODelete(c, Connection, 1);
}
