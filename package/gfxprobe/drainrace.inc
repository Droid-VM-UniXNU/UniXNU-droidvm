// drainrace: does an encoder that waits for the plugin's lowering thread ever wait for good? metal2vulkan hands an encoder's calls to
// that thread 32 at a time, and the encoder's thread waits while 16 such batches are handed and not taken. Whoever reads the device's
// counters meanwhile (MTLDevice.currentAllocatedSize; the plugin's own periodic report) lowers every open encoder's calls on their own
// thread. One thread encodes passes of DRAWS small draws; READERS threads read currentAllocatedSize at random moments. An encoder
// that makes no draw for 5 s hangs: its place is printed and the run ends with 1. Two threads of one app do the same in GFXBench.
static _Atomic unsigned long drainDraws, drainPasses, drainReads;
static _Atomic bool drainStop, drainEnded;
struct drainArgs { id<MTLDevice> device; unsigned draws, index; };

static void *drainEncoder(void *arg) {
    struct drainArgs *a = arg;
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> library = [a->device newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "vertex float4 dr_vertex(uint i [[vertex_id]], constant float4 &o [[buffer(0)]]) {"
             " return float4(o.xy + float2(i & 1, i >> 1) * 0.02, 0, 1); }\n"
             "fragment float4 dr_fragment(constant float4 &c [[buffer(0)]]) { return c; }\n" options:nil error:&error];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [library newFunctionWithName:@"dr_vertex"];
        pd.fragmentFunction = [library newFunctionWithName:@"dr_fragment"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> state = library ? [a->device newRenderPipelineStateWithDescriptor:pd error:&error] : nil;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [a->device newTextureWithDescriptor:td];
        id<MTLCommandQueue> queue = [a->device newCommandQueue];
        if (!state || !target || !queue) {
            printf("drainrace: no pipeline, target or queue: %s\n", error.description.UTF8String);
            drainEnded = true;
            return (void *)1;
        }
        while (!drainStop) @autoreleasepool {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = target;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:rp];
            [encoder setRenderPipelineState:state];
            for (unsigned i = 0; i < a->draws; ++i) {
                const float at[4] = {(i % 97) / 49.f - 1, (i % 89) / 45.f - 1, 0, 1}, color[4] = {(i & 7) / 7.f, (i & 31) / 31.f, 1, 1};
                [encoder setVertexBytes:at length:sizeof at atIndex:0];
                [encoder setFragmentBytes:color length:sizeof color atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                atomic_fetch_add_explicit(&drainDraws, 1, memory_order_relaxed);
            }
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            atomic_fetch_add(&drainPasses, 1);
        }
    }
    drainEnded = true;
    return NULL;
}

static void *drainReader(void *arg) {
    struct drainArgs *a = arg;
    unsigned random = a->index * 7919 + 1;
    while (!drainStop) @autoreleasepool {
        (void)a->device.currentAllocatedSize;
        atomic_fetch_add_explicit(&drainReads, 1, memory_order_relaxed);
        random = random * 1103515245 + 12345;
        usleep((random >> 16) % 400);
    }
    return NULL;
}

static int drainRace(unsigned seconds, unsigned draws, unsigned readers) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { printf("drainrace: no Metal device\n"); return 1; }
    if (readers > 16) readers = 16;
    struct drainArgs args[17];
    pthread_t threads[17];
    for (unsigned i = 0; i <= readers; ++i) {
        args[i] = (struct drainArgs){device, draws, i};
        pthread_create(&threads[i], NULL, i ? drainReader : drainEncoder, &args[i]);
    }
    unsigned long last = 0;
    unsigned still = 0;
    // Past the end while the encoder stands still: it may hang since a moment ago.
    for (unsigned t = 0; (t < seconds * 10 || still) && !drainEnded; ++t) {
        usleep(100000);
        const unsigned long now = drainDraws + drainPasses;
        still = now && now == last ? still + 1 : 0;   // no draw yet: the pipeline is being made
        last = now;
        if (still >= 50) {
            printf("drainrace: HUNG after %.1f s in pass %lu at draw %lu; %lu reads of currentAllocatedSize\n", t / 10.0, drainPasses + 1,
                   drainDraws - drainPasses * draws, drainReads);
            fflush(stdout);
            _exit(1);
        }
    }
    drainStop = true;
    void *failed = NULL;
    for (unsigned i = 0; i <= readers; ++i) { void *r = NULL; pthread_join(threads[i], &r); if (!i) failed = r; }
    if (failed) return 1;
    printf("drainrace: %u s, %lu passes of %u draws, %lu reads of currentAllocatedSize: no hang\n", seconds, drainPasses, draws, drainReads);
    return 0;
}
