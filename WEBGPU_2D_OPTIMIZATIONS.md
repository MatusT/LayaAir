# LayaAir 3.4 WebGPU 2D Optimizations

Reference for the curated WebGPU 2D optimization stack split across:
- **`LayaAir`** (`webgpu-2d-optimizations`) — core UBO/2D/Trail2D/Spine engine optimizations
- **`WebGPUDriver`** (`webgpu-2d-optimizations`, submodule at `src/layaAir/laya/RenderDriver/WebGPUDriver`) — WebGPU driver CPU hot paths, dynamic-offset UBOs, `MAP_WRITE` staging ring, and single-pass 2D compute task scheduler

All patches are self-contained inside LayaAir, guarded behind WebGPU availability checks (WebGL2 behavior is unchanged), and isolated to 1 commit per optimization.

---

## `WebGPUDriver` Patch Stack (`MatusT/WebGPUDriver`, branch `webgpu-2d-optimizations`)

### 1. Core WebGPU Driver CPU Hot Paths
`perf(webgpu): core driver CPU hot paths (zero-alloc bind-group cache, O(1) texture epoch, aligned writes, element/context fast paths)`
- **Zero-allocation bind-group cache lookup & O(1) texture resource epoch** (`RenderDevice/WebGPUBindGroupCache.ts`, `RenderDevice/WebGPUInternalTex.ts`): probes cached `GPUBindGroup` entries before allocating descriptor arrays or `Map`s, and validates bind-group resources in O(1) via monotonic buffer/texture epochs (compatible with `WebGPUBindGroup.invalidate()`).
- **4-byte-aligned buffer writes** (`RenderDevice/WebGPUBuffer.ts`): pads odd-length `Uint16Array` index writes into one aligned upload instead of splitting into two `writeBuffer` calls.
- **Element/context hot paths & lazy swapchain view** (`2DRenderPass/WebGPURenderElement2D.ts`, `2DRenderPass/WebGPURenderContext2D.ts`, `RenderDevice/WebGPURenderCommandEncoder.ts`, `RenderDevice/WebGPUInternalTex.ts`, `RenderDevice/WebGPURenderDeviceFactory.ts`, `RenderDevice/WebGPUUniform/WebGPUUniformBufferBase.ts`): steady-state `_prepare()` fast path, avoids per-draw `["Sprite2DPass"]` lookups, caches pipeline/state flags, and avoids eagerly creating an unused `samplerView` on swapchain textures.

### 2. Dynamic-Offset Group 1 UBO Bind Groups
`perf(webgpu): dynamic-offset Group 1 UBO bind groups`
- `RenderDevice/WebGPUBindGroupCache.ts`, `WebGPUBindGroupHelper.ts`, `WebGPUBindGroupBuffer.ts`, `WebGPURenderCommandEncoder.ts`, `WebGPUUniform/WebGPUBufferCluster.ts`, `WebGPUSubUniformBuffer.ts`, `WebGPUUniformBuffer.ts`, `2DRenderPass/WebGPURenderElement2D.ts`: shares a single `GPUBindGroup` per UBO cluster and passes per-draw byte offsets dynamically instead of creating/binding separate bind groups per sub-UBO.

### 3. Persistent `MAP_WRITE` Staging Ring Buffer (Single-Encoder)
`perf(webgpu): persistent MAP_WRITE staging ring buffer (single-encoder, 512KBx64 lazy slabs)`
- `RenderDevice/WebGPUStagingRing.ts`, `WebGPUBuffer.ts`, `WebGPUUniform/WebGPUBufferManager.ts`, `WebGPUUniformBuffer.ts`, `2DRenderPass/WebGPURenderContext2D.ts`, `3DRenderPass/WebGPURenderContext3D.ts`, `RenderDevice/compute/WebGPUComputeContext.ts`, `WebGPURenderEngine.ts`, `WebGPURenderCommandEncoder.ts`: coalesces dynamic VB/IB/UBO/compute uploads into persistently mapped `MAP_WRITE | COPY_SRC` slabs (`512 KB × 64` lazy pool) flushed via `copyBufferToBuffer` inside the frame's single `GPUCommandEncoder`.

### 4. Single-Pass 2D Compute Task Scheduler
`feat(webgpu): single-pass 2D compute task scheduler inside startRender`
- `RenderDevice/WebGPURenderEngine.ts`, `RenderDevice/WebGPURenderCommandEncoder.ts`: adds `register2DComputeTask()` to run all registered 2D GPU compute tasks inside one shared `GPUComputePassEncoder` right after `stagingRing.encodeCopiesInto()` and before `beginRenderPass()` in the exact same `GPUCommandEncoder` (zero extra encoders or submits).

---

## `LayaAir` Patch Stack (`MatusT/LayaAir`, branch `webgpu-2d-optimizations`)

### 1. UBO Gap Coalescing & Zero-Subarray Uniform Writes
`perf(uniform): UBO dirty-range gap coalescing and zero-subarray array writes`
- `UniformBufferCluster.ts`: merges dirty UBO blocks up to `MAX_GAP = 4` instead of spanning clean gaps across 64 KB clusters.
- `UniformBufferWriter.ts`: copies contiguous `size === alignStride` arrays directly without allocating per-row `Float32Array.subarray()` objects.

### 2. 1 KB Dirty-Page 2D VB, 16K VIStore Chunks, and Deferred Source IBs
`perf(2d): 1KB dirty-page 2D VB, 16K VIStore chunks, and deferred source-IB uploads`
- `Web2DGraphic2DBuffer.ts`, `WebGraphicsOp2DRuntimeBuffers.ts`, `WebGraphicsBatch.ts`, `WebRender2DPass.ts`: tracks dirty 1 KB pages on `Web2DGraphicsVertexBuffer` and defers source index buffer uploads when elements are consumed by batching (flushing lazily only if rendered unbatched or as a mask).

### 3. `Trail2D` Indexed Arena Batching & WebGPU Per-Trail Upload Skip
`perf(trail2d): Trail2D indexed arena batching and skip redundant WebGPU per-trail VB uploads`
- `Trail2DBatch.ts`, `ModuleDef.ts`, `WebRender2DPass.ts`: merges contiguous compatible `Trail2DRender` elements into one triangle-list indexed draw inside a shared frame arena (handling multiple runs/frame and per-trail `u_CurTime` tapering via `a_BirthTime` offset).
- `TrailGeometry.ts`, `Trail2DRender.ts`: skips redundant individual trail GPU VB uploads on WebGPU when batched into the arena (with lazy fallback if unbatched).

### 4. WebGPU Compute-Shader Spine Skinning (Unlimited Bones, Auto-Routed)
`perf(spine): WebGPU compute-shader Spine skinning with unlimited bones per vertex (auto-routed on WebGPU)`
- `WebGPUSpineComputeSkin.ts`, `SpineRendererTypes2D.ts`, `SpineNormalBatch.ts`, `WebRender2DPass.ts`: caches static rest-pose vertices once per template, stages live bone matrices + 64-byte instance descriptors into `WebGPUStagingRing`, and skins directly into one shared `VERTEX | STORAGE` VB (`SpineNormalVertexDeclaration`, 12 floats/vert) inside the shared 2D compute pass.
- `AttachmentParse.ts`: preserves overflow bone weights (`> 4` bones/vert) in `extraBoneWeights` for the compute shader's `extraWeights` storage pool, lifting WebGL2's 4-bone vertex-attribute ceiling.
- `BaseOptimizeRender.ts`: automatically routes eligible 2D Spine skeletons (`boneGPU`/`rigidBody`, non-clip/non-vertex-anim/non-sequence/non-baked) to `StandardSpine2DRenderer` -> `WebGPUSpineComputeSkin` on WebGPU with zero game-side changes (WebGL2 untouched).

### 5. WebGPU Compute-Expanded 2D `SingleQuad` Batching
`perf(2d): WebGPU compute-expanded 2D SingleQuad batching (SoA transforms, static IB)`
- `WebGPUQuadComputeBatch.ts`, `WebSingleQuadPrimitiveData.ts`, `WebGraphicsBatch.ts`, `WebRenderDataHandle.ts`, `WebRender2DPass.ts`: stores static quad geometry/UV/color once in persistent 96-byte slots, stages 32-byte dynamic records per frame directly from `Transform2DStore.instance.chunks` SoA arrays, and expands vertices on GPU into a shared `VERTEX | STORAGE` VB paired with one static pre-built `Uint16` quad IB (`[0, 2, 1, 0, 3, 2]`).

### 6. WebGPU Compute-Expanded `GraphicsCommandStream` Fast Path
`perf(2d): WebGPU compute-expanded GraphicsCommandStream fast path (DrawTextureCmd/DrawImageCmd)`
- `GraphicsCommandStreamMode.ts`, `WebGPUQuadComputeBatch.ts`, `WebGraphicsBatch.ts`, `WebRender2DPass.ts`: routes pure `DrawTextureCmd`/`DrawImageCmd` streams (`cmds.length >= 2`, valid textures, no percent/per-cmd blendMode/GPU UV-clip) straight into `STREAM_QUAD_WGSL` sharing the same output VB/static-IB inside the 2D compute pass, bypassing `compileCommand`, `GraphicsOp2D`, `_syncGraphicsOps`, `Web2DGraphicsVertexBuffer`, and `BatchBuffer.add`.
