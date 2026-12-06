import { LayaGL } from "../../../../layagl/LayaGL";
import { IPrimitiveRenderElement2D } from "../../../DriverDesign/2DRenderPass/IRenderElement2D";
import { IBufferState } from "../../../DriverDesign/RenderDevice/IBufferState";
import { EDeviceBufferUsage } from "../../../DriverDesign/RenderDevice/IDeviceBuffer";
import { IIndexBuffer } from "../../../DriverDesign/RenderDevice/IIndexBuffer";
import { IRenderGeometryElement } from "../../../DriverDesign/RenderDevice/IRenderGeometryElement";
import { IVertexBuffer } from "../../../DriverDesign/RenderDevice/IVertexBuffer";
import { ShaderData } from "../../../DriverDesign/RenderDevice/ShaderData";
import { BufferUsage } from "../../../../RenderEngine/RenderEnum/BufferTargetType";
import { DrawType } from "../../../../RenderEngine/RenderEnum/DrawType";
import { MeshTopology } from "../../../../RenderEngine/RenderEnum/RenderPologyMode";
import type { SubShader } from "../../../../RenderEngine/RenderShader/SubShader";
import { BlendMode, BlendModeHandler } from "../../../../webgl/canvas/BlendMode";
import { Shader2D } from "../../../../webgl/shader/d2/Shader2D";
import { ShaderDefines2D } from "../../../../webgl/shader/d2/ShaderDefines2D";
import { Transform2DStore } from "../../../../display/transform2d/Transform2DStore";
import { Chunk } from "../../../../display/transform2d/Transform2DLayout";
import { GraphicsDefines } from "../../../../webgl/shader/d2/GraphicsDefines";
import { GRAPHICS_INFO_DEFAULT_QUAD_INDICES } from "../../../../display/Scene2DSpecial/GraphicsRenderPipeline/GraphicsPipelineTypes";
import type { WebRenderStruct2D } from "./WebRenderStruct2D";

// Static per-quad descriptor (uploaded ONLY when sync/refreshInputGeometry changes!): 24 floats (96 bytes)
// p01(4): lx0, ly0, lx1, ly1
// p23(4): lx2, ly2, lx3, ly3
// uv01(4): u0, v0, u1, v1
// uv23(4): u2, v2, u3, v3
// col(4): r, g, b, a
// flags(4): localAlpha, useTex, texLayer, 0
const STATIC_FLOATS = 24;
const STATIC_BYTES = STATIC_FLOATS * 4;

// Dynamic per-frame instance (4x smaller!): 8 floats (32 bytes)
// m0(4): a, b, c, d
// m1(4): tx, ty, globalAlpha, bitcast<f32>(staticSlotId)
const DYN_FLOATS = 8;
const DYN_BYTES = DYN_FLOATS * 4;

// 16 floats (64 bytes) per output Graphics vertex, 4 vertices per quad = 256 bytes/quad
const DST_QUAD_BYTES = 4 * 16 * 4;
// Max quads fitting in Uint16 index buffer (16383 * 4 = 65532 < 65535)
const MAX_STATIC_QUADS_U16 = 16383;

const QUAD_EXPAND_WGSL = /* wgsl */ `
struct StaticQuad {
    p01: vec4<f32>,
    p23: vec4<f32>,
    uv01: vec4<f32>,
    uv23: vec4<f32>,
    col: vec4<f32>,
    flags: vec4<f32>, // (localAlpha, useTex, texLayer, 0)
};

struct DynQuad {
    m0: vec4<f32>,    // (a, b, c, d)
    tx: f32,
    ty: f32,
    globalAlpha: f32,
    slotId: u32,
};

@group(0) @binding(0) var<storage, read> staticQuads: array<StaticQuad>;
@group(0) @binding(1) var<storage, read> dynQuads: array<DynQuad>;
@group(0) @binding(2) var<storage, read_write> dstVerts: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: vec4<u32>; // x = quadCount

fn writeVert(vIdx: u32, lx: f32, ly: f32, u: f32, v: f32, d: DynQuad, s: StaticQuad, finalAlpha: f32) {
    let wx = lx * d.m0.x + ly * d.m0.z + d.tx;
    let wy = lx * d.m0.y + ly * d.m0.w + d.ty;
    let o = vIdx * 4u;
    dstVerts[o]      = vec4<f32>(wx, wy, u, v);
    dstVerts[o + 1u] = s.col;
    dstVerts[o + 2u] = vec4<f32>(s.flags.y, 0.0, finalAlpha, s.flags.z);
    dstVerts[o + 3u] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qi = gid.x;
    if (qi >= params.x) { return; }
    let d = dynQuads[qi];
    let s = staticQuads[d.slotId];
    let finalAlpha = s.flags.x * d.globalAlpha;
    let base = qi * 4u;
    writeVert(base,      s.p01.x, s.p01.y, s.uv01.x, s.uv01.y, d, s, finalAlpha);
    writeVert(base + 1u, s.p01.z, s.p01.w, s.uv01.z, s.uv01.w, d, s, finalAlpha);
    writeVert(base + 2u, s.p23.x, s.p23.y, s.uv23.x, s.uv23.y, d, s, finalAlpha);
    writeVert(base + 3u, s.p23.z, s.p23.w, s.uv23.z, s.uv23.w, d, s, finalAlpha);
}
`;

export interface GPUQuadRecord {
    owner: WebRenderStruct2D;
    slotId: number;
    lx0: number; ly0: number;
    lx1: number; ly1: number;
    lx2: number; ly2: number;
    lx3: number; ly3: number;
    u0: number; v0: number;
    u1: number; v1: number;
    u2: number; v2: number;
    u3: number; v3: number;
    r: number; g: number; b: number; a: number;
    localAlpha: number;
    useTex: number;
    texLayer: number;
}

export interface GPUQuadUnit {
    element: IPrimitiveRenderElement2D;
    primitiveShaderData: ShaderData;
    quad: GPUQuadRecord;
}

/**
 * WebGPU-only split Static(96B, uploaded on sync only) + Dynamic(32B/frame)
 * compute-expanded 2D SingleQuad batcher.
 */
export class WebGPUQuadComputeBatch {
    static enabled: boolean = true;

    private static _initialized: boolean = false;
    private static _available: boolean | null = null;
    private static _engine: any = null;
    private static _device: GPUDevice = null;
    private static _pipeline: GPUComputePipeline = null;
    private static _bindGroupLayout: GPUBindGroupLayout = null;
    private static _bindGroup: GPUBindGroup = null;
    private static _bgStaticBuf: GPUBuffer = null;
    private static _bgDynBuf: GPUBuffer = null;
    private static _bgDstBuf: GPUBuffer = null;

    private static _paramsCPU: Uint32Array = new Uint32Array(4);
    private static _paramsGPU: GPUBuffer = null;

    // Persistent static quad slot table (dirty range uploaded only when sync() writes a quad!)
    private static _staticCPU: Float32Array = null;
    private static _staticGPU: GPUBuffer = null;
    private static _staticCap: number = 0;
    private static _staticNextSlot: number = 0;
    private static _staticFreeSlots: number[] = [];
    private static _staticDirtyMin: number = 0x7fffffff;
    private static _staticDirtyMax: number = -1;

    // Compact per-frame dynamic transforms (32 bytes/quad!)
    private static _dynBuf: ArrayBuffer = null;
    private static _dynF32: Float32Array = null;
    private static _dynU32: Uint32Array = null;
    private static _dynGPU: GPUBuffer = null;
    private static _dynCap: number = 0;

    // Shared GPU output VB (VERTEX | STORAGE) + STATIC pre-built quad IB
    private static _dstVB: IVertexBuffer = null;
    private static _staticIB: IIndexBuffer = null;
    private static _dstBufferState: IBufferState = null;
    private static _sharedDummyGeo: IRenderGeometryElement = null;
    private static _dstQuadCap: number = 0;
    private static _maxQuads: number = MAX_STATIC_QUADS_U16;

    // Active quads for current pass (retained across repaint=false frames until next beginBatchFrame)
    private static _activeQuads: GPUQuadRecord[] = [];
    private static _activeQuadCount: number = 0;

    // Lightweight unit pool
    private static _unitPool: GPUQuadUnit[] = [];

    // Diagnostics
    static statsFrames: number = 0;
    static statsQuads: number = 0;
    static statsBatches: number = 0;
    private static _frameBatches: number = 0;

    static isAvailable(): boolean {
        if (!this.enabled) return false;
        if (this._available !== null) return this._available;
        const eng: any = LayaGL.renderEngine;
        if (!eng || typeof eng.getDevice !== "function" || typeof eng.register2DComputeTask !== "function") {
            this._available = false;
            return false;
        }
        const dev = eng.getDevice();
        if (!dev || !GraphicsDefines.vertexDeclarition) return false;
        this._engine = eng;
        this._device = dev;
        this._available = true;
        this._init();
        return true;
    }

    private static _init(): void {
        if (this._initialized) return;
        this._initialized = true;

        const dev = this._device;
        const module = dev.createShaderModule({ label: "QuadComputeExpandWGSL", code: QUAD_EXPAND_WGSL });
        this._bindGroupLayout = dev.createBindGroupLayout({
            label: "QuadComputeExpandBGL",
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            ],
        });
        this._pipeline = dev.createComputePipeline({
            label: "QuadComputeExpandPipe",
            layout: dev.createPipelineLayout({ bindGroupLayouts: [this._bindGroupLayout] }),
            compute: { module, entryPoint: "main" },
        });
        this._paramsGPU = dev.createBuffer({
            label: "QuadComputeParams",
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this._maxQuads = GraphicsDefines.GRAPHICS_INDEX_BYTE_SIZE === 4 ? 65536 : MAX_STATIC_QUADS_U16;

        const vb = (LayaGL.renderDeviceFactory as any).createDeviceVertexBuffer(
            EDeviceBufferUsage.VERTEX | EDeviceBufferUsage.STORAGE | EDeviceBufferUsage.COPY_DST
        ) as IVertexBuffer;
        vb.vertexDeclaration = GraphicsDefines.vertexDeclarition;
        this._dstVB = vb;

        const ib = LayaGL.renderDeviceFactory.createIndexBuffer(BufferUsage.Static);
        ib.indexType = GraphicsDefines.GRAPHICS_INDEX_FORMAT;
        const staticCount = Math.min(this._maxQuads, 16383);
        const idxCount = staticCount * 6;
        const idxByteLen = idxCount * GraphicsDefines.GRAPHICS_INDEX_BYTE_SIZE;
        ib._setIndexDataLength(idxByteLen);
        const idxArr = new GraphicsDefines.GRAPHICS_INDEX_ARRAY_TYPE(idxCount);
        const p0 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[0];
        const p1 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[1];
        const p2 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[2];
        const p3 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[3];
        const p4 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[4];
        const p5 = GRAPHICS_INFO_DEFAULT_QUAD_INDICES[5];
        for (let q = 0, o = 0, v = 0; q < staticCount; q++, o += 6, v += 4) {
            idxArr[o] = v + p0;
            idxArr[o + 1] = v + p1;
            idxArr[o + 2] = v + p2;
            idxArr[o + 3] = v + p3;
            idxArr[o + 4] = v + p4;
            idxArr[o + 5] = v + p5;
        }
        ib._setIndexData(idxArr, 0);
        this._staticIB = ib;
        this._maxQuads = staticCount;

        const bs = LayaGL.renderDeviceFactory.createBufferState();
        bs.applyState([vb], ib);
        this._dstBufferState = bs;

        const dummyGeo = LayaGL.renderDeviceFactory.createRenderGeometryElement(MeshTopology.Triangles, DrawType.DrawElement);
        dummyGeo.indexFormat = GraphicsDefines.GRAPHICS_INDEX_FORMAT;
        dummyGeo.bufferState = bs;
        this._sharedDummyGeo = dummyGeo;

        this._ensureStaticCapacity(2048);
        this._ensureDynCapacity(2048);

        this._engine.register2DComputeTask({
            hasWork: () => WebGPUQuadComputeBatch._activeQuadCount > 0,
            flushStaging: () => WebGPUQuadComputeBatch._flushStaging(),
            encodeCompute: (pass: GPUComputePassEncoder) => WebGPUQuadComputeBatch._encodeCompute(pass),
        });
    }

    static getBufferState(): IBufferState {
        return this._dstBufferState;
    }

    private static _ensureStaticCapacity(needed: number): void {
        if (needed <= this._staticCap && this._staticGPU) return;
        const newCap = Math.max(needed, Math.max(2048, this._staticCap * 2));
        const newCPU = new Float32Array(newCap * STATIC_FLOATS);
        if (this._staticCPU && this._staticNextSlot > 0) {
            newCPU.set(this._staticCPU.subarray(0, this._staticNextSlot * STATIC_FLOATS), 0);
        }
        if (this._staticGPU) {
            this._engine.stagingRing?.onBufferDestroyed(this._staticGPU);
            this._staticGPU.destroy();
        }
        this._staticGPU = this._device.createBuffer({
            label: "QuadComputeStatic",
            size: newCap * STATIC_BYTES,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._staticCPU = newCPU;
        this._staticCap = newCap;
        if (this._staticNextSlot > 0) {
            this._staticDirtyMin = 0;
            this._staticDirtyMax = this._staticNextSlot - 1;
        }
    }

    private static _ensureDynCapacity(neededQuads: number): void {
        const capNeeded = Math.min(this._maxQuads, neededQuads);
        if (capNeeded <= this._dynCap && capNeeded <= this._dstQuadCap && this._dynGPU) return;
        const newCap = Math.min(this._maxQuads, Math.max(capNeeded, Math.max(2048, this._dynCap * 2)));
        if (newCap > this._dynCap || !this._dynGPU) {
            if (this._dynGPU) {
                this._engine.stagingRing?.onBufferDestroyed(this._dynGPU);
                this._dynGPU.destroy();
            }
            this._dynGPU = this._device.createBuffer({
                label: "QuadComputeDyn",
                size: newCap * DYN_BYTES,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this._dynBuf = new ArrayBuffer(newCap * DYN_BYTES);
            this._dynF32 = new Float32Array(this._dynBuf);
            this._dynU32 = new Uint32Array(this._dynBuf);
            this._dynCap = newCap;
        }
        if (newCap > this._dstQuadCap) {
            this._dstVB.setDataLength(newCap * DST_QUAD_BYTES);
            this._dstQuadCap = newCap;
        }
    }

    private static _allocStaticSlot(): number {
        if (this._staticFreeSlots.length > 0) {
            return this._staticFreeSlots.pop()!;
        }
        const slot = this._staticNextSlot++;
        this._ensureStaticCapacity(this._staticNextSlot);
        return slot;
    }

    /** Write updated static geometry/UV/color for a quad into its persistent slot (only called on sync!). */
    static updateStaticQuad(q: GPUQuadRecord): void {
        const slot = q.slotId;
        const o = slot * STATIC_FLOATS;
        const s = this._staticCPU;
        s[o] = q.lx0; s[o + 1] = q.ly0; s[o + 2] = q.lx1; s[o + 3] = q.ly1;
        s[o + 4] = q.lx2; s[o + 5] = q.ly2; s[o + 6] = q.lx3; s[o + 7] = q.ly3;
        s[o + 8] = q.u0; s[o + 9] = q.v0; s[o + 10] = q.u1; s[o + 11] = q.v1;
        s[o + 12] = q.u2; s[o + 13] = q.v2; s[o + 14] = q.u3; s[o + 15] = q.v3;
        s[o + 16] = q.r; s[o + 17] = q.g; s[o + 18] = q.b; s[o + 19] = q.a;
        s[o + 20] = q.localAlpha; s[o + 21] = q.useTex; s[o + 22] = q.texLayer; s[o + 23] = 0;
        if (slot < this._staticDirtyMin) this._staticDirtyMin = slot;
        if (slot > this._staticDirtyMax) this._staticDirtyMax = slot;
    }

    static takeUnit(owner: WebRenderStruct2D, subShader: SubShader): GPUQuadUnit {
        let unit = this._unitPool.pop();
        if (unit) {
            const el = unit.element;
            el.owner = owner;
            el.value2DShaderData = owner.spriteShaderData;
            el.subShader = subShader;
            el.materialShaderData = null;
            el.renderStateIsBySprite = false;
            el.typeKey = 0;
            el.textureKey = 0;
            unit.quad.owner = owner;
            return unit;
        }
        const primitiveShaderData = LayaGL.renderDeviceFactory.createShaderData();
        BlendModeHandler.initBlendMode(primitiveShaderData);
        const element = LayaGL.render2DRenderPassFactory.createPrimitiveRenderElement2D();
        element.nodeCommonMap = ["Sprite2D"];
        element.owner = owner;
        element.value2DShaderData = owner.spriteShaderData;
        element.primitiveShaderData = primitiveShaderData;
        element.subShader = subShader;
        element.materialShaderData = null;
        element.renderStateIsBySprite = false;
        element.typeKey = 0;
        element.textureKey = 0;
        element.geometry = this._sharedDummyGeo;
        const slotId = this._allocStaticSlot();
        const quad: GPUQuadRecord = {
            owner, slotId,
            lx0: 0, ly0: 0, lx1: 0, ly1: 0, lx2: 0, ly2: 0, lx3: 0, ly3: 0,
            u0: 0, v0: 0, u1: 1, v1: 0, u2: 1, v2: 1, u3: 0, v3: 1,
            r: 1, g: 1, b: 1, a: 1, localAlpha: 1, useTex: 1, texLayer: 0,
        };
        (element as any)._gpuQuad = quad;
        return { element, primitiveShaderData, quad };
    }

    static recoverUnit(unit: GPUQuadUnit): void {
        unit.quad.owner = null;
        const el = unit.element;
        el.owner = null;
        el.value2DShaderData = null;
        el.subShader = null;
        el.materialShaderData = null;
        el.stencilClipState = null;
        if (this._unitPool.length < 2048) {
            this._unitPool.push(unit);
        } else {
            this._staticFreeSlots.push(unit.quad.slotId);
            el.primitiveShaderData = null;
            unit.primitiveShaderData.destroy();
            el.geometry = null;
            el.destroy();
        }
    }

    static beginBatchFrame(): void {
        this._activeQuadCount = 0;
        this._frameBatches = 0;
    }

    static emitBatch(
        batchedGeometry: IRenderGeometryElement,
        elementArray: IPrimitiveRenderElement2D[],
        start: number,
        end: number,
        indice?: Int16Array
    ): void {
        const count = end - start + 1;
        const firstQuad = this._activeQuadCount;
        if (batchedGeometry.bufferState !== this._dstBufferState) {
            batchedGeometry.bufferState = this._dstBufferState;
        }
        if (firstQuad + count > this._maxQuads) return;

        const active = this._activeQuads;
        let dst = firstQuad;
        if (indice !== undefined) {
            for (let i = start; i <= end; i++) {
                const q: GPUQuadRecord = (elementArray[indice[i]] as any)._gpuQuad;
                if (q) active[dst++] = q;
            }
        } else {
            for (let i = start; i <= end; i++) {
                const q: GPUQuadRecord = (elementArray[i] as any)._gpuQuad;
                if (q) active[dst++] = q;
            }
        }
        const written = dst - firstQuad;
        this._activeQuadCount = dst;
        if (written <= 0) return;

        if (batchedGeometry.bufferState !== this._dstBufferState) {
            batchedGeometry.bufferState = this._dstBufferState;
        }
        batchedGeometry.setDrawElemenParams(written * 6, firstQuad * 6 * GraphicsDefines.GRAPHICS_INDEX_BYTE_SIZE);
        this._frameBatches++;
    }

    private static _flushStaging(): void {
        const count = this._activeQuadCount;
        if (count === 0) return;

        const ring = this._engine.stagingRing;

        // 1. Upload only dirty range of static quad geometry (0 bytes on steady-state frames!)
        if (this._staticDirtyMin <= this._staticDirtyMax) {
            const byteOff = this._staticDirtyMin * STATIC_BYTES;
            const byteLen = (this._staticDirtyMax - this._staticDirtyMin + 1) * STATIC_BYTES;
            if (ring) {
                ring.writeBuffer(this._staticGPU, byteOff, this._staticCPU, byteOff, byteLen, 0);
            } else {
                this._device.queue.writeBuffer(this._staticGPU, byteOff, this._staticCPU.buffer, byteOff, byteLen);
            }
            this._staticDirtyMin = 0x7fffffff;
            this._staticDirtyMax = -1;
        }

        // 2. Pack ONLY 8 floats (32 bytes) per visible quad: read directly from Transform2DStore SoA!
        this._ensureDynCapacity(count);
        const f32 = this._dynF32;
        const u32 = this._dynU32;
        const active = this._activeQuads;
        const store = Transform2DStore.instance;
        const chunks: any[] = (store as any).chunks;
        const soaClean = !store.dirtyM && !store.dirtyA;

        for (let i = 0; i < count; i++) {
            const q = active[i];
            const owner: any = q.owner;
            const o = i * DYN_FLOATS;
            if (soaClean && owner && owner.transSlot >= 0 && owner._alphaBaseSlot < 0 && owner._blendMode !== BlendMode.mask) {
                const slot = owner.transSlot;
                const w: Float32Array = chunks[slot >> Chunk.Shift].world;
                const wo = (slot & Chunk.Mask) << 3;
                f32[o] = w[wo];
                f32[o + 1] = w[wo + 1];
                f32[o + 2] = w[wo + 2];
                f32[o + 3] = w[wo + 3];
                f32[o + 4] = w[wo + 4];
                f32[o + 5] = w[wo + 5];
                f32[o + 6] = w[wo + 6];
                u32[o + 7] = q.slotId;
            } else {
                const m = owner ? owner.renderMatrix : null;
                if (m) {
                    f32[o] = m.a;
                    f32[o + 1] = m.b;
                    f32[o + 2] = m.c;
                    f32[o + 3] = m.d;
                    f32[o + 4] = m.tx;
                    f32[o + 5] = m.ty;
                } else {
                    f32[o] = 1;
                    f32[o + 1] = 0;
                    f32[o + 2] = 0;
                    f32[o + 3] = 1;
                    f32[o + 4] = 0;
                    f32[o + 5] = 0;
                }
                f32[o + 6] = owner ? owner.globalAlpha : 1;
                u32[o + 7] = q.slotId;
            }
        }

        this._paramsCPU[0] = count;
        const dynBytes = count * DYN_BYTES;
        if (ring) {
            ring.writeBuffer(this._dynGPU, 0, this._dynBuf, 0, dynBytes, 0);
            ring.writeBuffer(this._paramsGPU, 0, this._paramsCPU, 0, 16, 0);
        } else {
            this._device.queue.writeBuffer(this._dynGPU, 0, this._dynBuf, 0, dynBytes);
            this._device.queue.writeBuffer(this._paramsGPU, 0, this._paramsCPU.buffer, 0, 16);
        }

        this.statsFrames++;
        this.statsQuads += count;
        this.statsBatches += this._frameBatches;
    }

    private static _encodeCompute(pass: GPUComputePassEncoder): void {
        const count = this._activeQuadCount;
        if (count === 0) return;

        const dstGpuBuf: GPUBuffer = (this._dstVB as any).source._source;
        if (!this._bindGroup || this._bgStaticBuf !== this._staticGPU
            || this._bgDynBuf !== this._dynGPU || this._bgDstBuf !== dstGpuBuf) {
            this._bindGroup = this._device.createBindGroup({
                label: "QuadComputeExpandBG",
                layout: this._bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this._staticGPU } },
                    { binding: 1, resource: { buffer: this._dynGPU } },
                    { binding: 2, resource: { buffer: dstGpuBuf } },
                    { binding: 3, resource: { buffer: this._paramsGPU } },
                ],
            });
            this._bgStaticBuf = this._staticGPU;
            this._bgDynBuf = this._dynGPU;
            this._bgDstBuf = dstGpuBuf;
        }

        pass.setPipeline(this._pipeline);
        pass.setBindGroup(0, this._bindGroup);
        pass.dispatchWorkgroups((count + 63) >> 6, 1, 1);
    }
}

(globalThis as any).WebGPUQuadComputeBatch = WebGPUQuadComputeBatch;
