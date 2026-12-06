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
import { Texture } from "../../../../resource/Texture";
import type { BaseTexture } from "../../../../resource/BaseTexture";
import { GraphicsOpRenderStateHelper } from "../../../../display/Scene2DSpecial/GraphicsRenderPipeline/GraphicsPipelineHelpers";
import { TextureArrayRegistry2D } from "../../../../webgl/utils/TextureArrayRegistry2D";
import { Transform2DStore } from "../../../../display/transform2d/Transform2DStore";
import { Chunk } from "../../../../display/transform2d/Transform2DLayout";
import { GraphicsDefines } from "../../../../webgl/shader/d2/GraphicsDefines";
import { Config } from "../../../../../Config";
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
// m1(4): tx, ty, globalAlpha, packed((dstQuadIdx << 16) | staticSlotId)
const DYN_FLOATS = 8;
const DYN_BYTES = DYN_FLOATS * 4;

// CommandStream DrawTextureCmd quad: 20 floats (80 bytes)
// rect(4): x, y, w, h
// uv01(4): u0, v0, u1, v1
// uv23(4): u2, v2, u3, v3
// m0(4): cmd.matrix (a, b, c, d)
// m1(4): cmd.matrix.tx, cmd.matrix.ty, cmd.alpha, bitcast<f32>(abgrColor)
const STREAM_QUAD_FLOATS = 20;
const STREAM_QUAD_BYTES = STREAM_QUAD_FLOATS * 4;
// Per-stream-run descriptor: 12 floats/u32s (48 bytes, 16-byte aligned)
const STREAM_DESC_FLOATS = 12;
const STREAM_DESC_BYTES = STREAM_DESC_FLOATS * 4;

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
    slotAndDst: u32,  // (dstQuadIdx << 16) | staticSlotId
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
    let slotId = d.slotAndDst & 0xffffu;
    let dstQuad = d.slotAndDst >> 16u;
    let s = staticQuads[slotId];
    let finalAlpha = s.flags.x * d.globalAlpha;
    let base = dstQuad * 4u;
    writeVert(base,      s.p01.x, s.p01.y, s.uv01.x, s.uv01.y, d, s, finalAlpha);
    writeVert(base + 1u, s.p01.z, s.p01.w, s.uv01.z, s.uv01.w, d, s, finalAlpha);
    writeVert(base + 2u, s.p23.x, s.p23.y, s.uv23.x, s.uv23.y, d, s, finalAlpha);
    writeVert(base + 3u, s.p23.z, s.p23.w, s.uv23.z, s.uv23.w, d, s, finalAlpha);
}
`;

const STREAM_QUAD_WGSL = /* wgsl */ `
struct StreamQuad {
    rect: vec4<f32>,  // (x, y, w, h)
    uv01: vec4<f32>,  // (u0, v0, u1, v1)
    uv23: vec4<f32>,  // (u2, v2, u3, v3)
    m0: vec4<f32>,    // cmd.matrix (a, b, c, d)
    m1: vec4<f32>,    // (tx, ty, alpha, bitcast<f32>(abgr))
};

struct StreamDesc {
    dstQuadBase: u32,
    srcQuadBase: u32,
    quadCount: u32,
    texLayer: u32,
    om0: vec4<f32>,   // owner.renderMatrix (a, b, c, d)
    om1: vec4<f32>,   // (tx, ty, owner.globalAlpha, 0)
};

@group(0) @binding(0) var<storage, read> streamQuads: array<StreamQuad>;
@group(0) @binding(1) var<storage, read> streamDescs: array<StreamDesc>;
@group(0) @binding(2) var<storage, read_write> dstVerts: array<vec4<f32>>;

fn writeStreamVert(vIdx: u32, cx: f32, cy: f32, u: f32, v: f32, q: StreamQuad, sd: StreamDesc, col: vec4<f32>, finalAlpha: f32) {
    let lx = cx * q.m0.x + cy * q.m0.z + q.m1.x;
    let ly = cx * q.m0.y + cy * q.m0.w + q.m1.y;
    let wx = lx * sd.om0.x + ly * sd.om0.z + sd.om1.x;
    let wy = lx * sd.om0.y + ly * sd.om0.w + sd.om1.y;
    let o = vIdx * 4u;
    dstVerts[o]      = vec4<f32>(wx, wy, u, v);
    dstVerts[o + 1u] = col;
    dstVerts[o + 2u] = vec4<f32>(1.0, 0.0, finalAlpha, f32(sd.texLayer));
    dstVerts[o + 3u] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sd = streamDescs[gid.y];
    if (gid.x >= sd.quadCount) { return; }
    let q = streamQuads[sd.srcQuadBase + gid.x];
    let col = unpack4x8unorm(bitcast<u32>(q.m1.w));
    let finalAlpha = q.m1.z * sd.om1.z;
    let base = (sd.dstQuadBase + gid.x) * 4u;
    let x0 = q.rect.x;
    let y0 = q.rect.y;
    let x1 = x0 + q.rect.z;
    let y1 = y0 + q.rect.w;
    writeStreamVert(base,      x0, y0, q.uv01.x, q.uv01.y, q, sd, col, finalAlpha);
    writeStreamVert(base + 1u, x1, y0, q.uv01.z, q.uv01.w, q, sd, col, finalAlpha);
    writeStreamVert(base + 2u, x1, y1, q.uv23.x, q.uv23.y, q, sd, col, finalAlpha);
    writeStreamVert(base + 3u, x0, y1, q.uv23.z, q.uv23.w, q, sd, col, finalAlpha);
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

export interface GPUStreamRun {
    element: IPrimitiveRenderElement2D;
    primitiveShaderData: ShaderData;
    owner: WebRenderStruct2D;
    tex: BaseTexture;
    internalTex: any;
    blendMode: number;
    texLayer: number;
    buf: ArrayBuffer;
    f32: Float32Array;
    u32: Uint32Array;
    cap: number;
    count: number;
}

export interface GPUCmdStreamState {
    runs: GPUStreamRun[];
    elements: IPrimitiveRenderElement2D[];
    activeCount: number;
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

    // Stream-quad compute pipeline (CommandStream DrawTextureCmd/DrawImageCmd batches -> same _dstVB!)
    private static _streamPipeline: GPUComputePipeline = null;
    private static _streamBGL: GPUBindGroupLayout = null;
    private static _streamBG: GPUBindGroup = null;
    private static _streamBgQuadBuf: GPUBuffer = null;
    private static _streamBgDescBuf: GPUBuffer = null;
    private static _streamBgDstBuf: GPUBuffer = null;
    private static _streamQuadCPU: Float32Array = null;
    private static _streamQuadGPU: GPUBuffer = null;
    private static _streamQuadCap: number = 0;
    private static _streamDescBuf: ArrayBuffer = null;
    private static _streamDescF32: Float32Array = null;
    private static _streamDescU32: Uint32Array = null;
    private static _streamDescGPU: GPUBuffer = null;
    private static _streamDescCap: number = 0;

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

    // Active quads & streams for current pass (retained across repaint=false frames until next beginBatchFrame)
    private static _frameQuadCursor: number = 0;
    private static _activeQuads: GPUQuadRecord[] = [];
    private static _activeQuadDsts: Int32Array = new Int32Array(2048);
    private static _activeQuadCount: number = 0;
    private static _activeStreamRuns: GPUStreamRun[] = [];
    private static _activeStreamDsts: Int32Array = new Int32Array(256);
    private static _activeStreamCount: number = 0;
    private static _maxStreamQuads: number = 0;
    private static _renderStateScratch: any = { stateKey: 0, typeKey: 0, textureKey: 0, texture: null };
    private static readonly _emptyElements: IPrimitiveRenderElement2D[] = [];

    // Lightweight unit pool
    private static _unitPool: GPUQuadUnit[] = [];

    // Diagnostics
    static statsFrames: number = 0;
    static statsQuads: number = 0;
    static statsStreamQuads: number = 0;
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

        const streamMod = dev.createShaderModule({ label: "StreamQuadExpandWGSL", code: STREAM_QUAD_WGSL });
        this._streamBGL = dev.createBindGroupLayout({
            label: "StreamQuadExpandBGL",
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
        });
        this._streamPipeline = dev.createComputePipeline({
            label: "StreamQuadExpandPipe",
            layout: dev.createPipelineLayout({ bindGroupLayouts: [this._streamBGL] }),
            compute: { module: streamMod, entryPoint: "main" },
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
        this._ensureStreamCapacity(1024, 64);

        this._engine.register2DComputeTask({
            hasWork: () => WebGPUQuadComputeBatch._activeQuadCount > 0 || WebGPUQuadComputeBatch._activeStreamCount > 0,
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

    private static _ensureDstQuadCapacity(neededQuads: number): void {
        const capNeeded = Math.min(this._maxQuads, neededQuads);
        if (capNeeded <= this._dstQuadCap) return;
        const newCap = Math.min(this._maxQuads, Math.max(capNeeded, Math.max(2048, this._dstQuadCap * 2)));
        this._dstVB.setDataLength(newCap * DST_QUAD_BYTES);
        this._dstQuadCap = newCap;
    }

    private static _ensureStreamCapacity(neededQuads: number, neededDescs: number): void {
        if (neededQuads > this._streamQuadCap || !this._streamQuadGPU) {
            const newCap = Math.max(neededQuads, Math.max(1024, this._streamQuadCap * 2));
            if (this._streamQuadGPU) {
                this._engine.stagingRing?.onBufferDestroyed(this._streamQuadGPU);
                this._streamQuadGPU.destroy();
            }
            this._streamQuadGPU = this._device.createBuffer({
                label: "StreamQuadInsts",
                size: newCap * STREAM_QUAD_BYTES,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this._streamQuadCPU = new Float32Array(newCap * STREAM_QUAD_FLOATS);
            this._streamQuadCap = newCap;
        }
        if (neededDescs > this._streamDescCap || !this._streamDescGPU) {
            const newCap = Math.max(neededDescs, Math.max(64, this._streamDescCap * 2));
            if (this._streamDescGPU) {
                this._engine.stagingRing?.onBufferDestroyed(this._streamDescGPU);
                this._streamDescGPU.destroy();
            }
            this._streamDescGPU = this._device.createBuffer({
                label: "StreamQuadDescs",
                size: newCap * STREAM_DESC_BYTES,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this._streamDescBuf = new ArrayBuffer(newCap * STREAM_DESC_BYTES);
            this._streamDescF32 = new Float32Array(this._streamDescBuf);
            this._streamDescU32 = new Uint32Array(this._streamDescBuf);
            this._streamDescCap = newCap;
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
        this._frameQuadCursor = 0;
        this._activeQuadCount = 0;
        this._activeStreamCount = 0;
        this._maxStreamQuads = 0;
        this._frameBatches = 0;
    }

    /**
     * WebGPU-only CommandStream fast path for DrawTextureCmd / DrawImageCmd lists
     * (e.g. BatchRenderer HP bars & damage numbers). Bypasses compileCommand,
     * GraphicsOp2D, syncGraphicsOps, Web2DGraphicsVertexBuffer, and BatchBuffer.add.
     */
    static buildCmdStream(ownerStruct: WebRenderStruct2D, cmds: any[], state: GPUCmdStreamState | null): GPUCmdStreamState | null {
        if (!this.isAvailable() || Config.uvClipMode === "gpu") return null;
        const n = cmds.length;
        if (n < 2) return null;

        // Fast eligibility check: all DrawTextureCmd or DrawImageCmd, no percent, no per-cmd blendMode, numeric color
        for (let i = 0; i < n; i++) {
            const c = cmds[i];
            if (!c) return null;
            const id = c.cmdID;
            if (id !== "DrawTextureCmd" && id !== "DrawImageCmd") return null;
            if (c.percent || c.blendMode) return null;
            if (c.color != null && typeof c.color !== "number") return null;
        }

        const subShader = Shader2D.graphicsShader?.getSubShaderAt(0);
        if (!subShader) return null;

        if (!state) {
            state = { runs: [], elements: [], activeCount: 0 };
        }
        const runs = state.runs;
        const elements = state.elements;
        const blendMode = ownerStruct.blendMode;
        let runIdx = -1;
        let curRun: GPUStreamRun = null;
        let curTexRes: BaseTexture = null;
        let curInternalTex: any = null;
        let curLayer = -1;

        for (let i = 0; i < n; i++) {
            const c = cmds[i];
            const tex: Texture = c._texture || c.texture;
            if (!tex || tex.destroyed) continue;
            if (!tex.valid) return null;
            const bitmap = tex.bitmap;
            if (!bitmap || bitmap.destroyed) continue;

            let w = c.width;
            let h = c.height;
            if (!(w > 0) || !(h > 0)) continue;
            const sw = tex.sourceWidth || w;
            const sh = tex.sourceHeight || h;
            const wRate = w / sw;
            const hRate = h / sh;
            const rw = tex.width * wRate;
            const rh = tex.height * hRate;
            if (!(rw > 0) || !(rh > 0)) continue;
            const rx = c.x + tex.offsetX * wRate;
            const ry = c.y + tex.offsetY * hRate;

            let texRes: BaseTexture = bitmap;
            let texLayer = 0;
            const reg = TextureArrayRegistry2D.resolve(bitmap);
            if (reg) {
                texRes = reg.array;
                texLayer = reg.layer | 0;
            }
            const internalTex = texRes._texture;
            if (!internalTex) continue;

            if (!curRun || curTexRes !== texRes || curInternalTex !== internalTex || curLayer !== texLayer) {
                runIdx++;
                curTexRes = texRes;
                curInternalTex = internalTex;
                curLayer = texLayer;
                curRun = runs[runIdx];
                if (!curRun) {
                    const sd = LayaGL.renderDeviceFactory.createShaderData();
                    BlendModeHandler.initBlendMode(sd);
                    const el = LayaGL.render2DRenderPassFactory.createPrimitiveRenderElement2D();
                    el.nodeCommonMap = ["Sprite2D"];
                    el.owner = ownerStruct;
                    el.value2DShaderData = ownerStruct.spriteShaderData;
                    el.primitiveShaderData = sd;
                    el.subShader = subShader;
                    el.materialShaderData = null;
                    el.renderStateIsBySprite = true;
                    el.geometry = this._sharedDummyGeo;
                    const initCap = 64;
                    const buf = new ArrayBuffer(initCap * STREAM_QUAD_BYTES);
                    curRun = {
                        element: el,
                        primitiveShaderData: sd,
                        owner: ownerStruct,
                        tex: null,
                        internalTex: null,
                        blendMode: -1,
                        texLayer: 0,
                        buf,
                        f32: new Float32Array(buf),
                        u32: new Uint32Array(buf),
                        cap: initCap,
                        count: 0,
                    };
                    (el as any)._gpuStream = curRun;
                    runs[runIdx] = curRun;
                }
                curRun.count = 0;
                curRun.owner = ownerStruct;
                curRun.texLayer = texLayer;
                const el = curRun.element;
                if (el.owner !== ownerStruct) el.owner = ownerStruct;
                if (el.value2DShaderData !== ownerStruct.spriteShaderData) el.value2DShaderData = ownerStruct.spriteShaderData;
                if (curRun.tex !== texRes || curRun.internalTex !== internalTex || curRun.blendMode !== blendMode) {
                    const sd = curRun.primitiveShaderData;
                    const st = GraphicsOpRenderStateHelper.syncShaderData(
                        sd, texRes, blendMode, false, false, false, this._renderStateScratch
                    );
                    if ((st.typeKey & ShaderDefines2D.DEFINE_BIT_USE_TEX_ARRAY) !== 0)
                        sd.setTexture(ShaderDefines2D.UNIFORM_SPRITETEXTURE_ARRAY, texRes);
                    else
                        sd.setTexture(ShaderDefines2D.UNIFORM_SPRITETEXTURE, texRes);
                    BlendModeHandler.setShaderData(blendMode as BlendMode, sd);
                    el.textureKey = st.textureKey;
                    el.typeKey = st.typeKey;
                    el.renderStateIsBySprite = true;
                    curRun.tex = texRes;
                    curRun.internalTex = internalTex;
                    curRun.blendMode = blendMode;
                }
                elements[runIdx] = el;
            }

            if (curRun.count >= curRun.cap) {
                const newCap = curRun.cap * 2;
                const newBuf = new ArrayBuffer(newCap * STREAM_QUAD_BYTES);
                const newF32 = new Float32Array(newBuf);
                newF32.set(curRun.f32);
                curRun.buf = newBuf;
                curRun.f32 = newF32;
                curRun.u32 = new Uint32Array(newBuf);
                curRun.cap = newCap;
            }

            const uv = c.uv || tex._uv || tex.uv || Texture.DEF_UV;
            const o = curRun.count * STREAM_QUAD_FLOATS;
            const f32 = curRun.f32;
            f32[o] = rx;
            f32[o + 1] = ry;
            f32[o + 2] = rw;
            f32[o + 3] = rh;
            if (uv.length >= 8) {
                f32[o + 4] = uv[0];
                f32[o + 5] = uv[1];
                f32[o + 6] = uv[2];
                f32[o + 7] = uv[3];
                f32[o + 8] = uv[4];
                f32[o + 9] = uv[5];
                f32[o + 10] = uv[6];
                f32[o + 11] = uv[7];
            } else {
                const u0 = uv[0], v0 = uv[1], u1 = uv[2], v1 = uv[3];
                f32[o + 4] = u0; f32[o + 5] = v0;
                f32[o + 6] = u1; f32[o + 7] = v0;
                f32[o + 8] = u1; f32[o + 9] = v1;
                f32[o + 10] = u0; f32[o + 11] = v1;
            }
            const mat = c.matrix;
            if (mat) {
                f32[o + 12] = mat.a;
                f32[o + 13] = mat.b;
                f32[o + 14] = mat.c;
                f32[o + 15] = mat.d;
                f32[o + 16] = mat.tx;
                f32[o + 17] = mat.ty;
            } else {
                f32[o + 12] = 1;
                f32[o + 13] = 0;
                f32[o + 14] = 0;
                f32[o + 15] = 1;
                f32[o + 16] = 0;
                f32[o + 17] = 0;
            }
            f32[o + 18] = c.alpha == null ? 1 : c.alpha;
            curRun.u32[o + 19] = (c.color == null ? 0xffffffff : c.color) >>> 0;
            curRun.count++;
        }

        const runCount = runIdx + 1;
        elements.length = runCount;
        state.activeCount = runCount;
        ownerStruct.renderElements = elements;
        return state;
    }

    static clearCmdStream(ownerStruct: WebRenderStruct2D | null, state: GPUCmdStreamState | null): void {
        if (state) {
            state.elements.length = 0;
            state.activeCount = 0;
        }
        if (ownerStruct) {
            ownerStruct.renderElements = this._emptyElements;
        }
    }

    static destroyCmdStream(state: GPUCmdStreamState | null): void {
        if (!state) return;
        for (let i = 0; i < state.runs.length; i++) {
            const r = state.runs[i];
            if (!r) continue;
            r.element.primitiveShaderData = null;
            r.element.geometry = null;
            r.element.destroy();
            r.primitiveShaderData.destroy();
        }
        state.runs.length = 0;
        state.elements.length = 0;
        state.activeCount = 0;
    }

    static emitBatch(
        batchedGeometry: IRenderGeometryElement,
        elementArray: IPrimitiveRenderElement2D[],
        start: number,
        end: number,
        indice?: Int16Array
    ): void {
        if (batchedGeometry.bufferState !== this._dstBufferState) {
            batchedGeometry.bufferState = this._dstBufferState;
        }
        const firstQuad = this._frameQuadCursor;
        let cursor = firstQuad;
        const maxQ = this._maxQuads;

        for (let i = start; i <= end; i++) {
            const el: any = elementArray[indice !== undefined ? indice[i] : i];
            const q: GPUQuadRecord = el._gpuQuad;
            if (q) {
                if (cursor + 1 > maxQ) break;
                const qi = this._activeQuadCount++;
                if (qi >= this._activeQuadDsts.length) {
                    const next = new Int32Array(this._activeQuadDsts.length * 2);
                    next.set(this._activeQuadDsts);
                    this._activeQuadDsts = next;
                }
                this._activeQuads[qi] = q;
                this._activeQuadDsts[qi] = cursor;
                cursor++;
                continue;
            }
            const sr: GPUStreamRun = el._gpuStream;
            if (sr && sr.count > 0) {
                if (cursor + sr.count > maxQ) break;
                const si = this._activeStreamCount++;
                if (si >= this._activeStreamDsts.length) {
                    const next = new Int32Array(this._activeStreamDsts.length * 2);
                    next.set(this._activeStreamDsts);
                    this._activeStreamDsts = next;
                }
                this._activeStreamRuns[si] = sr;
                this._activeStreamDsts[si] = cursor;
                if (sr.count > this._maxStreamQuads) this._maxStreamQuads = sr.count;
                cursor += sr.count;
            }
        }

        const written = cursor - firstQuad;
        this._frameQuadCursor = cursor;
        if (written <= 0) return;

        batchedGeometry.setDrawElemenParams(written * 6, firstQuad * 6 * GraphicsDefines.GRAPHICS_INDEX_BYTE_SIZE);
        this._frameBatches++;
    }

    private static _flushStaging(): void {
        const quadCount = this._activeQuadCount;
        const streamCount = this._activeStreamCount;
        if (quadCount === 0 && streamCount === 0) return;

        this._ensureDstQuadCapacity(this._frameQuadCursor);
        const ring = this._engine.stagingRing;
        const store = Transform2DStore.instance;
        const chunks: any[] = (store as any).chunks;
        const soaClean = !store.dirtyM && !store.dirtyA;

        // 1. SingleQuads: dirty static slots + 32-byte dynamic transforms
        if (quadCount > 0) {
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

            this._ensureDynCapacity(quadCount);
            const f32 = this._dynF32;
            const u32 = this._dynU32;
            const active = this._activeQuads;
            const dsts = this._activeQuadDsts;

            for (let i = 0; i < quadCount; i++) {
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
                } else {
                    const m = owner ? owner.renderMatrix : null;
                    if (m) {
                        f32[o] = m.a; f32[o + 1] = m.b; f32[o + 2] = m.c;
                        f32[o + 3] = m.d; f32[o + 4] = m.tx; f32[o + 5] = m.ty;
                    } else {
                        f32[o] = 1; f32[o + 1] = 0; f32[o + 2] = 0;
                        f32[o + 3] = 1; f32[o + 4] = 0; f32[o + 5] = 0;
                    }
                    f32[o + 6] = owner ? owner.globalAlpha : 1;
                }
                u32[o + 7] = ((dsts[i] & 0xffff) << 16) | (q.slotId & 0xffff);
            }

            this._paramsCPU[0] = quadCount;
            const dynBytes = quadCount * DYN_BYTES;
            if (ring) {
                ring.writeBuffer(this._dynGPU, 0, this._dynBuf, 0, dynBytes, 0);
                ring.writeBuffer(this._paramsGPU, 0, this._paramsCPU, 0, 16, 0);
            } else {
                this._device.queue.writeBuffer(this._dynGPU, 0, this._dynBuf, 0, dynBytes);
                this._device.queue.writeBuffer(this._paramsGPU, 0, this._paramsCPU.buffer, 0, 16);
            }
        }

        // 2. CommandStream quads (BatchRenderer HP bars & damage numbers): bulk memcpy + owner descs!
        let totalStreamQuads = 0;
        if (streamCount > 0) {
            for (let i = 0; i < streamCount; i++) {
                totalStreamQuads += this._activeStreamRuns[i].count;
            }
            this._ensureStreamCapacity(Math.max(1, totalStreamQuads), streamCount);
            const qCPU = this._streamQuadCPU;
            const dF32 = this._streamDescF32;
            const dU32 = this._streamDescU32;
            let srcOff = 0;
            for (let i = 0; i < streamCount; i++) {
                const run = this._activeStreamRuns[i];
                const cnt = run.count;
                const fltLen = cnt * STREAM_QUAD_FLOATS;
                qCPU.set(run.f32.subarray(0, fltLen), srcOff * STREAM_QUAD_FLOATS);
                const doff = i * STREAM_DESC_FLOATS;
                dU32[doff] = this._activeStreamDsts[i];
                dU32[doff + 1] = srcOff;
                dU32[doff + 2] = cnt;
                dU32[doff + 3] = run.texLayer;
                const owner: any = run.owner;
                if (soaClean && owner && owner.transSlot >= 0 && owner._alphaBaseSlot < 0 && owner._blendMode !== BlendMode.mask) {
                    const slot = owner.transSlot;
                    const w: Float32Array = chunks[slot >> Chunk.Shift].world;
                    const wo = (slot & Chunk.Mask) << 3;
                    dF32[doff + 4] = w[wo];
                    dF32[doff + 5] = w[wo + 1];
                    dF32[doff + 6] = w[wo + 2];
                    dF32[doff + 7] = w[wo + 3];
                    dF32[doff + 8] = w[wo + 4];
                    dF32[doff + 9] = w[wo + 5];
                    dF32[doff + 10] = w[wo + 6];
                } else {
                    const m = owner ? owner.renderMatrix : null;
                    if (m) {
                        dF32[doff + 4] = m.a; dF32[doff + 5] = m.b; dF32[doff + 6] = m.c;
                        dF32[doff + 7] = m.d; dF32[doff + 8] = m.tx; dF32[doff + 9] = m.ty;
                    } else {
                        dF32[doff + 4] = 1; dF32[doff + 5] = 0; dF32[doff + 6] = 0;
                        dF32[doff + 7] = 1; dF32[doff + 8] = 0; dF32[doff + 9] = 0;
                    }
                    dF32[doff + 10] = owner ? owner.globalAlpha : 1;
                }
                dF32[doff + 11] = 0;
                srcOff += cnt;
            }
            const sqBytes = totalStreamQuads * STREAM_QUAD_BYTES;
            const sdBytes = streamCount * STREAM_DESC_BYTES;
            if (ring) {
                ring.writeBuffer(this._streamQuadGPU, 0, qCPU, 0, sqBytes, 0);
                ring.writeBuffer(this._streamDescGPU, 0, this._streamDescBuf, 0, sdBytes, 0);
            } else {
                this._device.queue.writeBuffer(this._streamQuadGPU, 0, qCPU.buffer, 0, sqBytes);
                this._device.queue.writeBuffer(this._streamDescGPU, 0, this._streamDescBuf, 0, sdBytes);
            }
        }

        this.statsFrames++;
        this.statsQuads += quadCount;
        this.statsStreamQuads += totalStreamQuads;
        this.statsBatches += this._frameBatches;
    }

    private static _encodeCompute(pass: GPUComputePassEncoder): void {
        const dstGpuBuf: GPUBuffer = (this._dstVB as any).source._source;
        const quadCount = this._activeQuadCount;
        if (quadCount > 0) {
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
            pass.dispatchWorkgroups((quadCount + 63) >> 6, 1, 1);
        }

        const streamCount = this._activeStreamCount;
        if (streamCount > 0 && this._maxStreamQuads > 0) {
            if (!this._streamBG || this._streamBgQuadBuf !== this._streamQuadGPU
                || this._streamBgDescBuf !== this._streamDescGPU || this._streamBgDstBuf !== dstGpuBuf) {
                this._streamBG = this._device.createBindGroup({
                    label: "StreamQuadExpandBG",
                    layout: this._streamBGL,
                    entries: [
                        { binding: 0, resource: { buffer: this._streamQuadGPU } },
                        { binding: 1, resource: { buffer: this._streamDescGPU } },
                        { binding: 2, resource: { buffer: dstGpuBuf } },
                    ],
                });
                this._streamBgQuadBuf = this._streamQuadGPU;
                this._streamBgDescBuf = this._streamDescGPU;
                this._streamBgDstBuf = dstGpuBuf;
            }
            pass.setPipeline(this._streamPipeline);
            pass.setBindGroup(0, this._streamBG);
            pass.dispatchWorkgroups((this._maxStreamQuads + 63) >> 6, streamCount, 1);
        }
    }
}

(globalThis as any).WebGPUQuadComputeBatch = WebGPUQuadComputeBatch;
