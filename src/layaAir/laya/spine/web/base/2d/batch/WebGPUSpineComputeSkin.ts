import { LayaGL } from "../../../../../layagl/LayaGL";
import { Matrix } from "../../../../../maths/Matrix";
import { IRenderElement2D } from "../../../../../RenderDriver/DriverDesign/2DRenderPass/IRenderElement2D";
import { IBufferState } from "../../../../../RenderDriver/DriverDesign/RenderDevice/IBufferState";
import { EDeviceBufferUsage } from "../../../../../RenderDriver/DriverDesign/RenderDevice/IDeviceBuffer";
import { IIndexBuffer } from "../../../../../RenderDriver/DriverDesign/RenderDevice/IIndexBuffer";
import { IRenderGeometryElement } from "../../../../../RenderDriver/DriverDesign/RenderDevice/IRenderGeometryElement";
import { IVertexBuffer } from "../../../../../RenderDriver/DriverDesign/RenderDevice/IVertexBuffer";
import { BufferUsage } from "../../../../../RenderEngine/RenderEnum/BufferTargetType";
import { DrawType } from "../../../../../RenderEngine/RenderEnum/DrawType";
import { IndexFormat } from "../../../../../RenderEngine/RenderEnum/IndexFormat";
import { MeshTopology } from "../../../../../RenderEngine/RenderEnum/RenderPologyMode";
import { Material } from "../../../../../resource/Material";
import { FastSinglelist } from "../../../../../utils/SingletonList";
import { SpineShaderInit } from "../../../../shader/SpineShaderInit";
import { ESpineRenderType } from "../../../../SpineSkeleton";
import { FrameRenderData, SkinAniRenderData } from "../optimize/AnimationRender";
import { VBCreator } from "../buffer/VBCreator";
import { SpineRenderUpdater } from "../optimize/SpineRenderUpdater";
import { MultiRenderData } from "../buffer/MultiRenderData";

// Normalized static rest-pose vertex: 28 floats (112 bytes, 16-byte aligned)
// [u, v, 0, 0, r, g, b, a, r2, g2, b2, a2, x0,y0,w0,b0, x1,y1,w1,b1, x2,y2,w2,b2, x3,y3,w3,b3]
const SRC_VERT_FLOATS = 28;
const SRC_VERT_BYTES = SRC_VERT_FLOATS * 4;
// Output SpineNormalVertexDeclaration: 12 floats (48 bytes)
// [u, v, r, g, b, a, wx, wy, r2, g2, b2, a2]
const DST_VERT_FLOATS = 12;
const DST_VERT_BYTES = DST_VERT_FLOATS * 4;
// Per-instance descriptor: 16 floats/u32s (64 bytes)
const INST_FLOATS = 16;
const INST_BYTES = INST_FLOATS * 4;

const SKIN_WGSL = /* wgsl */ `
struct SrcVert {
    uv: vec2<f32>,
    extraStart: u32,
    extraCount: u32,
    color: vec4<f32>,
    color2: vec4<f32>,
    b0: vec4<f32>,
    b1: vec4<f32>,
    b2: vec4<f32>,
    b3: vec4<f32>,
};

struct SpineInst {
    srcVertOff: u32,
    dstVertOff: u32,
    vertCount: u32,
    boneBase: u32,
    m0: vec4<f32>,    // (a, b, c, d)
    m1: vec4<f32>,    // (tx, ty, offX, offY)
    color: vec4<f32>, // skeleton.color
};

@group(0) @binding(0) var<storage, read> srcVerts: array<SrcVert>;
@group(0) @binding(1) var<storage, read> bones: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> instances: array<SpineInst>;
@group(0) @binding(3) var<storage, read_write> dstVerts: array<f32>;
@group(0) @binding(4) var<storage, read> extraWeights: array<vec4<f32>>;

fn skinBone(bBase: u32, pwb: vec4<f32>) -> vec2<f32> {
    if (pwb.z == 0.0) { return vec2<f32>(0.0); }
    let bi = (bBase + u32(pwb.w)) * 2u;
    let up = bones[bi];
    let dn = bones[bi + 1u];
    return vec2<f32>(
        up.x * pwb.x + up.y * pwb.y + up.z,
        dn.x * pwb.x + dn.y * pwb.y + dn.z
    ) * pwb.z;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let inst = instances[gid.y];
    if (gid.x >= inst.vertCount) { return; }
    let sv = srcVerts[inst.srcVertOff + gid.x];
    var p = skinBone(inst.boneBase, sv.b0)
          + skinBone(inst.boneBase, sv.b1)
          + skinBone(inst.boneBase, sv.b2)
          + skinBone(inst.boneBase, sv.b3);
    for (var ei: u32 = 0u; ei < sv.extraCount; ei = ei + 1u) {
        p = p + skinBone(inst.boneBase, extraWeights[sv.extraStart + ei]);
    }
    let wx = inst.m0.x * p.x - inst.m0.z * p.y + inst.m1.x;
    let wy = inst.m0.y * p.x - inst.m0.w * p.y + inst.m1.y;
    let o = (inst.dstVertOff + gid.x) * 12u;
    dstVerts[o]       = sv.uv.x;
    dstVerts[o + 1u]  = sv.uv.y;
    dstVerts[o + 2u]  = sv.color.x * inst.color.x;
    dstVerts[o + 3u]  = sv.color.y * inst.color.y;
    dstVerts[o + 4u]  = sv.color.z * inst.color.z;
    dstVerts[o + 5u]  = sv.color.w * inst.color.w;
    dstVerts[o + 6u]  = wx;
    dstVerts[o + 7u]  = wy;
    dstVerts[o + 8u]  = sv.color2.x;
    dstVerts[o + 9u]  = sv.color2.y;
    dstVerts[o + 10u] = sv.color2.z;
    dstVerts[o + 11u] = sv.color2.w;
}
`;

interface SrcMeshEntry {
    srcVertOff: number;
    vertCount: number;
    maxBoneId: number;
}

export interface ComputeSpineSubMeshTag {
    record: ComputeSpineRecord;
    subMeshIndex: number;
}

export interface ComputeSpineRecord {
    srcMesh: SrcMeshEntry;
    vb: VBCreator;
    ib: Uint16Array | Uint32Array | Uint8Array;
    mulitRenderData: MultiRenderData;
    skeleton: spine.Skeleton;
    matrix: Matrix;
    offsetX: number;
    offsetY: number;
    // Per-batch-pass deduplication (if a skeleton has multiple submeshes/materials)
    scheduledGen: number;
    scheduledDstVertOff: number;
}

/**
 * WebGPU-only compute-shader Spine skinning + single-buffer batched rendering.
 *
 * Replaces CPU `computeWorldVertices` + `Spine2DNormalRenderUpdater` + per-frame
 * `SpineWholeBuffer` vertex uploads with a single WGSL compute dispatch inside
 * `WebGPURenderCommandEncoder.startRender()` (zero extra encoders/submits).
 * Outputs LayaAir's exact `SpineNormalVertexDeclaration` (12 floats/vert) so all
 * existing SpineStandard shaders, blend modes, two-color tint, and GPURenderBundles
 * work seamlessly.
 */
export class WebGPUSpineComputeSkin {
    static enabled: boolean = true;

    private static _initialized: boolean = false;
    private static _available: boolean | null = null;
    private static _engine: any = null;
    private static _device: GPUDevice = null;
    private static _pipeline: GPUComputePipeline = null;
    private static _bindGroupLayout: GPUBindGroupLayout = null;
    private static _bindGroup: GPUBindGroup = null;
    private static _bgSrcBuf: GPUBuffer = null;
    private static _bgBoneBuf: GPUBuffer = null;
    private static _bgInstBuf: GPUBuffer = null;
    private static _bgDstBuf: GPUBuffer = null;
    private static _bgExtraBuf: GPUBuffer = null;

    // Static append-only rest-pose vertex storage buffer (shared across all Spine templates)
    private static _srcCache: WeakMap<VBCreator, SrcMeshEntry> = new WeakMap();
    private static _srcBuf: ArrayBuffer = null;
    private static _srcCPU: Float32Array = null;
    private static _srcU32: Uint32Array = null;
    private static _srcGPU: GPUBuffer = null;
    private static _srcVertCap: number = 0;
    private static _srcVertUsed: number = 0;
    private static _srcDirtyStartVert: number = 0;
    private static _srcDirtyEndVert: number = 0;

    // Static append-only overflow bone weights (>4 bones/vert, e.g. boss0 7-bone & grass 5-bone)
    private static _extraCPU: Float32Array = null;
    private static _extraGPU: GPUBuffer = null;
    private static _extraCap: number = 0;
    private static _extraUsed: number = 0;
    private static _extraDirtyStart: number = 0;
    private static _extraDirtyEnd: number = 0;

    // Dynamic per-frame bones & instance descriptors
    private static _bonesCPU: Float32Array = null;
    private static _bonesGPU: GPUBuffer = null;
    private static _bonesCap: number = 0; // in bones (8 floats each)

    private static _instCPU: ArrayBuffer = null;
    private static _instU32: Uint32Array = null;
    private static _instF32: Float32Array = null;
    private static _instGPU: GPUBuffer = null;
    private static _instCap: number = 0;

    // Dynamic per-frame skinned output vertex buffer (VERTEX | STORAGE) + index buffer
    private static _dstVB: IVertexBuffer = null;
    private static _dstIB: IIndexBuffer = null;
    private static _dstBufferState: IBufferState = null;
    private static _dstVertCap: number = 0;
    private static _dstIdxCPU: Uint16Array = null;
    private static _dstIdxCap: number = 0;

    // Active scheduled instances (retained across repaint=false frames until next reset!)
    private static _activeRecords: ComputeSpineRecord[] = [];
    private static _activeRecordCount: number = 0;
    private static _frameGen: number = 1;
    private static _frameDstVertOff: number = 0;
    private static _frameDstIdxOff: number = 0;
    private static _frameMaxVertsPerInst: number = 0;
    private static _indicesDirty: boolean = false;

    // Geometry -> ComputeSpineSubMeshTag lookup
    private static _geoTagMap: WeakMap<IRenderGeometryElement, ComputeSpineSubMeshTag> = new WeakMap();

    // Diagnostics
    static statsFrames: number = 0;
    static statsInstances: number = 0;
    static statsVerts: number = 0;

    static isAvailable(): boolean {
        if (!this.enabled) return false;
        if (this._available !== null) return this._available;
        const eng: any = LayaGL.renderEngine;
        if (!eng || typeof eng.getDevice !== "function" || typeof eng.register2DComputeTask !== "function") {
            this._available = false;
            return false;
        }
        const dev = eng.getDevice();
        if (!dev) return false;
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
        const module = dev.createShaderModule({ label: "SpineComputeSkinWGSL", code: SKIN_WGSL });
        this._bindGroupLayout = dev.createBindGroupLayout({
            label: "SpineComputeSkinBGL",
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            ],
        });
        this._pipeline = dev.createComputePipeline({
            label: "SpineComputeSkinPipe",
            layout: dev.createPipelineLayout({ bindGroupLayouts: [this._bindGroupLayout] }),
            compute: { module, entryPoint: "main" },
        });

        this._ensureSrcCapacity(4096);
        this._ensureExtraCapacity(1024);
        this._ensureBoneCapacity(1024);
        this._ensureInstCapacity(128);
        this._ensureDstCapacity(8192, 24576);

        this._engine.register2DComputeTask({
            hasWork: () => WebGPUSpineComputeSkin._activeRecordCount > 0,
            flushStaging: () => WebGPUSpineComputeSkin._flushStaging(),
            encodeCompute: (pass: GPUComputePassEncoder) => WebGPUSpineComputeSkin._encodeCompute(pass),
        });
    }

    private static _ensureSrcCapacity(neededVerts: number): void {
        if (neededVerts <= this._srcVertCap && this._srcGPU) return;
        const newCap = Math.max(neededVerts, Math.max(4096, this._srcVertCap * 2));
        const newBuf = new ArrayBuffer(newCap * SRC_VERT_BYTES);
        const newCPU = new Float32Array(newBuf);
        if (this._srcCPU && this._srcVertUsed > 0) {
            newCPU.set(this._srcCPU.subarray(0, this._srcVertUsed * SRC_VERT_FLOATS), 0);
        }
        if (this._srcGPU) {
            this._engine.stagingRing?.onBufferDestroyed(this._srcGPU);
            this._srcGPU.destroy();
        }
        this._srcGPU = this._device.createBuffer({
            label: "SpineComputeSrcVerts",
            size: newCap * SRC_VERT_BYTES,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._srcBuf = newBuf;
        this._srcCPU = newCPU;
        this._srcU32 = new Uint32Array(newBuf);
        this._srcVertCap = newCap;
        // Re-upload all existing vertices into the new GPU buffer
        this._srcDirtyStartVert = 0;
        this._srcDirtyEndVert = this._srcVertUsed;
    }

    private static _ensureExtraCapacity(neededEntries: number): void {
        if (neededEntries <= this._extraCap && this._extraGPU) return;
        const newCap = Math.max(neededEntries, Math.max(1024, this._extraCap * 2));
        const newCPU = new Float32Array(newCap * 4);
        if (this._extraCPU && this._extraUsed > 0) {
            newCPU.set(this._extraCPU.subarray(0, this._extraUsed * 4), 0);
        }
        if (this._extraGPU) {
            this._engine.stagingRing?.onBufferDestroyed(this._extraGPU);
            this._extraGPU.destroy();
        }
        this._extraGPU = this._device.createBuffer({
            label: "SpineComputeExtraWeights",
            size: newCap * 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._extraCPU = newCPU;
        this._extraCap = newCap;
        this._extraDirtyStart = 0;
        this._extraDirtyEnd = this._extraUsed;
    }

    private static _ensureBoneCapacity(neededBones: number): void {
        if (neededBones <= this._bonesCap && this._bonesGPU) return;
        const newCap = Math.max(neededBones, Math.max(1024, this._bonesCap * 2));
        if (this._bonesGPU) {
            this._engine.stagingRing?.onBufferDestroyed(this._bonesGPU);
            this._bonesGPU.destroy();
        }
        this._bonesGPU = this._device.createBuffer({
            label: "SpineComputeBones",
            size: newCap * 8 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._bonesCPU = new Float32Array(newCap * 8);
        this._bonesCap = newCap;
    }

    private static _ensureInstCapacity(neededInsts: number): void {
        if (neededInsts <= this._instCap && this._instGPU) return;
        const newCap = Math.max(neededInsts, Math.max(128, this._instCap * 2));
        if (this._instGPU) {
            this._engine.stagingRing?.onBufferDestroyed(this._instGPU);
            this._instGPU.destroy();
        }
        this._instGPU = this._device.createBuffer({
            label: "SpineComputeInsts",
            size: newCap * INST_BYTES,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._instCPU = new ArrayBuffer(newCap * INST_BYTES);
        this._instU32 = new Uint32Array(this._instCPU);
        this._instF32 = new Float32Array(this._instCPU);
        this._instCap = newCap;
    }

    private static _ensureDstCapacity(neededVerts: number, neededIdxs: number): void {
        const alignIdx = (neededIdxs + 1) & ~1;
        if (neededVerts <= this._dstVertCap && alignIdx <= this._dstIdxCap && this._dstVB && this._dstIB) return;
        const newVertCap = Math.min(65535, Math.max(neededVerts, Math.max(8192, this._dstVertCap * 2)));
        const newIdxCap = Math.max(alignIdx, Math.max(24576, this._dstIdxCap * 2));
        if (!this._dstVB) {
            const vb = (LayaGL.renderDeviceFactory as any).createDeviceVertexBuffer(
                EDeviceBufferUsage.VERTEX | EDeviceBufferUsage.STORAGE | EDeviceBufferUsage.COPY_DST
            ) as IVertexBuffer;
            vb.vertexDeclaration = SpineShaderInit.SpineNormalVertexDeclaration;
            this._dstVB = vb;
            const ib = LayaGL.renderDeviceFactory.createIndexBuffer(BufferUsage.Dynamic);
            ib.indexType = IndexFormat.UInt16;
            this._dstIB = ib;
            const bs = LayaGL.renderDeviceFactory.createBufferState();
            bs.applyState([vb], ib);
            this._dstBufferState = bs;
        }
        if (newVertCap > this._dstVertCap) {
            this._dstVB.setDataLength(newVertCap * DST_VERT_BYTES);
            this._dstVertCap = newVertCap;
        }
        if (newIdxCap > this._dstIdxCap) {
            this._dstIB._setIndexDataLength(newIdxCap * 2);
            const newIdxCPU = new Uint16Array(newIdxCap);
            if (this._dstIdxCPU && this._frameDstIdxOff > 0) {
                newIdxCPU.set(this._dstIdxCPU.subarray(0, this._frameDstIdxOff), 0);
            }
            this._dstIdxCPU = newIdxCPU;
            this._dstIdxCap = newIdxCap;
        }
    }

    static getOrUploadSrcMesh(vb: VBCreator): SrcMeshEntry | null {
        const cached = this._srcCache.get(vb);
        if (cached) return cached;

        const vSize = vb.vertexSize;
        if (!vSize || vb.vbLength <= 0) return null;
        const vertCount = (vb.vbLength / vSize) | 0;
        if (vertCount <= 0) return null;

        const srcVertOff = this._srcVertUsed;
        this._ensureSrcCapacity(srcVertOff + vertCount);

        const src = vb.vb;
        const dst = this._srcCPU;
        const dstU32 = this._srcU32;
        const boneNum = Math.min(4, (vb._boneVtxCount / 4) | 0);
        const twoColor = vb.twoColorTint;
        const color2Rel = 6 + vb._boneVtxCount;

        for (let v = 0; v < vertCount; v++) {
            const so = v * vSize;
            const doff = (srcVertOff + v) * SRC_VERT_FLOATS;
            // uv + extraStart/extraCount (0 by default)
            dst[doff] = src[so];
            dst[doff + 1] = src[so + 1];
            dstU32[doff + 2] = 0;
            dstU32[doff + 3] = 0;
            // color
            dst[doff + 4] = src[so + 2];
            dst[doff + 5] = src[so + 3];
            dst[doff + 6] = src[so + 4];
            dst[doff + 7] = src[so + 5];
            // color2
            if (twoColor) {
                dst[doff + 8] = src[so + color2Rel];
                dst[doff + 9] = src[so + color2Rel + 1];
                dst[doff + 10] = src[so + color2Rel + 2];
                dst[doff + 11] = src[so + color2Rel + 3];
            } else {
                dst[doff + 8] = 0;
                dst[doff + 9] = 0;
                dst[doff + 10] = 0;
                dst[doff + 11] = 1;
            }
            // up to 4 bone influences (x, y, weight, boneId)
            for (let b = 0; b < 4; b++) {
                const bo = doff + 12 + b * 4;
                if (b < boneNum) {
                    const sbo = so + 6 + b * 4;
                    dst[bo] = src[sbo];
                    dst[bo + 1] = src[sbo + 1];
                    dst[bo + 2] = src[sbo + 2];
                    dst[bo + 3] = src[sbo + 3];
                } else {
                    dst[bo] = 0;
                    dst[bo + 1] = 0;
                    dst[bo + 2] = 0;
                    dst[bo + 3] = 0;
                }
            }
        }

        // Append overflow bone weights (>4 bones/vert, e.g. boss0 7-bone & grass 5-bone) into extraWeights pool
        if (vb.slotVBMap) {
            vb.slotVBMap.forEach((attachMap) => {
                attachMap.forEach((pos) => {
                    const ew = pos.attachment?.extraBoneWeights;
                    if (!ew || ew.length === 0) return;
                    const entryCount = (ew.length / 5) | 0;
                    const baseExtra = this._extraUsed;
                    this._ensureExtraCapacity(baseExtra + entryCount);
                    if (this._extraDirtyEnd === this._extraDirtyStart) {
                        this._extraDirtyStart = baseExtra;
                    }
                    const ex = this._extraCPU;
                    let i = 0;
                    while (i < ew.length) {
                        const localV = ew[i];
                        const startIdx = this._extraUsed;
                        let cnt = 0;
                        while (i < ew.length && ew[i] === localV) {
                            const eo = this._extraUsed * 4;
                            ex[eo] = ew[i + 1];
                            ex[eo + 1] = ew[i + 2];
                            ex[eo + 2] = ew[i + 3];
                            ex[eo + 3] = vb.getBoneId(ew[i + 4]);
                            this._extraUsed++;
                            cnt++;
                            i += 5;
                        }
                        const gv = pos.offset + localV;
                        if (gv >= 0 && gv < vertCount) {
                            const doff = (srcVertOff + gv) * SRC_VERT_FLOATS;
                            dstU32[doff + 2] = startIdx;
                            dstU32[doff + 3] = cnt;
                        }
                    }
                    this._extraDirtyEnd = Math.max(this._extraDirtyEnd, this._extraUsed);
                });
            });
        }

        let maxBoneId = 0;
        const pairs = vb.localBoneIdIndexPairs;
        for (let i = 0, n = pairs.length; i < n; i += 2) {
            if (pairs[i] > maxBoneId) maxBoneId = pairs[i];
        }

        if (this._srcDirtyEndVert === this._srcDirtyStartVert) {
            this._srcDirtyStartVert = srcVertOff;
        }
        this._srcVertUsed = srcVertOff + vertCount;
        this._srcDirtyEndVert = Math.max(this._srcDirtyEndVert, this._srcVertUsed);

        const entry: SrcMeshEntry = { srcVertOff, vertCount, maxBoneId };
        this._srcCache.set(vb, entry);
        return entry;
    }

    /** Check whether a SpineRenderUpdater's current skin/animation can run on WebGPU compute skinning. */
    static canComputeSkin(updater: SpineRenderUpdater): boolean {
        if (!this.isAvailable() || !updater) return false;
        const skinData: SkinAniRenderData = updater.currentData;
        const skinAttach = updater.skinAttach;
        const animator = updater.animator;
        if (!skinData || !skinAttach || !animator) return false;
        if (updater.owner._hasExternalSkin) return false;
        if (skinAttach.isNormalRender || skinData.isNormalRender) return false;
        if (animator.hasClip || animator.hasVertexAnimation) return false;
        if (skinAttach.type !== ESpineRenderType.boneGPU && skinAttach.type !== ESpineRenderType.rigidBody) return false;
        if (!skinData.vb || skinData.vb.vbLength <= 0) return false;
        return true;
    }

    /** Resolve the FrameRenderData (ib + multiRenderData) for static or slot-switching animations. */
    static resolveFrameData(updater: SpineRenderUpdater, curTime: number, lastFrame: number): { frame: number; frameData: FrameRenderData } | null {
        const skinData = updater.currentData;
        if (!skinData.isDynamic) {
            return { frame: 0, frameData: skinData._defaultFrameData };
        }
        const frame = updater.animator.getFrameIndex(curTime, lastFrame);
        let fd = skinData.getFrameData(frame);
        if (fd && fd.vChanges && fd.vChanges.length > 0) return null;
        if (!fd || !fd.ib) {
            for (let i = frame - 1; i >= 0; i--) {
                const prev = skinData.getFrameData(i);
                if (prev && prev.ib) {
                    fd = prev;
                    break;
                }
            }
            if (!fd || !fd.ib) fd = skinData._defaultFrameData;
        }
        return fd && fd.ib && fd.mulitRenderData ? { frame, frameData: fd } : null;
    }

    static registerTag(geo: IRenderGeometryElement, record: ComputeSpineRecord, subMeshIndex: number): void {
        (geo as any)._computeSpine = true;
        if (!geo.bufferState && this._dstBufferState) {
            geo.bufferState = this._dstBufferState;
        }
        let tag = this._geoTagMap.get(geo);
        if (tag) {
            tag.record = record;
            tag.subMeshIndex = subMeshIndex;
        } else {
            this._geoTagMap.set(geo, { record, subMeshIndex });
        }
    }

    static getTag(geo: IRenderGeometryElement): ComputeSpineSubMeshTag | undefined {
        return geo ? this._geoTagMap.get(geo) : undefined;
    }

    /** Called from SpineNormalBatch.reset() right before a new fillRenderElements pass. */
    static beginBatchFrame(): void {
        this._frameGen++;
        this._activeRecordCount = 0;
        this._frameDstVertOff = 0;
        this._frameDstIdxOff = 0;
        this._frameMaxVertsPerInst = 0;
        this._indicesDirty = false;
    }

    /** Schedule a contiguous run [start..end] of compatible compute-skinned elements into one batched draw. */
    static emitBatch(
        list: FastSinglelist<IRenderElement2D>,
        elementArray: IRenderElement2D[],
        start: number,
        end: number,
        takeElement: () => IRenderElement2D
    ): boolean {
        if (!this.isAvailable()) return false;
        const gen = this._frameGen;

        // First pass: check total vertices & indices needed for this run
        let extraVerts = 0;
        let runIndices = 0;
        for (let i = start; i <= end; i++) {
            const tag = this._geoTagMap.get(elementArray[i].geometry);
            if (!tag) continue;
            const rec = tag.record;
            const rd = rec.mulitRenderData?.renderData?.[tag.subMeshIndex];
            if (!rd || rd.length <= 0) continue;
            runIndices += rd.length;
            if (rec.scheduledGen !== gen) {
                extraVerts += rec.srcMesh.vertCount;
            }
        }
        if (runIndices === 0) return true;
        if (this._frameDstVertOff + extraVerts > 65535) return false;

        const idxStart = (this._frameDstIdxOff + 1) & ~1; // keep even -> 4-byte aligned
        this._ensureDstCapacity(this._frameDstVertOff + extraVerts, idxStart + runIndices);

        const dstIdx = this._dstIdxCPU;
        let iOff = idxStart;
        for (let i = start; i <= end; i++) {
            const tag = this._geoTagMap.get(elementArray[i].geometry);
            if (!tag) continue;
            const rec = tag.record;
            const rd = rec.mulitRenderData?.renderData?.[tag.subMeshIndex];
            if (!rd || rd.length <= 0) continue;

            if (rec.scheduledGen !== gen) {
                rec.scheduledGen = gen;
                rec.scheduledDstVertOff = this._frameDstVertOff;
                const vc = rec.srcMesh.vertCount;
                this._frameDstVertOff += vc;
                if (vc > this._frameMaxVertsPerInst) this._frameMaxVertsPerInst = vc;
                this._activeRecords[this._activeRecordCount++] = rec;
            }
            const baseV = rec.scheduledDstVertOff;
            const srcIb = rec.ib;
            const rdOff = rd.offset;
            const rdLen = rd.length;
            for (let k = 0; k < rdLen; k++) {
                dstIdx[iOff++] = srcIb[rdOff + k] + baseV;
            }
        }
        const writtenIndices = iOff - idxStart;
        if (writtenIndices === 0) return true;
        if ((iOff & 1) !== 0) {
            dstIdx[iOff++] = 0;
        }
        this._frameDstIdxOff = iOff;
        this._indicesDirty = true;

        const first = elementArray[start];
        const batchEl = takeElement();
        const geo = batchEl.geometry;
        geo.bufferState = this._dstBufferState;
        geo.indexFormat = IndexFormat.UInt16;
        geo.setDrawElemenParams(writtenIndices, idxStart * 2);

        batchEl.subShader = first.subShader;
        batchEl.materialShaderData = first.materialShaderData;
        batchEl.value2DShaderData = first.value2DShaderData;
        batchEl.renderStateIsBySprite = first.renderStateIsBySprite;
        batchEl.nodeCommonMap = first.nodeCommonMap;
        batchEl.owner = first.owner;
        batchEl.stencilClipState = first.stencilClipState;

        list.add(batchEl);
        return true;
    }

    /** Stage bones, instance descriptors, any new static rest-pose verts, and indices into StagingRing. */
    private static _flushStaging(): void {
        const count = this._activeRecordCount;
        if (count === 0) return;

        const ring = this._engine.stagingRing;

        // 1. Upload any newly registered static rest-pose meshes + overflow bone weights
        if (this._srcDirtyEndVert > this._srcDirtyStartVert) {
            const byteOff = this._srcDirtyStartVert * SRC_VERT_BYTES;
            const byteLen = (this._srcDirtyEndVert - this._srcDirtyStartVert) * SRC_VERT_BYTES;
            if (ring) {
                ring.writeBuffer(this._srcGPU, byteOff, this._srcCPU, byteOff, byteLen, 0);
            } else {
                this._device.queue.writeBuffer(this._srcGPU, byteOff, this._srcBuf, byteOff, byteLen);
            }
            this._srcDirtyStartVert = this._srcVertUsed;
            this._srcDirtyEndVert = this._srcVertUsed;
        }
        if (this._extraDirtyEnd > this._extraDirtyStart) {
            const byteOff = this._extraDirtyStart * 16;
            const byteLen = (this._extraDirtyEnd - this._extraDirtyStart) * 16;
            if (ring) {
                ring.writeBuffer(this._extraGPU, byteOff, this._extraCPU, byteOff, byteLen, 0);
            } else {
                this._device.queue.writeBuffer(this._extraGPU, byteOff, this._extraCPU.buffer, byteOff, byteLen);
            }
            this._extraDirtyStart = this._extraUsed;
            this._extraDirtyEnd = this._extraUsed;
        }

        // 2. Pack live bones + live instance descriptors for all active skeletons (works even on repaint=false!)
        this._ensureInstCapacity(count);
        let totalBones = 0;
        for (let i = 0; i < count; i++) {
            totalBones += this._activeRecords[i].srcMesh.maxBoneId + 1;
        }
        this._ensureBoneCapacity(Math.max(1, totalBones));

        const bonesCPU = this._bonesCPU;
        const instU32 = this._instU32;
        const instF32 = this._instF32;
        let boneBase = 0;
        let totalVerts = 0;

        for (let i = 0; i < count; i++) {
            const rec = this._activeRecords[i];
            const sk = rec.skeleton;
            const skBones = sk.bones;
            const pairs = rec.vb.localBoneIdIndexPairs;
            const ofx = rec.offsetX;
            const ofy = rec.offsetY;

            for (let p = 0, pn = pairs.length; p < pn; p += 2) {
                const off = (boneBase + pairs[p]) * 8;
                const bone = skBones[pairs[p + 1]];
                bonesCPU[off] = bone.a;
                bonesCPU[off + 1] = bone.b;
                bonesCPU[off + 2] = bone.worldX + ofx;
                bonesCPU[off + 3] = 0;
                bonesCPU[off + 4] = bone.c;
                bonesCPU[off + 5] = bone.d;
                bonesCPU[off + 6] = bone.worldY + ofy;
                bonesCPU[off + 7] = 0;
            }

            const io = i * INST_FLOATS;
            instU32[io] = rec.srcMesh.srcVertOff;
            instU32[io + 1] = rec.scheduledDstVertOff;
            instU32[io + 2] = rec.srcMesh.vertCount;
            instU32[io + 3] = boneBase;
            const m = rec.matrix;
            instF32[io + 4] = m.a;
            instF32[io + 5] = m.b;
            instF32[io + 6] = m.c;
            instF32[io + 7] = m.d;
            instF32[io + 8] = m.tx;
            instF32[io + 9] = m.ty;
            instF32[io + 10] = ofx;
            instF32[io + 11] = ofy;
            const sc = sk.color;
            instF32[io + 12] = sc.r;
            instF32[io + 13] = sc.g;
            instF32[io + 14] = sc.b;
            instF32[io + 15] = sc.a;

            boneBase += rec.srcMesh.maxBoneId + 1;
            totalVerts += rec.srcMesh.vertCount;
        }

        const boneBytes = Math.max(32, boneBase * 8 * 4);
        const instBytes = count * INST_BYTES;
        if (ring) {
            ring.writeBuffer(this._bonesGPU, 0, bonesCPU, 0, boneBytes, 0);
            ring.writeBuffer(this._instGPU, 0, this._instCPU, 0, instBytes, 0);
        } else {
            this._device.queue.writeBuffer(this._bonesGPU, 0, bonesCPU.buffer, 0, boneBytes);
            this._device.queue.writeBuffer(this._instGPU, 0, this._instCPU, 0, instBytes);
        }

        // 3. Upload batched indices once if fillRenderElements rebuilt them this frame
        if (this._indicesDirty && this._frameDstIdxOff > 0) {
            const alignedIdxBytes = ((this._frameDstIdxOff + 1) & ~1) * 2;
            this._dstIB.setData(this._dstIdxCPU.buffer, 0, 0, alignedIdxBytes);
            this._indicesDirty = false;
        }

        this.statsFrames++;
        this.statsInstances += count;
        this.statsVerts += totalVerts;
    }

    private static _encodeCompute(pass: GPUComputePassEncoder): void {
        const count = this._activeRecordCount;
        if (count === 0 || this._frameMaxVertsPerInst <= 0) return;

        const dstGpuBuf: GPUBuffer = (this._dstVB as any).source._source;
        if (!this._bindGroup || this._bgSrcBuf !== this._srcGPU || this._bgBoneBuf !== this._bonesGPU
            || this._bgInstBuf !== this._instGPU || this._bgDstBuf !== dstGpuBuf || this._bgExtraBuf !== this._extraGPU) {
            this._bindGroup = this._device.createBindGroup({
                label: "SpineComputeSkinBG",
                layout: this._bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this._srcGPU } },
                    { binding: 1, resource: { buffer: this._bonesGPU } },
                    { binding: 2, resource: { buffer: this._instGPU } },
                    { binding: 3, resource: { buffer: dstGpuBuf } },
                    { binding: 4, resource: { buffer: this._extraGPU } },
                ],
            });
            this._bgSrcBuf = this._srcGPU;
            this._bgBoneBuf = this._bonesGPU;
            this._bgInstBuf = this._instGPU;
            this._bgDstBuf = dstGpuBuf;
            this._bgExtraBuf = this._extraGPU;
        }

        pass.setPipeline(this._pipeline);
        pass.setBindGroup(0, this._bindGroup);
        pass.dispatchWorkgroups((this._frameMaxVertsPerInst + 63) >> 6, count, 1);
    }
}

(globalThis as any).WebGPUSpineComputeSkin = WebGPUSpineComputeSkin;
