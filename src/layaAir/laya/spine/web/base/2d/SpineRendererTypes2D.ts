
import { IRenderStruct2D } from "../../../../RenderDriver/RenderModuleData/Design/2D/IRenderStruct2D";
import { IRenderGeometryElement } from "../../../../RenderDriver/DriverDesign/RenderDevice/IRenderGeometryElement";
import { LayaGL } from "../../../../layagl/LayaGL";
import { DrawType } from "../../../../RenderEngine/RenderEnum/DrawType";
import { IndexFormat } from "../../../../RenderEngine/RenderEnum/IndexFormat";
import { MeshTopology } from "../../../../RenderEngine/RenderEnum/RenderPologyMode";
import { Material } from "../../../../resource/Material";
import { BakedSpineRenderer, StandardSpineRenderer } from "../optimize/SpineRendererTypes";
import { BaseRender2DType } from "../../../../display/SpriteConst";
import { SpineShaderInit } from "../../../shader/SpineShaderInit";
import { Spine2DNormalRenderUpdater } from "./Spine2DNormalRenderUpdater";
import { SpineOptimizeRender2D } from "./SpineOptimizeRender2D";
import { ISpineRenderDataHandle } from "../../../interface/ISpineRenderDataHandle";
import { Matrix } from "../../../../maths/Matrix";
import { Vector2 } from "../../../../maths/Vector2";
import { MultiRenderData } from "../buffer/MultiRenderData";
import { ComputeSpineRecord, WebGPUSpineComputeSkin } from "./batch/WebGPUSpineComputeSkin";


export class BakedSpine2DRenderer extends BakedSpineRenderer {
    
    /** @internal */
    protected _struct: IRenderStruct2D;

    /**
     * @en Create a new instance of SpineBaseRenderer.
     * @param struct The render struct.
     * @zh 创建 SpineBaseRenderer 的新实例。
     * @param struct 渲染结构。
     */
    constructor(struct: IRenderStruct2D) {
        super(struct.spriteShaderData);
        this._struct = struct;
    }

    change() {
        super.change();

        if (this.updater.currentData && this.updater.currentData.canInstance) {
            this._struct.renderType = BaseRender2DType.spineSimple;
            // this._shaderData.addDefine(SpineShaderInit.SPINE_GPU_INSTANCE);
        }else
            this._struct.renderType = BaseRender2DType.spine;
    }
    
    leave() {
        super.leave();
        this._struct.renderType = BaseRender2DType.spine;
    }
}

export class StandardSpine2DRenderer extends StandardSpineRenderer{
     /** @internal */
    protected _struct: IRenderStruct2D;

    normalUpdater: Spine2DNormalRenderUpdater;

    private _computeActive: boolean = false;
    private _computeNeedUpdate: boolean = false;
    private _computeLastFrame: number = -1;
    private _computeMultiData: MultiRenderData = null;
    private _computeMatVersion: number = -1;
    private _computeSubMeshes: IRenderGeometryElement[] = [];
    private _computeMaterials: Material[] = [];
    private _computeRecord: ComputeSpineRecord = null;

    /**
     * @en Create a new instance of SpineBaseRenderer.
     * @param struct The render struct.
     * @zh 创建 SpineBaseRenderer 的新实例。
     * @param struct 渲染结构。
     */
    constructor(struct: IRenderStruct2D) {
        super(struct.spriteShaderData);
        this._struct = struct;
    }

    change() {
        super.change();
        this._struct.renderType = BaseRender2DType.spinenormal;
        this._shaderData.addDefine(SpineShaderInit.SPINE_NORMAL_2D);
        let handle = this._struct.renderDataHandler as ISpineRenderDataHandle;
        handle.needUseMatrix = false;
        handle.renderMatrixVersion = -1;
    }

    leave() {
        this._computeActive = false;
        this._computeMultiData = null;
        this._computeLastFrame = -1;
        super.leave();
        this._struct.renderType = BaseRender2DType.spine;
        this._shaderData.removeDefine(SpineShaderInit.SPINE_NORMAL_2D);
        let handle = this._struct.renderDataHandler as ISpineRenderDataHandle;
        handle.needUseMatrix = true;
        handle.renderMatrixVersion = -1;
    }

    /** @internal Synchronize the final render matrix and optionally reproject existing views. */
    updateRenderMatrix(renderMatrix: Matrix, offset: Vector2, applyToViews: boolean): void {
        let matrix = this.normalUpdater.matrix;
        renderMatrix.copyTo(matrix);
        if (offset) {
            matrix.tx += matrix.a * offset.x + matrix.c * offset.y;
            matrix.ty += matrix.b * offset.x + matrix.d * offset.y;
        }
        (this._struct.renderDataHandler as ISpineRenderDataHandle).renderMatrixVersion = this._struct.getRenderMatrixVersion();
        if (applyToViews && !this._computeActive) {
            this.normalUpdater.applyRenderMatrixToViews();
        }
    }

    /**
     * @en Render the current animation with matrix transformation.
     * Overrides parent to set renderMatrix from struct before calling renderUpdate.
     * @param curTime The current time for rendering.
     * @param offsetX X axis offset.
     * @param offsetY Y axis offset.
     * @zh 使用矩阵变换渲染当前动画。
     * 重写父类方法，在调用 renderUpdate 前从 struct 设置 renderMatrix。
     * @param curTime 渲染的当前时间。
     * @param offsetX X轴偏移。
     * @param offsetY Y轴偏移。
     */
    render(curTime: number, offsetX: number = 0, offsetY: number = 0): void {
        let skinData = this.updater?.currentData;

        // Keep the final traversal matrix on the updater. The normal vertex
        // writer (or WebGPU compute skinner) reads this matrix directly.
        let handle = this._struct.renderDataHandler as ISpineRenderDataHandle;
        let matrixVersion = this._struct.getRenderMatrixVersion();
        if (matrixVersion < 0 || handle.renderMatrixVersion !== matrixVersion) {
            this.updateRenderMatrix(this._struct.renderMatrix, handle.offset, false);
        }

        // WebGPU-only compute-shader Spine skinning fast path:
        // skips CPU computeWorldVertices + SpineWholeBuffer rebuild completely.
        if (WebGPUSpineComputeSkin.canComputeSkin(this.updater)) {
            const resolved = WebGPUSpineComputeSkin.resolveFrameData(this.updater, curTime, this._computeLastFrame);
            if (resolved) {
                const srcMesh = WebGPUSpineComputeSkin.getOrUploadSrcMesh(skinData.vb);
                if (srcMesh) {
                    const { frame, frameData } = resolved;
                    this._computeLastFrame = frame;
                    const mulit = frameData.mulitRenderData;
                    let rec = this._computeRecord;
                    if (!rec) {
                        rec = {
                            srcMesh,
                            vb: skinData.vb,
                            ib: frameData.ib,
                            mulitRenderData: mulit,
                            skeleton: this._skeleton,
                            matrix: this.normalUpdater.matrix,
                            offsetX,
                            offsetY,
                            scheduledGen: -1,
                            scheduledDstVertOff: 0,
                        };
                        this._computeRecord = rec;
                    } else {
                        rec.srcMesh = srcMesh;
                        rec.vb = skinData.vb;
                        rec.ib = frameData.ib;
                        rec.mulitRenderData = mulit;
                        rec.skeleton = this._skeleton;
                        rec.matrix = this.normalUpdater.matrix;
                        rec.offsetX = offsetX;
                        rec.offsetY = offsetY;
                    }

                    const matVer = this.updater.materialCacheVersion;
                    if (!this._computeActive || this._computeMultiData !== mulit || this._computeMatVersion !== matVer) {
                        this._computeActive = true;
                        this._computeMultiData = mulit;
                        this._computeMatVersion = matVer;
                        const rds = mulit.renderData;
                        const n = rds.length;
                        this._computeMaterials.length = n;
                        for (let i = 0; i < n; i++) {
                            const rd = rds[i];
                            this._computeMaterials[i] = this.updater.owner._getMaterialByName(rd.textureName, rd.blendMode);
                            let geo = this._computeSubMeshes[i];
                            if (!geo) {
                                geo = LayaGL.renderDeviceFactory.createRenderGeometryElement(MeshTopology.Triangles, DrawType.DrawElement);
                                geo.indexFormat = IndexFormat.UInt16;
                                this._computeSubMeshes[i] = geo;
                            }
                            WebGPUSpineComputeSkin.registerTag(geo, rec, i);
                        }
                        this._computeSubMeshes.length = n;
                        this._computeNeedUpdate = true;
                    }
                    return;
                }
            }
        }

        if (this._computeActive) {
            this._computeActive = false;
            this._computeMultiData = null;
            this._computeLastFrame = -1;
            this.normalUpdater.needUpdate = true;
        }

        if (skinData && !this.updater.owner._hasExternalSkin
            && (skinData.hasRenderCache || this.normalUpdater.autoCacheEnabled)) {
            let cache = skinData.renderCache[this.updater.cacheFrameIndex];
            // console.log(this.updater.cacheFrameIndex, "@@@Frame")
            if (cache) {
                this.normalUpdater.restoreFromCache(cache);
                return;
            }
        }
       
        this.normalUpdater.renderUpdate(curTime, this._skeleton, this.updater, -1, -1, offsetX, offsetY);
    }

    /**
     * @en Called after render to update render elements.
     * @param optimizeRender The BaseOptimizeRender instance.
     * @zh 渲染后调用，更新渲染元素。
     * @param optimizeRender BaseOptimizeRender 实例。
     */
    afterRender(optimizeRender: SpineOptimizeRender2D): void {
        if (this._computeActive) {
            if (this._computeNeedUpdate) {
                optimizeRender._updateRenderElements(this._computeSubMeshes, this._computeMaterials);
                this._computeNeedUpdate = false;
            }
            return;
        }
        if (this.normalUpdater.needUpdate) {
            optimizeRender._updateRenderElements(this.normalUpdater.subMeshes, this.normalUpdater.materials);
            this.normalUpdater.needUpdate = false;
        }
    }

    destroy(): void {
        this._computeActive = false;
        this._computeMultiData = null;
        for (let i = 0; i < this._computeSubMeshes.length; i++) {
            this._computeSubMeshes[i]?.destroy();
        }
        this._computeSubMeshes.length = 0;
        this._computeMaterials.length = 0;
        this._computeRecord = null;
        this._shaderData.removeDefine(SpineShaderInit.SPINE_NORMAL_2D);
        super.destroy();
    }
}


