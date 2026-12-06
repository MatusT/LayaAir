import { LayaGL } from "../../../../RenderDriver/layagl/LayaGL";
import { IRenderElement2D } from "../../../../RenderDriver/DriverDesign/2DRenderPass/IRenderElement2D";
import { IRenderGeometryElement } from "../../../../RenderDriver/DriverDesign/RenderDevice/IRenderGeometryElement";
import { IBatch2DProvider } from "../../../../RenderDriver/RenderModuleData/WebModuleData/2D/BatchManager";
import { FastSinglelist } from "../../../../utils/SingletonList";
import { IPool, Pool } from "../../../../utils/Pool";
import { BufferUsage } from "../../../../RenderEngine/RenderEnum/BufferTargetType";
import { DrawType } from "../../../../RenderEngine/RenderEnum/DrawType";
import { MeshTopology } from "../../../../RenderEngine/RenderEnum/RenderPologyMode";
import { IndexFormat } from "../../../../RenderEngine/RenderEnum/IndexFormat";
import { IVertexBuffer } from "../../../../RenderDriver/DriverDesign/RenderDevice/IVertexBuffer";
import { IIndexBuffer } from "../../../../RenderDriver/DriverDesign/RenderDevice/IIndexBuffer";
import { IBufferState } from "../../../../RenderDriver/DriverDesign/RenderDevice/IBufferState";
import { BaseRenderNode2D } from "../../../../NodeRender2D/BaseRenderNode2D";
import { VertexTrail } from "../../trailCommon/RenderFeatureComman/Trail/VertexTrail";
import { TrailShaderCommon } from "../../trailCommon/RenderFeatureComman/Trail/TrailShaderCommon";
import type { TrailGeometry } from "../../trailCommon/RenderFeatureComman/Trail/TrailGeometry";

/**
 * @en Batch provider that merges contiguous Trail2D render elements (same shader,
 * material and texture) into a single indexed draw by copying their vertex
 * slices into one shared dynamic arena (VB1/VB2 + IB). Triangle strips are
 * converted to triangle lists in the shared index buffer.
 *
 * In the ZhaoYun waves 30-35 benchmark 27-65 Trail2D elements (one draw each,
 * each with its own vertex buffer) appeared per frame at z=31900; merging them
 * removes ~26-64 draw calls per frame on WebGPU where each draw costs a
 * setVB/draw/encoder round-trip.
 * @zh 将连续且兼容的 Trail2D 渲染元素（相同 shader、材质、纹理）合并为一次
 * 索引绘制：把各拖尾的顶点数据拷贝到共享的动态 arena（VB1/VB2 + IB），
 * 三角形条带在共享索引缓冲中转换为三角形列表。
 */
export class Trail2DBatch implements IBatch2DProvider {
    /** geometry element -> owning TrailGeometry */
    private static readonly _geoMap: WeakMap<IRenderGeometryElement, TrailGeometry> = new WeakMap();

    static registerGeometry(geoElement: IRenderGeometryElement, trail: TrailGeometry): void {
        (geoElement as any)._trail2D = true;
        Trail2DBatch._geoMap.set(geoElement, trail);
    }

    private static readonly MAX_VERTICES = 65535; // Uint16 index limit
    private static readonly GROW_VERTS = 16384;

    // shared arena buffers (created lazily per device)
    private static _vb1: IVertexBuffer = null;
    private static _vb2: IVertexBuffer = null;
    private static _ib: IIndexBuffer = null;
    private static _bufferState: IBufferState = null;
    private static _capVerts = 0;

    // CPU staging arrays
    private static _arenaV1: Float32Array = null;
    private static _arenaV2: Float32Array = null;
    private static _arenaI: Uint16Array = null;
    // Per-frame bump offsets so multiple merged runs never clobber each other at offset 0
    private static _frameVertOff = 0;
    private static _frameIdxOff = 0;

    private static readonly _pool: IPool<IRenderElement2D> = Pool.createPool2<IRenderElement2D>(
        () => {
            const element = LayaGL.render2DRenderPassFactory.createRenderElement2D();
            element.geometry = LayaGL.renderDeviceFactory.createRenderGeometryElement(MeshTopology.Triangles, DrawType.DrawElement);
            element.geometry.indexFormat = IndexFormat.UInt16;
            return element;
        },
        null,
        element => {
            element.geometry.clearRenderParams();
            element.geometry.bufferState = null;
            element.materialShaderData = null;
            element.value2DShaderData = null;
            element.globalShaderData = null;
            element.subShader = null;
            element.owner = null;
            element.stencilClipState = null;
        }
    );

    private _merged: IRenderElement2D[] = [];
    private _mergedCount = 0;

    private _ensureArena(capVerts: number): void {
        if (Trail2DBatch._capVerts >= capVerts && Trail2DBatch._vb1) return;
        const newCap = Math.max(capVerts, Trail2DBatch._capVerts + Trail2DBatch.GROW_VERTS);
        if (Trail2DBatch._vb1) {
            Trail2DBatch._vb1.destroy();
            Trail2DBatch._vb2.destroy();
            Trail2DBatch._ib.destroy();
            Trail2DBatch._bufferState.destroy();
        }
        const decl1 = VertexTrail.vertexDeclaration1;
        const decl2 = VertexTrail.vertexDeclaration2;
        const vb1 = LayaGL.renderDeviceFactory.createVertexBuffer(BufferUsage.Dynamic);
        vb1.vertexDeclaration = decl1;
        vb1.setDataLength(newCap * decl1.vertexStride);
        const vb2 = LayaGL.renderDeviceFactory.createVertexBuffer(BufferUsage.Dynamic);
        vb2.vertexDeclaration = decl2;
        vb2.setDataLength(newCap * decl2.vertexStride);
        const ib = LayaGL.renderDeviceFactory.createIndexBuffer(BufferUsage.Dynamic);
        ib.indexType = IndexFormat.UInt16;
        ib._setIndexDataLength(newCap * 3 * 2); // bytes (Uint16)
        const bs = LayaGL.renderDeviceFactory.createBufferState();
        bs.applyState([vb1, vb2], ib);
        Trail2DBatch._vb1 = vb1;
        Trail2DBatch._vb2 = vb2;
        Trail2DBatch._ib = ib;
        Trail2DBatch._bufferState = bs;
        Trail2DBatch._capVerts = newCap;
        Trail2DBatch._arenaV1 = new Float32Array(newCap * 8);  // 32B stride = 8 floats
        Trail2DBatch._arenaV2 = new Float32Array(newCap * 5);  // 20B stride = 5 floats
        Trail2DBatch._arenaI = new Uint16Array(newCap * 3);
    }

    private _compatible(head: IRenderElement2D, el: IRenderElement2D): boolean {
        if (el.subShader !== head.subShader) return false;
        if (el.materialShaderData !== head.materialShaderData) return false;
        if (el.stencilClipState !== head.stencilClipState) return false;
        if (el.renderStateIsBySprite !== head.renderStateIsBySprite) return false;
        const d1 = head.value2DShaderData;
        const d2 = el.value2DShaderData;
        if (!d1 || !d2) return d1 === d2;
        if (d1.getTexture(BaseRenderNode2D.BASERENDER2DTEXTURE) !== d2.getTexture(BaseRenderNode2D.BASERENDER2DTEXTURE)) return false;
        if (d1.getNumber(TrailShaderCommon.LIFETIME) !== d2.getNumber(TrailShaderCommon.LIFETIME)) return false;
        if (d1.getInt(TrailShaderCommon.WIDTHCURVEKEYLENGTH) !== d2.getInt(TrailShaderCommon.WIDTHCURVEKEYLENGTH)) return false;
        const c1 = d1.getColor(BaseRenderNode2D.BASERENDER2DCOLOR);
        const c2 = d2.getColor(BaseRenderNode2D.BASERENDER2DCOLOR);
        if (c1 && c2 && !c1.equal(c2)) return false;
        if (!!c1 !== !!c2) return false;
        return true;
    }

    batch(list: FastSinglelist<IRenderElement2D>, start: number, end: number, _allowReorder?: boolean): void {
        if (start > end) return;
        const elementArray = list.elements;
        let i = start;
        while (i <= end) {
            const el = elementArray[i];
            const geo = Trail2DBatch._geoMap.get(el.geometry);
            if (!geo) { list.add(el); i++; continue; }
            // gather contiguous compatible trail run [i..j]
            let j = i;
            while (j + 1 <= end) {
                const e2 = elementArray[j + 1];
                if (!Trail2DBatch._geoMap.get(e2.geometry)) break;
                if (!this._compatible(el, e2)) break;
                j++;
            }
            if (j === i) {
                if ((geo as any)._skipIndividualUpload) (geo as any)._flushIndividualUpload();
                list.add(el);
                i++;
                continue;
            }
            this._merge(list, elementArray, i, j);
            i = j + 1;
        }
    }

    private _merge(list: FastSinglelist<IRenderElement2D>, elementArray: IRenderElement2D[], start: number, end: number): void {
        // compute total vertices
        let totalVerts = 0;
        for (let i = start; i <= end; i++) {
            const g = Trail2DBatch._geoMap.get(elementArray[i].geometry) as any;
            totalVerts += Math.max(0, (g._endIndex - g._activeIndex) * 2);
        }
        if (totalVerts < 4) { // too small to render (strip needs >=3 verts); pass through
            for (let i = start; i <= end; i++) {
                const g = Trail2DBatch._geoMap.get(elementArray[i].geometry) as any;
                if (g && g._skipIndividualUpload) g._flushIndividualUpload();
                list.add(elementArray[i]);
            }
            return;
        }
        const needed = Trail2DBatch._frameVertOff + totalVerts;
        if (needed > Trail2DBatch.MAX_VERTICES) {
            for (let i = start; i <= end; i++) {
                const g = Trail2DBatch._geoMap.get(elementArray[i].geometry) as any;
                if (g && g._skipIndividualUpload) g._flushIndividualUpload();
                list.add(elementArray[i]);
            }
            return;
        }
        // Only grow when no prior merged batch in this frame references the current GPU buffers.
        if (needed > Trail2DBatch._capVerts) {
            if (Trail2DBatch._frameVertOff > 0) {
                for (let i = start; i <= end; i++) {
                    const g = Trail2DBatch._geoMap.get(elementArray[i].geometry) as any;
                    if (g && g._skipIndividualUpload) g._flushIndividualUpload();
                    list.add(elementArray[i]);
                }
                return;
            }
            this._ensureArena(needed);
        }

        const arenaV1 = Trail2DBatch._arenaV1;
        const arenaV2 = Trail2DBatch._arenaV2;
        const arenaI = Trail2DBatch._arenaI;
        const vStart = Trail2DBatch._frameVertOff;
        const iStart = Trail2DBatch._frameIdxOff;
        let vOff = vStart;
        let iOff = iStart;

        const first = elementArray[start];
        const headCurTime = first.value2DShaderData ? first.value2DShaderData.getNumber(TrailShaderCommon.CURTIME) : 0;

        for (let i = start; i <= end; i++) {
            const el = elementArray[i];
            const g = Trail2DBatch._geoMap.get(el.geometry) as any;
            const active = g._activeIndex, eidx = g._endIndex;
            const vCount = (eidx - active) * 2;
            if (vCount < 4) continue;
            const f1 = 8, f2 = 5;
            const srcOff1 = f1 * active * 2;
            const srcOff2 = f2 * active * 2;
            const dstOff1 = vOff * f1;
            const dstOff2 = vOff * f2;
            const srcV1: Float32Array = g._vertices1;
            const srcV2: Float32Array = g._vertices2;
            const elCurTime = el.value2DShaderData ? el.value2DShaderData.getNumber(TrailShaderCommon.CURTIME) : headCurTime;
            const timeShift = headCurTime - elCurTime;
            // Direct copy avoids subarray allocations; shift a_BirthTime (+6) so
            // (headCurTime - shiftedBirthTime) === (elCurTime - origBirthTime).
            for (let v = 0; v < vCount; v++) {
                const s1 = srcOff1 + v * 8;
                const d1 = dstOff1 + v * 8;
                arenaV1[d1] = srcV1[s1];
                arenaV1[d1 + 1] = srcV1[s1 + 1];
                arenaV1[d1 + 2] = srcV1[s1 + 2];
                arenaV1[d1 + 3] = srcV1[s1 + 3];
                arenaV1[d1 + 4] = srcV1[s1 + 4];
                arenaV1[d1 + 5] = srcV1[s1 + 5];
                arenaV1[d1 + 6] = srcV1[s1 + 6] + timeShift;
                arenaV1[d1 + 7] = srcV1[s1 + 7];
                const s2 = srcOff2 + v * 5;
                const d2 = dstOff2 + v * 5;
                arenaV2[d2] = srcV2[s2];
                arenaV2[d2 + 1] = srcV2[s2 + 1];
                arenaV2[d2 + 2] = srcV2[s2 + 2];
                arenaV2[d2 + 3] = srcV2[s2 + 3];
                arenaV2[d2 + 4] = srcV2[s2 + 4];
            }
            // strip -> triangle list
            for (let k = 0; k + 2 < vCount; k++) {
                if ((k & 1) === 0) {
                    arenaI[iOff++] = vOff + k;
                    arenaI[iOff++] = vOff + k + 1;
                    arenaI[iOff++] = vOff + k + 2;
                } else {
                    arenaI[iOff++] = vOff + k + 1;
                    arenaI[iOff++] = vOff + k;
                    arenaI[iOff++] = vOff + k + 2;
                }
            }
            vOff += vCount;
        }

        const usedVerts = vOff - vStart;
        const usedIndices = iOff - iStart;
        if (usedIndices === 0) {
            for (let i = start; i <= end; i++) list.add(elementArray[i]);
            return;
        }

        // Upload only this run's bump-allocated slice (usedIndices is always even -> 4-byte aligned).
        Trail2DBatch._vb1.setData(arenaV1.buffer, vStart * 32, vStart * 32, usedVerts * 32);
        Trail2DBatch._vb2.setData(arenaV2.buffer, vStart * 20, vStart * 20, usedVerts * 20);
        Trail2DBatch._ib.setData(arenaI.buffer, iStart * 2, iStart * 2, usedIndices * 2);
        Trail2DBatch._frameVertOff = vOff;
        Trail2DBatch._frameIdxOff = iOff;

        const batchElement = Trail2DBatch._pool.take();
        this._merged[this._mergedCount++] = batchElement;

        const geometry = batchElement.geometry;
        geometry.bufferState = Trail2DBatch._bufferState;
        geometry.setDrawElemenParams(usedIndices, iStart * 2);

        batchElement.subShader = first.subShader;
        batchElement.materialShaderData = first.materialShaderData;
        batchElement.value2DShaderData = first.value2DShaderData;
        batchElement.globalShaderData = first.globalShaderData;
        batchElement.renderStateIsBySprite = first.renderStateIsBySprite;
        batchElement.nodeCommonMap = first.nodeCommonMap;
        batchElement.owner = first.owner;
        batchElement.stencilClipState = first.stencilClipState;

        list.add(batchElement);
    }

    reset(): void {
        for (let i = 0; i < this._mergedCount; i++) {
            Trail2DBatch._pool.recover(this._merged[i]);
        }
        this._mergedCount = 0;
        Trail2DBatch._frameVertOff = 0;
        Trail2DBatch._frameIdxOff = 0;
    }

    clearRenderElementCache(): boolean {
        return true;
    }

    destroy(): void {
        this.reset();
        if (Trail2DBatch._vb1) {
            Trail2DBatch._vb1.destroy();
            Trail2DBatch._vb2.destroy();
            Trail2DBatch._ib.destroy();
            Trail2DBatch._bufferState.destroy();
            Trail2DBatch._vb1 = null;
            Trail2DBatch._vb2 = null;
            Trail2DBatch._ib = null;
            Trail2DBatch._bufferState = null;
            Trail2DBatch._capVerts = 0;
        }
    }
}
