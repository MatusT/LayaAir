import { ClassUtils } from "../../utils/ClassUtils";
import { Trail2DRender } from "./Trail2DRender";
import { Trail2DBatch } from "./batch/Trail2DBatch";
import { BatchManager } from "../../RenderDriver/RenderModuleData/WebModuleData/2D/BatchManager";
import { BaseRender2DType } from "../../display/SpriteConst";
let c = ClassUtils.regClass;

c("Trail2DRender", Trail2DRender);
// Register trail batching for baseRenderNode elements (non-trail elements pass through).
if (!BatchManager.registry[BaseRender2DType.baseRenderNode]) {
    BatchManager.registerProvider(BaseRender2DType.baseRenderNode, Trail2DBatch);
}
