from fastapi import APIRouter

from app.core.service import service
from app.schemas.requests import ForwardRequest, TextRequest

router = APIRouter()


@router.post("/forward")
def forward(req: ForwardRequest):
    return service.forward(
        text=req.text,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        head_masks=req.head_masks,
    )


@router.post("/attention")
def attention(req: TextRequest):
    return service.attention(text=req.text, head_masks=req.head_masks)


@router.post("/logits")
def logits(req: TextRequest):
    return service.logits(text=req.text)


@router.post("/activations")
def activations(req: TextRequest):
    return service.activations(text=req.text, head_masks=req.head_masks)


@router.post("/compare")
def compare(req: TextRequest):
    return service.compare_models(text=req.text)
