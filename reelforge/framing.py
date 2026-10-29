"""Where the subject is, so a vertical crop keeps it: Apple Vision faces → people → saliency."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("reelforge")


def subject_x(image: Path) -> float | None:
    """Horizontal centre (0 = left, 1 = right) of the subject in *image*, or None.

    Area-weighted centre of faces if any, else of people, else of salient objects (objectness
    saliency, which hugs objects; attention saliency is centre-biased).
    None when nothing stands out, or when Apple Vision isn't available (non-macOS).
    """
    try:
        import Vision
        from Foundation import NSURL
    except ImportError:
        return None

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
        NSURL.fileURLWithPath_(str(image)), None)
    faces = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    people = Vision.VNDetectHumanRectanglesRequest.alloc().init()
    salient = Vision.VNGenerateObjectnessBasedSaliencyImageRequest.alloc().init()
    ok, err = handler.performRequests_error_([faces, people, salient], None)
    if not ok:
        log.debug("Vision failed on %s: %s", image.name, err)
        return None

    def centre(rects: list) -> float | None:  # type: ignore[type-arg]
        weights = [r.size.width * r.size.height for r in rects]
        if not rects or sum(weights) == 0:
            return None
        return float(sum((r.origin.x + r.size.width / 2) * w
                         for r, w in zip(rects, weights, strict=True)) / sum(weights))

    for req in (faces, people):
        if (x := centre([o.boundingBox() for o in (req.results() or [])])) is not None:
            return x
    for obs in salient.results() or []:
        if (x := centre([o.boundingBox() for o in (obs.salientObjects() or [])])) is not None:
            return x
    return None
