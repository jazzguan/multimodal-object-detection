"""Source-pixel crop geometry shared by CP15 training and inference."""


def crop_grid(size, overlap, center=True):
    if not 0 <= overlap < 1:
        raise ValueError("Tile overlap must be in [0, 1)")
    w, h = size
    tw, th = [max(1, round(length / (2 - overlap))) for length in size]
    origins = [(x, y) for y in (0, h-th) for x in (0, w-tw)]
    if center:
        origins.append(((w-tw)//2, (h-th)//2))
    return [(x, y, x+tw, y+th) for x, y in origins]


def visible_labels(boxes, size, region, min_vis):
    w, h = size
    left, top, right, bottom = region
    tw, th = right-left, bottom-top
    kept = []
    for cls, x, y, bw, bh in boxes:
        x1 = max(left, (x-bw/2)*w)
        y1 = max(top, (y-bh/2)*h)
        x2 = min(right, (x+bw/2)*w)
        y2 = min(bottom, (y+bh/2)*h)
        dw, dh = x2-x1, y2-y1
        if min(dw, dh) >= 4 and dw*dh >= min_vis*bw*w*bh*h:
            kept.append([cls, ((x1+x2)/2-left)/tw, ((y1+y2)/2-top)/th, dw/tw, dh/th])
    return kept


def project_small(boxes, size, region):
    """Drop interior-edge fragments and proposals above 96x96 source-pixel area."""
    w, h = size
    l, t, r, b = region
    tw, th = r-l, b-t
    out = []
    for cls, x, y, bw, bh, score in boxes:
        if bw*tw*bh*th > 96**2:
            continue
        if ((l and x-bw/2 <= .001) or (t and y-bh/2 <= .001) or
                (r<w and x+bw/2 >= .999) or (b<h and y+bh/2 >= .999)):
            continue
        out.append([cls, (l+x*tw)/w, (t+y*th)/h, bw*tw/w, bh*th/h, score])
    return out
