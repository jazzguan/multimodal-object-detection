"""Align native class-label token log probabilities to the boxes in each grounding group."""
import bisect
import math

from compare_vlm import REFERENCE, parse_wevis


def reference_scores(raw, tokens):
    pieces=[]
    offsets=[0]
    for token in tokens:
        # The class names and grounding syntax are ASCII, so the server's bytes
        # avoid pre-tokenizer space markers in display strings.
        piece=bytes(token["bytes"]) if token.get("bytes") else token["token"].encode("utf8")
        pieces.append(piece)
        offsets.append(offsets[-1]+len(piece))
    start=b"".join(pieces).find(raw.encode("utf8"))
    result=[]
    for m in REFERENCE.finditer(raw):
        count=len(parse_wevis(m[0],[])[0])
        score=None
        if start>=0:
            left=start+len(raw[:m.start(1)].encode("utf8"))
            right=left+len(m[1].encode("utf8"))
            first=bisect.bisect_right(offsets,left)-1
            last=bisect.bisect_left(offsets,right)
            logps=[t["logprob"] for t in tokens[first:last]]
            if logps and all(math.isfinite(lp) for lp in logps):
                score=math.exp(min(0,sum(logps)/len(logps)))
        result.extend([score]*count)
    return result
