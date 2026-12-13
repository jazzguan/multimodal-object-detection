from concurrent.futures import ProcessPoolExecutor
import sys
from cp16a_nested import aggregate,MODES
def evaluate(task):
    family,mode=task
    return aggregate(family!="nested",family!="nested",family=="pruned",mode,family=="pooled")
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as workers:
        list(workers.map(evaluate,[(family,mode) for family in sys.argv[1:] for mode in MODES]))
