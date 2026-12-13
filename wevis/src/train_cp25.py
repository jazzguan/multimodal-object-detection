"""CP25 uses CP22's optimizer, schedule, checkpoint and fixed diagnostics."""
import train_cp22 as loop
from cp23_verifier import PRETRAINED_SHA

if __name__=='__main__':
    args=loop.parse()
    if args.side!=192 or not args.name.startswith('dino-edge-'):
        raise ValueError('Provide --side 192 and --name dino-edge-...')
    args.architecture='precise25'
    args.encoder_sha=PRETRAINED_SHA
    if args.smoke:loop.smoke(args)
    else:loop.train(args)
