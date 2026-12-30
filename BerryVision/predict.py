"""Print JSON for an archived held-out frame or a new single-fruit crop."""
import argparse, json, base64
from pathlib import Path
import server
from engine import GRADES
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image',type=Path,help='A JPEG, PNG or WebP containing one cropped fruit')
    group.add_argument('--frame',type=int,help='1-based archived frame (1..1415)')
    parser.add_argument('--hour',type=float,help='Elapsed hours since first capture, if comparable')
    args=parser.parse_args()
    if args.image:
        payload={'boxes':[[0,0,1,1]],'photo':base64.b64encode(args.image.read_bytes()).decode(),'hour':args.hour}
        out=server.batch(payload)
    else:
        if args.hour is not None:parser.error('--hour only applies to new crops')
        if not 1<=args.frame<=1415:parser.error('Choose 1..1415')
        out=server.replay(args.frame-1)
    for n,row in enumerate(out['rows'],1):
        row.update(number=n,grade_name=GRADES[row['grade']])
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
