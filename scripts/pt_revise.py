"""One Astra response per development case, conditional on first editor and robot outcomes."""
import sys
from pt_fit import *


def counterfactuals(prog):
    try:
        compile_patch(dict(np.load(ACTOR)),prog)
    except ValueError:
        return {}
    options={'flip':flip(prog)}
    for i,op in enumerate(prog):
        options['drop'+str(i)]=prog[:i]+prog[i+1:]
        if op[0]=='scale':
            alt=[list(x) for x in prog]
            alt[i][-1]*=-1
            options['reverse'+str(i)]=alt
    return options


def run(d):
    prompts=read(d/'development.json')['prompts']
    base,first,review=[evidence(scores(d,n)) for n in ('baseline','demo','review')]
    programs={}
    for k in DEV:
        msg=prompts[k]+'\nYou taught Qwen a first round. Here are its results and your own program trials [target,source] out of 6. '+compact(dict(before=base[k],demonstration=first[k],after=review[k],accepted=k in read(d/'examples1.json')))+'. Revise your teaching demonstration from the original policy. Seek at least 5 shifted successes with no loss of source success. Simplify away redundant operations. A useful training program must outperform a mutation or single instruction removal. Respond with only the complete JSON program.'
        ops=astra(msg,d/'calls'/(k+'-revision.json'))
        programs[k]=dict(original=[],revision=ops,**counterfactuals(ops))
        print(k,ops,flush=True)
    result=batch(d,'revision',programs)
    print(evidence(result))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
