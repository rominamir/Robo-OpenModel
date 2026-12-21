"""Independent SmolVLA repair transfer on the cube-to-tray task."""
import sys
import json
from pathlib import Path
from unittest.mock import patch
import gs1_transfer as editor
from gs1_blocks import ROOT, read, save, sha

D = ROOT/"artifacts/so101-edit"
ARMS = ["base","teacher","self","astra"]
SEEDS = list(range(3,9))


def init(folder):
    D.mkdir()
    results = [json.loads((folder/f"simsettle{i}.log").read_text().splitlines()[-1]) for i in range(3)]
    if [r["seed"] for r in results] != [0,1,2]:
        raise ValueError("development seeds")
    prompt = f"""Edit a real pretrained SmolVLA for an SO101 arm putting a cube on a tray in MuJoCo. It observes two RGB views and joints and predicts 50 actions per chunk by 10 flow steps. The following fixed placement trials use different policy noise. Cube starts at (0.35,0.20,0.03) m and tray center xy is (0.10,0.35). Success requires the whole cube released and supported inside the tray throughout the last 30 control ticks of 750. Post-trial hold is diagnostic only.
{json.dumps(results)}
Choose six gains on the first six rows of model.action_out_proj.weight, the flow velocity readout, in order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper. These modify weights inside every flow step, not direct commands. Bias is unchanged. 1 leaves a row intact. Small changes may disrupt grasp or retention. Maximize strict success on fresh placements with both centers jittered up to 2.5 cm in x and y. Output ONLY a JSON array of six gains between 0.9 and 1.1 inclusive. No tools or explanation."""
    save(D/"prompt.json",dict(prompt=prompt,arms=ARMS,seeds=SEEDS,development=results,
        script=sha(Path(__file__)),rollout=sha(ROOT/"scripts/so101_rollout.py"),
        rule="one program, invalid excluded, primary strict at step 750, no selection"))



if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "init":
        init(Path(sys.argv[2]))
    else:
        original = editor.parse
        def bounded(raw,outer=False):
            x = original(raw)
            return x if x and all(.9 <= v <= 1.1 for v in x) else None
        with patch.object(editor,"D",D), patch.object(editor,"ARMS",ARMS), patch.object(editor,"parse",bounded):
            {"qwen":editor.qwen,"astra":editor.astra}[cmd]()
