"""Paired HuggingFaceVLA SmolVLA inference in the LeRobot LIBERO environment."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REV = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
MODEL = Path.home()/".cache/huggingface/hub/models--HuggingFaceVLA--smolvla_libero/snapshots"/REV
PINS = {
    "config.json":"e346a63094732ea28e05b08302a218306cf6541960b663a3cb4b6948e4efe6e0",
    "model.safetensors":"71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f",
    "policy_postprocessor.json":"ad2d22405cb63be4932c4a4d9a69bc9953df02a01235c5f420b679dbe6bfe7c5",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors":"7008ba73c73887e5a7e631d478de9563ec5a0c51b7f0327f2530d7326c4b039e",
    "policy_preprocessor.json":"29267ff4423fcce93bbd76ad0f386905f9de5d267ca13379a5795a514a81b7a9",
    "policy_preprocessor_step_5_normalizer_processor.safetensors":"7008ba73c73887e5a7e631d478de9563ec5a0c51b7f0327f2530d7326c4b039e",
}
VARIANT = os.getenv("LIBPATCH_MODEL","hf")
if VARIANT == "lerobot":
    REV = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
    MODEL = Path.home()/".cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots"/REV
    PINS = {'config.json': '44ad85cc2dd848a2bfa57fbc827bf28947dd0b9fe77f2676ff69c688bc259084',
 'model.safetensors': '9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8',
 'policy_postprocessor.json': '3b51f092c70c710ce0213ee1b63bf51b4878ec67828dd2d67daf9ef51081a41a',
 'policy_postprocessor_step_0_unnormalizer_processor.safetensors': 'b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9',
 'policy_preprocessor.json': '7beef33479fc22c9a45670154b3c7b909fb6d51dac3cd6db6f23376638b4ac11',
 'policy_preprocessor_step_5_normalizer_processor.safetensors': 'b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9'}
elif VARIANT != "hf":
    raise ValueError(VARIANT)
os.environ.update(LIBERO_CONFIG_PATH=str(ROOT/"data/alter/sim/libero/config"),
                  HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                  MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl")
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.env_processor import LiberoProcessorStep
from lerobot.envs.libero import LiberoEnv, _get_suite, TASK_SUITE_MAX_STEPS


def load():
    for name,expected in PINS.items():
        with (MODEL/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(name)
    cfg=json.loads((MODEL/"config.json").read_text())
    cfg.update(n_action_steps=10,num_steps=1,device="cuda",load_vlm_weights=False)
    with TemporaryDirectory() as folder:
        (Path(folder)/"config.json").write_text(json.dumps(cfg))
        config=PreTrainedConfig.from_pretrained(folder,local_files_only=True)
    policy=SmolVLAPolicy.from_pretrained(str(MODEL),config=config,local_files_only=True)
    pre,post=make_pre_post_processors(config,pretrained_path=str(MODEL))
    return policy.eval(),pre,post


def process(obs,task):
    batch={"observation.images."+k:torch.from_numpy(v).permute(2,0,1).float()[None]/255
           for k,v in obs["pixels"].items()}
    batch["observation.robot_state"]={k:{item:torch.tensor(vec)[None] for item,vec in sub.items()}
                                      for k,sub in obs["robot_state"].items() if k in ("gripper","eef")}
    return dict(LiberoProcessorStep().observation(batch),task=[task])


@torch.inference_mode()
def run(p,pre,post,suite,task,index,seed):
    suite="libero_"+suite.removeprefix("libero_")
    env=LiberoEnv(_get_suite(suite),task,suite,obs_type="pixels_agent_pos",episode_index=index)
    try:
        if not 0<=index<len(env._init_states):
            raise ValueError("invalid LIBERO start")
        obs,_=env.reset(seed=seed)
        p.reset()
        torch.manual_seed(seed)
        actions=[]
        positions=[]
        apertures=[]
        for step in range(TASK_SUITE_MAX_STEPS[suite]):
            if step%10==0:
                batch=process(obs,env.task_description)
                if step==0:
                    initial=hashlib.sha256(b"".join(batch[k].numpy().tobytes() for k in sorted(batch) if k!="task")).hexdigest()
                chunk=post(p.predict_action_chunk(pre(batch))[0]).cpu().numpy()
                if chunk.shape!=(50,7) or not np.isfinite(chunk).all():
                    raise ValueError(chunk.shape)
            action=np.clip(chunk[step%10],-1,1)
            actions.append(action.copy())
            obs,_,done,truncated,info=env.step(action)
            positions.append(obs["robot_state"]["eef"]["pos"].copy())
            apertures.append(abs(np.diff(obs["robot_state"]["gripper"]["qpos"])[0]))
            if done or truncated:
                break
        a=np.array(actions)
        return dict(suite=suite,task=task,index=index,seed=seed,instruction=env.task_description,
                    success=bool(info["is_success"]),steps=len(a),initial_sha256=initial,
                    actions_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                    jitter=float(np.abs(np.diff(a,n=2,axis=0)).mean()) if len(a)>2 else 0.,
                    travel_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),
                    min_aperture_m=float(min(apertures)),close_fraction=float((a[:,6]>0).mean()),
                    grip_switches=int(np.count_nonzero(np.diff(a[:,6]>0))))
    finally:
        env.close()


if __name__=="__main__":
    policy=load()
    for suite in ("goal","object","spatial"):
        print(json.dumps(run(*policy,suite,0,0,42)),flush=True)
