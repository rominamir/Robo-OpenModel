import unittest
from scripts.hf_grasp import check, SOURCES


class Grasp(unittest.TestCase):
    def test_separate_alternative(self):
        cfg = dict(type='smolvla',input_features={'observation.state':dict(shape=[6])},
                   output_features={'action':dict(shape=[6])},chunk_size=50,num_steps=10)
        train = dict(steps=20000,dataset=dict(repo_id=SOURCES['dataset'][0]))
        info = dict(robot_type='so101_mujoco',total_episodes=54)
        self.assertFalse(check(cfg,train,info)['paper_checkpoint'])
        for change in [dict(output_features={'action':dict(shape=[7])}),
                       dict(chunk_size=8),dict(num_steps=5)]:
            with self.assertRaises(ValueError):
                check(dict(cfg,**change),train,info)
