import json
import unittest
from prepare_data import split_episodes
from grounding_contract import grounding_prompt, parse_grounding
from train_qwen import box_iou, messages


class ContractTests(unittest.TestCase):
    def test_episode_split(self):
        for item, n in [('fanta',50), ('nivea',25), ('stars',25), ('nestle',25), ('slam',25)]:
            entries = [dict(seed=i) for i in range(n)]
            a = split_episodes(entries, item)
            b = split_episodes(list(reversed(entries)), item)
            self.assertEqual({e['seed']:s for e,s in a}, {e['seed']:s for e,s in b})
            self.assertEqual(sum(s=='dev' for e,s in a), n//5)

    def test_no_label_in_prompt(self):
        row = dict(product='bottle', gripper_xy1000=[50,60], reference='ref.png', image='rgb.png',
                   bbox_2d=[100,200,300,400], point_2d=[150,250])
        user = messages(row,False)
        self.assertEqual(len(user),1)
        self.assertNotIn('[100, 200, 300, 400]',json.dumps(user))
        self.assertNotIn('seed',grounding_prompt('bottle',[50,60]))
        self.assertIn('bbox_2d',messages(row,True)[1]['content'])

    def test_output_contract(self):
        self.assertFalse(parse_grounding('{"visible":false}')['visible'])
        valid = dict(visible=True,bbox_2d=[100,200,300,400],point_2d=[150,250])
        self.assertTrue(parse_grounding(json.dumps(valid))['visible'])
        for box,point in [([300,200,100,400],[150,250]),([0,0,1001,200],[150,100]),([0,0,100,100],[200,50])]:
            with self.assertRaises(ValueError):
                parse_grounding(json.dumps(dict(visible=True,bbox_2d=box,point_2d=point)))

    def test_iou(self):
        self.assertEqual(box_iou([0,0,10,10],[0,0,10,10]),1)
        self.assertEqual(box_iou([0,0,10,10],[10,0,20,10]),0)


if __name__ == '__main__':
    unittest.main()
