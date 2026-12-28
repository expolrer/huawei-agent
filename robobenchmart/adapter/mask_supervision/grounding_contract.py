"""Identical observable grounding prompt for supervision and future deployment."""
import json


def grounding_prompt(product, gripper_xy1000):
    x, y = (round(float(v), 1) for v in gripper_xy1000)
    return (f'The required retail product is {product}. Image 1 is a training catalog reference. '
            'Image 2 is the CURRENT head camera image. The robot has approached its intended '
            f'grasp location. Its calibrated gripper projection in image 2 is [{x}, {y}] on a '
            '0-1000 grid. Select the SINGLE matching product at the approached gripper location, '
            'not an adjacent identical package or a whole row. Use package appearance and spatial '
            'relation to the gripper. If the intended instance cannot be distinguished, abstain. '
            'Return JSON only: {"visible":true,"bbox_2d":[x1,y1,x2,y2],'
            '"point_2d":[x,y]}; box and interior point use 0-1000 coordinates relative to the '
            'ENTIRE second image. On ambiguity or invisibility return '
            '{"visible":false,"bbox_2d":null,"point_2d":null}.')


def parse_grounding(text):
    value = json.loads(text)
    if not isinstance(value, dict) or type(value.get('visible')) is not bool:
        raise ValueError('Grounding response must be an object with a boolean visible field')
    if value.get('visible') is not True:
        return dict(visible=False, bbox_2d=None, point_2d=None)
    import math
    b, p = value['bbox_2d'], value['point_2d']
    if (not isinstance(b, list) or not isinstance(p, list) or len(b) != 4 or len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float))
            or not math.isfinite(v) or not 0 <= v <= 1000 for v in b + p)
            or not b[0] < b[2] or not b[1] < b[3]
            or not b[0] <= p[0] <= b[2] or not b[1] <= p[1] <= b[3]):
        raise ValueError('Invalid normalized grounding output')
    return dict(visible=True, bbox_2d=b, point_2d=p)
