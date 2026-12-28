"""Reference-conditioned Qwen grounding from RGB only; no simulator inputs."""
import base64
import io
import json
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from PIL import ImageDraw


VERSION = "rgb_reference_highres_v3"
PRODUCTS = {"nivea": "Nivea Body Milk bottle", "stars": "Nestle Honey Stars cereal box",
            "nestle": "Nestle Fitness Chocolate Cereals box", "slam": "SLAM luncheon meat can"}
SUPPORTED_PRODUCTS = {**PRODUCTS, "fanta": "Fanta Sabor Naranja 2L bottle"}


def image_url(rgb):
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def validate_box(box):
    value = np.asarray(box, dtype=float)
    if value.shape != (4,) or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1000):
        raise ValueError("Invalid normalized box")
    if np.any(value[2:] <= value[:2]):
        raise ValueError("Degenerate normalized box")
    return value.tolist()


class ReferenceGrounder:
    def __init__(self, base_url="http://127.0.0.1:18001/v1", model="Qwen3-VL-4B-Instruct"):
        self.base_url, self.model = base_url.rstrip("/"), model

    def request(self, content):
        payload = {"model": self.model, "temperature": 0, "max_completion_tokens": 768,
                   "messages": [{"role": "user", "content": content}]}
        request = Request(self.base_url + "/chat/completions", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as stream:
            result = json.load(stream)
        response = result["choices"][0]["message"]["content"]
        import json_repair
        parsed = json_repair.loads(response)
        if not isinstance(parsed, dict):
            raise ValueError("Planner did not return an object")
        return parsed

    def locate(self, rgb, product, reference):
        content = [
            {"type": "text", "text": f"The required retail product is {product}. Image 1 is a catalog reference cropped from a TRAINING image. Match its package color, shape, and label, not its background. Do not substitute another product. Image 2 is the CURRENT camera view. Locate one visible matching product in IMAGE 2 ONLY. Prefer a front instance that is not occluded by the robot. Return a tight box around a SINGLE instance, not a row. Coordinates must be normalized [0,1000] relative to the ENTIRE second image. Return JSON only: {{\"visible\": true, \"bbox_2d\": [x1,y1,x2,y2], \"description\": \"package appearance\"}}. If absent, return {{\"visible\": false, \"bbox_2d\": null}}. Image 1 (reference):"},
            {"type": "image_url", "image_url": {"url": image_url(reference)}},
            {"type": "text", "text": "Image 2 (CURRENT view; box coordinates refer to THIS image):"},
            {"type": "image_url", "image_url": {"url": image_url(rgb)}},
        ]
        result = self.request(content)
        if result.get("visible") is False or result.get("bbox_2d") is None:
            raise ValueError("Exact product not identified")
        result["bbox_2d"] = validate_box(result["bbox_2d"])
        result["version"] = VERSION
        return result

    def locate_candidates(self, rgb, product, reference, templates, gripper_pixel=None):
        from reference_candidates import propose, foreground_points
        candidates = propose(rgb, templates)
        if not candidates:
            raise ValueError("No RGB catalog-match candidate")
        if gripper_pixel is not None:
            point = np.asarray(gripper_pixel, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("Invalid calibrated gripper projection")
            for candidate in candidates:
                box = np.asarray(candidate["bbox"])
                nearest = np.maximum(box[:2], np.minimum(point, box[2:]))
                candidate["gripper_distance_px"] = float(np.linalg.norm(nearest-point))
                candidate["rank_score"] = candidate["gripper_distance_px"] + candidate["rgb_distance"]*rgb.shape[1]*0.5
            candidates.sort(key=lambda row:row["rank_score"])
            candidates=candidates[:4]
            x1,y1,x2,y2=candidates[0]["bbox"]
            crop=Image.fromarray(rgb[y1:y2,x1:x2])
            crop=crop.resize((max(1,round(crop.width*384/crop.height)),384))
            result=self.request([
                {"type":"text","text":f"Verify retail product identity. The required product is {product}. Image 1 is its training catalog reference. Image 2 is a candidate crop automatically retrieved from the current RGB image. Are these the SAME product SKU? Compare package color, shape, label layout and graphics, not background. Partial robot occlusion is possible. Return JSON only: {{\"match\":true,\"description\":\"visual evidence\"}} or {{\"match\":false,\"description\":\"mismatch\"}}. Do not select another object. Image 1 reference:"},
                {"type":"image_url","image_url":{"url":image_url(reference)}},
                {"type":"text","text":"Image 2 candidate crop:"},
                {"type":"image_url","image_url":{"url":image_url(np.asarray(crop))}},
            ])
            if result.get("match") is not True:
                raise ValueError("Qwen rejected the RGB candidate SKU")
            h,w=rgb.shape[:2]
            result.update(visible=True,candidate_id=1,bbox_2d=(np.asarray([x1,y1,x2,y2])*1000/[w,h,w,h]).tolist(),
                          version=VERSION,strategy="rgb_catalog_candidates_robot_kinematics_qwen_verify",
                          candidates=candidates,
                          foreground_points=foreground_points(templates[candidates[0]["template_index"]],candidates[0]["bbox"]))
            return result
        canvas = Image.fromarray(rgb.copy())
        draw = ImageDraw.Draw(canvas)
        gallery = Image.new("RGB", (4 * 160, ((len(candidates)+3)//4) * 200), "white")
        gd = ImageDraw.Draw(gallery)
        for index, candidate in enumerate(candidates):
            x1,y1,x2,y2 = candidate["bbox"]
            draw.rectangle((x1,y1,x2,y2), outline="yellow", width=2)
            draw.rectangle((x1,y1-15,x1+24,y1), fill="black")
            draw.text((x1+2,y1-14), str(index+1), fill="yellow")
            crop = Image.fromarray(rgb[y1:y2,x1:x2])
            crop.thumbnail((144,168))
            x,y=(index%4)*160,(index//4)*200
            gallery.paste(crop,(x+8,y+24));gd.text((x+8,y+6),f"ID {index+1}",fill="black")
        result = self.request([
            {"type":"text","text":f"Match the EXACT retail package {product}. Image 1 is the training catalog reference. Image 2 is the current scene with numbered RGB candidate boxes. Image 3 enlarges those same numbered crops. Select ONLY a candidate visually matching the reference packaging. Ignore background and robot. Among matching duplicate products, select the front instance immediately next to the robot gripper fingertips: the robot has already approached the intended grasp location. Do not select a faraway duplicate or a group. " + ("Candidate ID1 was ranked closest using robot forward kinematics and camera calibration. Verify ID1 ONLY: return visible true and candidate_id 1 if its package matches the reference, otherwise visible false. Do not replace it with another duplicate. " if gripper_pixel is not None else "") + "Return JSON only: {\"visible\":true,\"candidate_id\":integer,\"description\":\"visual matching evidence\"}; if no exact match return {\"visible\":false,\"candidate_id\":null}. Image 1 reference:"},
            {"type":"image_url","image_url":{"url":image_url(reference)}},
            {"type":"text","text":"Image 2 current scene:"},
            {"type":"image_url","image_url":{"url":image_url(np.asarray(canvas))}},
            {"type":"text","text":"Image 3 numbered crop gallery:"},
            {"type":"image_url","image_url":{"url":image_url(np.asarray(gallery))}},
        ])
        identity = result.get("candidate_id")
        if result.get("visible") is False or isinstance(identity,bool) or not isinstance(identity,int) or not 1 <= identity <= len(candidates):
            raise ValueError("Qwen did not verify an RGB candidate")
        if gripper_pixel is not None and identity != 1:
            raise ValueError("Qwen selected a different duplicate instead of verifying the approached instance")
        box = candidates[identity-1]["bbox"]
        h,w=rgb.shape[:2]
        result.update(bbox_2d=(np.asarray(box)*1000/[w,h,w,h]).tolist(),
                      version=VERSION, strategy="rgb_catalog_candidates_qwen_verify",
                      candidates=candidates)
        return result
