"""Atomic-task grounding that cannot silently drop the requested SKU."""
import json


class StrictSkuPlanner:
    def __init__(self, planner, task_prompt):
        self.planner = planner
        self.task_prompt = task_prompt

    def request_task(self, task_name, vl_inputs=None, max_token=512):
        if task_name not in ("grasping_instruction_proposal", "bounding_box_prediction"):
            return self.planner.request_task(task_name, vl_inputs, max_token)
        image = vl_inputs["images"]["current_head_image"]
        rules = (
            f"Required task and exact product identity: {self.task_prompt}\n"
            "Only select the exact requested product, never another product merely because "
            "it is closer, easier, on the right, or a similar color. If multiple instances "
            "of that exact product are visible, choose one unobstructed front instance. "
            "If the exact product cannot be identified, explicitly report not visible. "
        )
        if task_name == "bounding_box_prediction":
            rules += (
                "Return JSON only with bbox_2d [x1,y1,x2,y2], label and description. "
                "All four coordinates MUST use the normalized 0-1000 image grid, NOT pixels. "
                "Draw a tight box around one complete visible product instance. "
                "Do not box the whole shelf or a group. If not identifiable, return "
                '{"visible": false, "bbox_2d": null}. '
                f"Earlier description is advisory and must not override product identity: {vl_inputs['grasping_instruction']}"
            )
        else:
            rules += "Return one short grasp instruction naming the exact product and its visible location."
        messages = [{"role": "user", "content": [
            {"type": "text", "text": rules},
            {"type": "image_url", "image_url": {"url": image}},
        ]}]
        self.planner.log(f"Strict SKU v2 request {task_name}: {rules}", message_type="planner_prompt")
        self.planner.save_image(image, "strict_sku_"+task_name, "current_head_image")
        response = self.planner.client.chat.completions.create(
            model=self.planner.model, messages=messages, temperature=0,
            max_completion_tokens=max_token,
        ).choices[0].message.content
        self.planner.log(f"Strict SKU v2 response: {response}", message_type="planner_response")
        if task_name != "bounding_box_prediction":
            return response.strip()
        import json_repair
        result = json_repair.loads(response)
        if not isinstance(result, dict) or result.get("visible") is False or result.get("bbox_2d") is None:
            raise ValueError("Required product not identifiable; no substitute permitted")
        return result
