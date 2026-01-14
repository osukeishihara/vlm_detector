# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# import rospy
# import torch
# import cv2
# from sensor_msgs.msg import Image as ROSImage
# from std_msgs.msg import String
# from cv_bridge import CvBridge, CvBridgeError
# from PIL import Image
# from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
# from qwen_vl_utils import process_vision_info

# class ObstacleDetector:
#     def __init__(self):
#         rospy.init_node('qwen_cone_detector', anonymous=True)
#         MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
        
#         # --- 4bit量子化の設定 (これでVRAMを1.5GB以上節約) ---
#         bnb_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_use_double_quant=True,     # 二重量子化でさらに節約
#             bnb_4bit_quant_type="nf4",          # 高精度な量子化手法
#             bnb_4bit_compute_dtype=torch.bfloat16
#         )

#         rospy.loginfo("Loading model with 4bit quantization...")
#         self.model = Qwen2VLForConditionalGeneration.from_pretrained(
#             MODEL_PATH, 
#             quantization_config=bnb_config,
#             device_map="auto"
#         )
        
#         # 解像度は256x256〜512x512を維持（視力を落とさない）
#         self.processor = AutoProcessor.from_pretrained(
#             MODEL_PATH, 
#             min_pixels=256*256, 
#             max_pixels=512*512 
#         )

#         self.bridge = CvBridge()
#         self.last_processed = rospy.Time.now()
#         self.pub = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
#         self.sub = rospy.Subscriber("/camera_center/image_raw", ROSImage, self.image_callback, queue_size=1)
#         rospy.loginfo("--- VLM Obstacle Detector Ready (4bit Mode) ---")

#     def image_callback(self, msg):
#         now = rospy.Time.now()
#         if (now - self.last_processed).to_sec() < 1.0: # 1秒おきに判定
#             return
#         self.last_processed = now

#         try:
#             cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
#             rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
#             pil_image = Image.fromarray(rgb_image)
#         except: return

#         prompt_text = """
#         <image>
#         「画像の中心に、**通行の邪魔になるような『色がついた物体』**が少しでも見えますか？ 判定：[はい/いいえ]」
#         """
        
#         messages = [{"role": "user", "content": [{"type": "image", "image": pil_image}, {"type": "text", "text": prompt_text}]}]
#         text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         image_inputs, _ = process_vision_info(messages)
#         inputs = self.processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
#         inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

#         with torch.no_grad():
#             generated_ids = self.model.generate(**inputs, max_new_tokens=128)
#             generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
#             output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
            
#         response = output_text.strip()
#         is_obstacle = ("判定：はい" in response or "判定: はい" in response)
#         self.pub.publish("はい" if is_obstacle else "いいえ")
        
#         rospy.loginfo("VLM Result: %s", response.replace("\n", " | "))

# if __name__ == '__main__':
#     detector = ObstacleDetector()
#     rospy.spin()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import torch
import cv2
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

class ObstacleDetector:
    def __init__(self):
        rospy.init_node('qwen_cone_detector', anonymous=True)
        MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
        
        # 4bit量子化設定
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        rospy.loginfo("Loading model with 4bit quantization...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, 
            quantization_config=bnb_config,
            device_map="auto"
        )
        
        self.processor = AutoProcessor.from_pretrained(
            MODEL_PATH, 
            min_pixels=256*256, 
            max_pixels=512*512 
        )

        self.bridge = CvBridge()
        self.last_processed = rospy.Time.now()
        # トピック名はステートマシンと一致させる
        self.pub = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
        self.sub = rospy.Subscriber("/camera_center/image_raw", ROSImage, self.image_callback, queue_size=1)
        rospy.loginfo("--- VLM Obstacle Detector Ready (Strong Keyword Mode) ---")

    def image_callback(self, msg):
        now = rospy.Time.now()
        if (now - self.last_processed).to_sec() < 1.0: 
            return
        self.last_processed = now

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
        except: return

        prompt_text = """
        <image>
        「画像の中心に、通行の邪魔になるような『色がついた物体』が少しでも見えますか？ 判定：[はい/いいえ]」
        """
        
        messages = [{"role": "user", "content": [{"type": "image", "image": pil_image}, {"type": "text", "text": prompt_text}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
            output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
            
        response = output_text.strip()
        
        # --- 判定ロジックの強化 ---
        pos_keywords = ["はい", "見えます", "あります", "存在", "物体", "検出"]
        neg_keywords = ["いいえ", "見えません", "ありません", "ない"]
        
        found_pos = any(k in response for k in pos_keywords)
        found_neg = any(k in response for k in neg_keywords)
        
        # 肯定が含まれ、かつ否定が含まれていない場合に「はい」と送信
        final_decision = "はい" if (found_pos and not found_neg) else "いいえ"
        
        self.pub.publish(final_decision)
        rospy.loginfo("VLM Response: %s -> Decision: %s", response.replace("\n", " "), final_decision)

if __name__ == '__main__':
    detector = ObstacleDetector()
    rospy.spin()